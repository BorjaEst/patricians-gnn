#!/usr/bin/env python3
"""
PyTorch Geometric implementation for Patricians IV trade network.

This script converts the NetworkX trade network to PyTorch Geometric format
and provides utilities for GNN training and inference.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch_geometric.data import HeteroData
from torch_geometric.nn import HeteroConv, Linear, SAGEConv
from torch_geometric.transforms import ToUndirected

from trade_loader import graph_from_network

# Device configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Node type mapping
NODE_TYPES = {"city": 0, "good": 1, "product": 2}

# Edge type mapping
EDGE_TYPES = {"produces": 0, "transforms_to": 1, "related": 2, "distance": 3}

# Products that are typically processed from raw materials
PROCESSED_GOODS = {
    "Salt",
    "Tools",
    "Mead",
    "Textile",
    "Beer",
    "Fish",
    "Clothing",
    "Pitch",
    "Pelts",
    "Meat",
}


def categorize_node(node_data: Dict) -> str:
    """Determine the category of a node based on its attributes."""
    node_type = node_data.get("node_type", "unknown")

    if node_type == "city":
        return "city"
    elif node_type == "good":
        label = node_data.get("label", "")
        if label in PROCESSED_GOODS:
            return "product"
        else:
            return "good"
    else:
        # Fallback: infer from node name patterns
        label = node_data.get("label", "")
        if any(c.islower() for c in label):  # Likely a good
            return "product" if label in PROCESSED_GOODS else "good"
        else:  # Likely a city
            return "city"


def networkx_to_pyg(G: nx.MultiDiGraph) -> HeteroData:
    """
    Convert NetworkX MultiDiGraph to PyTorch Geometric HeteroData.

    Args:
        G: NetworkX MultiDiGraph with trade network

    Returns:
        PyTorch Geometric HeteroData object
    """
    data = HeteroData()

    # Create node mappings
    node_to_idx = {}
    node_categories = {}

    # Categorize nodes and create mappings
    cities = []
    goods = []
    products = []

    for node, node_data in G.nodes(data=True):
        category = categorize_node(node_data)
        node_categories[node] = category

        if category == "city":
            node_to_idx[node] = len(cities)
            cities.append(node)
        elif category == "good":
            node_to_idx[node] = len(goods)
            goods.append(node)
        else:  # product
            node_to_idx[node] = len(products)
            products.append(node)

    # Create node features (one-hot encoding + additional features)
    def create_node_features(nodes: List[str], node_type: str) -> torch.Tensor:
        num_nodes = len(nodes)
        if num_nodes == 0:
            return torch.empty(0, 0)

        # Base features: node type one-hot + degree features
        features = []

        for node in nodes:
            # Node type one-hot
            type_encoding = [0, 0, 0]
            type_encoding[NODE_TYPES[node_type]] = 1

            # Degree features
            in_degree = G.in_degree(node)
            out_degree = G.out_degree(node)
            total_degree = in_degree + out_degree

            # Distance-based features (for cities)
            distance_edges = 0
            if node_type == "city":
                distance_edges = sum(
                    1
                    for _, _, d in G.edges(node, data=True)
                    if d.get("relation") == "distance"
                )

            node_features = type_encoding + [
                in_degree,
                out_degree,
                total_degree,
                distance_edges,
            ]
            features.append(node_features)

        return torch.tensor(features, dtype=torch.float)

    # Add node features for each type
    data["city"].x = create_node_features(cities, "city")
    data["good"].x = create_node_features(goods, "good")
    data["product"].x = create_node_features(products, "product")

    # Store node lists for reference
    data["city"].node_list = cities
    data["good"].node_list = goods
    data["product"].node_list = products

    # Create edge indices and attributes
    edge_indices = {}
    edge_attrs = {}

    # Group edges by type and node type pairs
    for u, v, edge_data in G.edges(data=True):
        relation = edge_data.get("relation", "related")
        u_cat = node_categories[u]
        v_cat = node_categories[v]

        edge_type = (u_cat, relation, v_cat)

        if edge_type not in edge_indices:
            edge_indices[edge_type] = [[], []]
            edge_attrs[edge_type] = []

        # Map nodes to category-specific indices
        if u_cat == "city":
            u_idx = cities.index(u)
        elif u_cat == "good":
            u_idx = goods.index(u)
        else:
            u_idx = products.index(u)

        if v_cat == "city":
            v_idx = cities.index(v)
        elif v_cat == "good":
            v_idx = goods.index(v)
        else:
            v_idx = products.index(v)

        edge_indices[edge_type][0].append(u_idx)
        edge_indices[edge_type][1].append(v_idx)

        # Edge attributes (distance if available, otherwise 1.0)
        distance = edge_data.get("distance", 1.0)
        edge_attrs[edge_type].append([distance])

    # Convert to tensors and add to data
    for edge_type, indices in edge_indices.items():
        if len(indices[0]) > 0:
            data[edge_type].edge_index = torch.tensor(indices, dtype=torch.long)
            data[edge_type].edge_attr = torch.tensor(
                edge_attrs[edge_type], dtype=torch.float
            )

    return data


class HeteroGNN(torch.nn.Module):
    """
    Heterogeneous Graph Neural Network for trade network analysis.
    """

    def __init__(self, hidden_channels: int = 64, num_layers: int = 2):
        super().__init__()

        self.hidden_channels = hidden_channels
        self.num_layers = num_layers

        # Input projections for different node types
        self.city_proj = Linear(-1, hidden_channels)
        self.good_proj = Linear(-1, hidden_channels)
        self.product_proj = Linear(-1, hidden_channels)

        # Heterogeneous convolution layers
        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv(
                {
                    ("city", "related", "good"): SAGEConv(
                        hidden_channels, hidden_channels
                    ),
                    ("city", "related", "product"): SAGEConv(
                        hidden_channels, hidden_channels
                    ),
                    ("good", "related", "product"): SAGEConv(
                        hidden_channels, hidden_channels
                    ),
                    ("product", "related", "product"): SAGEConv(
                        hidden_channels, hidden_channels
                    ),
                    ("city", "distance", "city"): SAGEConv(
                        hidden_channels, hidden_channels
                    ),
                },
                aggr="sum",
            )
            self.convs.append(conv)

        # Output layers for different tasks
        self.city_classifier = Linear(hidden_channels, 3)  # City importance classes
        self.good_classifier = Linear(hidden_channels, 2)  # Raw vs processed
        self.link_predictor = Linear(2 * hidden_channels, 1)  # Edge prediction

    def forward(self, x_dict, edge_index_dict):
        # Project input features
        x_dict = {
            "city": self.city_proj(x_dict["city"]),
            "good": self.good_proj(x_dict["good"]),
            "product": self.product_proj(x_dict["product"]),
        }

        # Apply heterogeneous convolutions
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.relu(x) for key, x in x_dict.items()}

        return x_dict

    def predict_links(self, x_dict, edge_pairs):
        """Predict likelihood of edges between node pairs."""
        predictions = []
        for u_type, u_idx, v_type, v_idx in edge_pairs:
            u_emb = x_dict[u_type][u_idx]
            v_emb = x_dict[v_type][v_idx]
            edge_emb = torch.cat([u_emb, v_emb], dim=0)
            pred = torch.sigmoid(self.link_predictor(edge_emb))
            predictions.append(pred)
        return torch.stack(predictions)


def analyze_network_structure(data: HeteroData) -> Dict:
    """Analyze the structure of the heterogeneous graph."""
    analysis = {
        "node_counts": {},
        "edge_counts": {},
        "node_types": [],
        "edge_types": [],
    }

    # Count nodes by type
    for node_type in data.node_types:
        if hasattr(data[node_type], "x"):
            analysis["node_counts"][node_type] = data[node_type].x.size(0)
            analysis["node_types"].append(node_type)

    # Count edges by type
    for edge_type in data.edge_types:
        if hasattr(data[edge_type], "edge_index"):
            analysis["edge_counts"][edge_type] = data[edge_type].edge_index.size(1)
            analysis["edge_types"].append(edge_type)

    return analysis


def visualize_embeddings(model: HeteroGNN, data: HeteroData, output_path: str = None):
    """Visualize node embeddings using t-SNE."""
    try:
        import matplotlib.pyplot as plt
        from sklearn.manifold import TSNE
    except ImportError:
        print("scikit-learn required for embedding visualization")
        return

    model.eval()
    with torch.no_grad():
        # Get embeddings from model
        x_dict = {}
        edge_index_dict = {}

        # Prepare input data
        for node_type in data.node_types:
            if hasattr(data[node_type], "x") and data[node_type].x.size(0) > 0:
                x_dict[node_type] = data[node_type].x

        for edge_type in data.edge_types:
            if (
                hasattr(data[edge_type], "edge_index")
                and data[edge_type].edge_index.size(1) > 0
            ):
                edge_index_dict[edge_type] = data[edge_type].edge_index

        # Forward pass
        embeddings = model(x_dict, edge_index_dict)

    # Combine all embeddings
    all_embeddings = []
    all_labels = []
    all_names = []

    for node_type, emb in embeddings.items():
        if emb.size(0) > 0:
            all_embeddings.append(emb.cpu().numpy())
            all_labels.extend([node_type] * emb.size(0))

            # Use stored node lists if available
            if hasattr(data[node_type], "node_list"):
                all_names.extend(data[node_type].node_list)
            else:
                all_names.extend([f"{node_type}_{i}" for i in range(emb.size(0))])

    if not all_embeddings:
        print("No embeddings to visualize")
        return

    # Apply t-SNE
    embeddings_2d = TSNE(
        n_components=2, random_state=42, perplexity=min(30, len(all_names) - 1)
    ).fit_transform(np.vstack(all_embeddings))

    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = {"city": "red", "good": "blue", "product": "green"}

    for node_type in ["city", "good", "product"]:
        mask = np.array(all_labels) == node_type
        if np.any(mask):
            ax.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=colors[node_type],
                label=node_type,
                alpha=0.7,
                s=50,
            )

    ax.legend()
    ax.set_title("Node Embeddings (t-SNE)", fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Embedding plot saved to: {output_path}")
    else:
        plt.show()

    plt.close()


def main():
    """Main function for PyTorch Geometric network analysis."""
    parser = argparse.ArgumentParser(
        description="PyTorch Geometric analysis of Patricians IV trade network"
    )
    parser.add_argument(
        "network_file",
        nargs="?",
        default="network.yml",
        help="Path to network.yml file (default: network.yml)",
    )
    parser.add_argument(
        "--convert-only",
        action="store_true",
        help="Only convert to PyG format and analyze structure",
    )
    parser.add_argument("--train", action="store_true", help="Train the GNN model")
    parser.add_argument(
        "--visualize", action="store_true", help="Visualize node embeddings"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)",
    )
    parser.add_argument(
        "--hidden-dim", type=int, default=64, help="Hidden dimension size (default: 64)"
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Output directory for results (default: outputs)",
    )

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Check if network file exists
    network_path = Path(args.network_file)
    if not network_path.exists():
        print(f"Error: Network file '{network_path}' not found.")
        return 1

    print(f"Loading network from {network_path}...")

    try:
        # Load NetworkX graph
        G = graph_from_network(str(network_path))
        print(
            f"Loaded NetworkX graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges"
        )

        # Convert to PyTorch Geometric
        print("Converting to PyTorch Geometric format...")
        data = networkx_to_pyg(G)

        # Analyze structure
        analysis = analyze_network_structure(data)
        print("\nGraph Structure Analysis:")
        print(f"Node types: {analysis['node_types']}")
        print(f"Node counts: {analysis['node_counts']}")
        print(f"Edge types: {len(analysis['edge_types'])}")
        print(f"Edge counts: {sum(analysis['edge_counts'].values())}")

        # Save analysis
        with open(output_dir / "graph_analysis.yaml", "w") as f:
            yaml.dump(analysis, f, default_flow_style=False)

        if args.convert_only:
            print("Conversion complete. Structure analysis saved.")
            return 0

        # Move data to device
        data = data.to(DEVICE)
        print(f"Using device: {DEVICE}")

        if args.train or args.visualize:
            # Initialize model
            model = HeteroGNN(hidden_channels=args.hidden_dim).to(DEVICE)
            print(f"Initialized HeteroGNN with {args.hidden_dim} hidden dimensions")

            if args.train:
                print(f"Training for {args.epochs} epochs...")
                # TODO: Implement training loop
                # This would involve defining tasks like:
                # - Node classification (city importance, good type)
                # - Link prediction (trade route prediction)
                # - Graph-level tasks (network efficiency)

            if args.visualize:
                print("Generating embedding visualization...")
                visualize_embeddings(model, data, output_dir / "embeddings.png")

        print("Analysis complete!")
        return 0

    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
