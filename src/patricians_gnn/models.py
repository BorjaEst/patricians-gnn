"""GNN models for trade network analysis."""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GCNConv, HeteroConv, Linear, SAGEConv


class TradeNetworkGNN(nn.Module):
    """Heterogeneous GNN for trade network analysis."""

    def __init__(
        self,
        city_input_dim: int = 17,
        good_input_dim: int = 19,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        """Initialize the GNN model."""
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projections
        self.city_input_proj = Linear(city_input_dim, hidden_dim)
        self.good_input_proj = Linear(good_input_dim, hidden_dim)

        # Heterogeneous convolution layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv(
                {
                    ("city", "produces", "good"): SAGEConv(hidden_dim, hidden_dim),
                    ("good", "requires", "good"): SAGEConv(hidden_dim, hidden_dim),
                },
                aggr="sum",
            )
            self.convs.append(conv)

        # Output heads for different tasks
        self.link_predictor_produces = LinkPredictor(hidden_dim)
        self.link_predictor_requires = LinkPredictor(hidden_dim)

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """Forward pass through the network."""
        x_dict = {}

        # Project input features
        x_dict["city"] = self.city_input_proj(data["city"].x)
        x_dict["good"] = self.good_input_proj(data["good"].x)

        # Get edge indices
        edge_index_dict = {}
        for edge_type, edge_index in data.edge_index_dict.items():
            edge_index_dict[edge_type] = edge_index

        # Apply GNN layers
        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)
            x_dict = {key: F.relu(x) for key, x in x_dict.items() if x is not None}
            x_dict = {
                key: F.dropout(x, p=self.dropout, training=self.training)
                for key, x in x_dict.items()
            }

        return x_dict

    def predict_links(
        self,
        node_embeddings: Dict[str, torch.Tensor],
        edge_pairs: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Predict link probabilities for given node pairs."""
        predictions = {}

        # Predict 'produces' links (city -> good)
        if "produces" in edge_pairs:
            city_emb = node_embeddings["city"][edge_pairs["produces"][0]]
            good_emb = node_embeddings["good"][edge_pairs["produces"][1]]
            predictions["produces"] = self.link_predictor_produces(city_emb, good_emb)

        # Predict 'requires' links (good -> good)
        if "requires" in edge_pairs:
            good1_emb = node_embeddings["good"][edge_pairs["requires"][0]]
            good2_emb = node_embeddings["good"][edge_pairs["requires"][1]]
            predictions["requires"] = self.link_predictor_requires(good1_emb, good2_emb)

        return predictions


class SimpleTradeGNN(nn.Module):
    """Simple GNN for trade network analysis."""

    def __init__(
        self,
        city_input_dim: int = 17,
        good_input_dim: int = 19,
        hidden_dim: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Input projections
        self.city_proj = Linear(city_input_dim, hidden_dim)
        self.good_proj = Linear(good_input_dim, hidden_dim)

        # Simple message passing layers
        self.city_to_good = Linear(hidden_dim, hidden_dim)
        self.good_to_good = Linear(hidden_dim, hidden_dim)

        # Output layers
        self.link_predictor = LinkPredictor(hidden_dim)
        self.dropout = dropout

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        # Project inputs
        city_emb = F.relu(self.city_proj(data["city"].x))
        good_emb = F.relu(self.good_proj(data["good"].x))

        # Simple aggregation
        city_emb = F.dropout(city_emb, p=self.dropout, training=self.training)
        good_emb = F.dropout(good_emb, p=self.dropout, training=self.training)

        return {"city": city_emb, "good": good_emb}

    def predict_links(
        self,
        node_embeddings: Dict[str, torch.Tensor],
        edge_pairs: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """Predict link probabilities."""
        predictions = {}

        if "produces" in edge_pairs:
            city_emb = node_embeddings["city"][edge_pairs["produces"][0]]
            good_emb = node_embeddings["good"][edge_pairs["produces"][1]]
            predictions["produces"] = self.link_predictor(city_emb, good_emb)

        return predictions


class LinkPredictor(nn.Module):
    """Neural link predictor using node embeddings."""

    def __init__(self, hidden_dim: int):
        """Initialize link predictor.

        Args:
            hidden_dim: Dimension of input node embeddings
        """
        super().__init__()

        self.predictor = nn.Sequential(
            Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, node1_emb: torch.Tensor, node2_emb: torch.Tensor) -> torch.Tensor:
        """Predict link probability between two nodes."""
        # Concatenate embeddings
        combined = torch.cat([node1_emb, node2_emb], dim=-1)
        return self.predictor(combined).squeeze(-1)


class SimpleHeteroGNN(nn.Module):
    """Simplified heterogeneous GNN for quick experimentation."""

    def __init__(self, input_dim: int = 64, hidden_dim: int = 32):
        """Initialize simple model."""
        super().__init__()

        self.conv1 = HeteroConv(
            {
                ("city", "produces", "good"): GCNConv(input_dim, hidden_dim),
                ("good", "requires", "good"): GCNConv(input_dim, hidden_dim),
            }
        )

        self.conv2 = HeteroConv(
            {
                ("city", "produces", "good"): GCNConv(hidden_dim, hidden_dim),
                ("good", "requires", "good"): GCNConv(hidden_dim, hidden_dim),
            }
        )

    def forward(
        self, x_dict: Dict[str, torch.Tensor], edge_index_dict: Dict
    ) -> Dict[str, torch.Tensor]:
        """Forward pass."""
        x_dict = self.conv1(x_dict, edge_index_dict)
        x_dict = {key: F.relu(x) for key, x in x_dict.items()}
        x_dict = self.conv2(x_dict, edge_index_dict)
        return x_dict
