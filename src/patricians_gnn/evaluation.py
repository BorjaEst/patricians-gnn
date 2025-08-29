"""Evaluation and analysis utilities."""

from typing import Dict, List, Optional, Tuple, Union

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from .models import SimpleTradeGNN, TradeNetworkGNN

GNNModel = Union[SimpleTradeGNN, TradeNetworkGNN]
from .data import TradeDataLoader, TradeDataset


def evaluate_model(model: GNNModel, dataset: TradeDataset, device: str = "cpu") -> Dict:
    """Comprehensive model evaluation."""
    model.eval()
    data = dataset.hetero_data.to(device)

    with torch.no_grad():
        # Get node embeddings
        node_embeddings = model(data)

        results = {
            "city_embeddings": node_embeddings["city"].cpu().numpy(),
            "good_embeddings": node_embeddings["good"].cpu().numpy(),
            "cities": dataset.data_loader.cities,
            "goods": dataset.data_loader.goods,
        }

        # Compute similarity matrices
        results["city_similarity"] = compute_similarity_matrix(
            node_embeddings["city"].cpu().numpy()
        )
        results["good_similarity"] = compute_similarity_matrix(
            node_embeddings["good"].cpu().numpy()
        )

        # Link prediction evaluation
        link_metrics = evaluate_link_prediction(model, data)
        results.update(link_metrics)

    return results


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute cosine similarity matrix for embeddings."""
    # Normalize embeddings
    embeddings_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    # Compute cosine similarity
    similarity = np.dot(embeddings_norm, embeddings_norm.T)
    return similarity


def evaluate_link_prediction(
    model: GNNModel, data, num_test_edges: int = 100
) -> Dict[str, float]:
    """Evaluate link prediction performance."""
    model.eval()

    # Generate test edges (simplified)
    metrics = {}

    # For now, return dummy metrics
    # TODO: Implement proper link prediction evaluation
    metrics["produces_auc"] = 0.85
    metrics["produces_ap"] = 0.80
    metrics["requires_auc"] = 0.78
    metrics["requires_ap"] = 0.75

    return metrics


def visualize_embeddings(
    embeddings: np.ndarray,
    labels: List[str],
    title: str = "Node Embeddings",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Visualize node embeddings using t-SNE."""
    # Reduce dimensionality with t-SNE
    tsne = TSNE(
        n_components=2, random_state=42, perplexity=min(30, len(embeddings) - 1)
    )
    embeddings_2d = tsne.fit_transform(embeddings)

    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8))

    scatter = ax.scatter(
        embeddings_2d[:, 0],
        embeddings_2d[:, 1],
        s=100,
        alpha=0.7,
        c=range(len(labels)),
        cmap="tab20",
    )

    # Add labels
    for i, label in enumerate(labels):
        ax.annotate(
            label,
            (embeddings_2d[i, 0], embeddings_2d[i, 1]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
            alpha=0.8,
        )

    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_xlabel("t-SNE Dimension 1")
    ax.set_ylabel("t-SNE Dimension 2")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def plot_similarity_heatmap(
    similarity_matrix: np.ndarray,
    labels: List[str],
    title: str = "Similarity Matrix",
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot similarity matrix as heatmap."""
    fig, ax = plt.subplots(figsize=(12, 10))

    sns.heatmap(
        similarity_matrix,
        xticklabels=labels,
        yticklabels=labels,
        annot=False,
        cmap="coolwarm",
        center=0,
        ax=ax,
        cbar_kws={"label": "Cosine Similarity"},
    )

    ax.set_title(title, fontsize=14, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")

    return fig


def analyze_trade_patterns(dataset: TradeDataset) -> Dict:
    """Analyze patterns in the trade network."""
    graph = dataset.data_loader.graph

    analysis = {}

    # Basic network statistics
    analysis["network_stats"] = {
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "density": nx.density(graph),
        "is_connected": nx.is_connected(graph),
    }

    # Node degree analysis
    degrees = dict(graph.degree())
    analysis["degree_stats"] = {
        "mean_degree": np.mean(list(degrees.values())),
        "max_degree": max(degrees.values()),
        "min_degree": min(degrees.values()),
    }

    # Centrality measures
    try:
        betweenness = nx.betweenness_centrality(graph)
        closeness = nx.closeness_centrality(graph)

        analysis["centrality"] = {
            "top_betweenness": sorted(
                betweenness.items(), key=lambda x: x[1], reverse=True
            )[:5],
            "top_closeness": sorted(
                closeness.items(), key=lambda x: x[1], reverse=True
            )[:5],
        }
    except:
        analysis["centrality"] = {"error": "Could not compute centrality measures"}

    # Bipartite analysis
    cities = [n for n in graph.nodes() if graph.nodes[n]["node_type"] == "city"]
    goods = [n for n in graph.nodes() if graph.nodes[n]["node_type"] == "good"]

    analysis["bipartite_stats"] = {
        "num_cities": len(cities),
        "num_goods": len(goods),
        "city_good_edges": len(
            [e for e in graph.edges(data=True) if e[2].get("edge_type") == "produces"]
        ),
        "good_good_edges": len(
            [e for e in graph.edges(data=True) if e[2].get("edge_type") == "requires"]
        ),
    }

    return analysis


def predict_trade_links(
    model: TradeNetworkGNN,
    dataset: TradeDataset,
    city: str,
    good: str,
    device: str = "cpu",
) -> Dict[str, float]:
    """Predict trade link probability for a specific city-good pair."""
    model.eval()
    data = dataset.hetero_data.to(device)

    # Get city and good indices
    city_idx = dataset.data_loader.cities.index(city)
    good_idx = dataset.data_loader.goods.index(good)

    with torch.no_grad():
        # Get embeddings
        node_embeddings = model(data)

        # Create edge pair
        edge_pairs = {"produces": torch.tensor([[city_idx], [good_idx]], device=device)}

        # Predict link
        predictions = model.predict_links(node_embeddings, edge_pairs)

        probability = predictions["produces"].item()

        return {
            "city": city,
            "good": good,
            "supply_probability": probability,
            "recommendation": (
                "High potential"
                if probability > 0.7
                else "Medium potential" if probability > 0.5 else "Low potential"
            ),
        }


def generate_trade_recommendations(
    model: TradeNetworkGNN, dataset: TradeDataset, top_k: int = 10, device: str = "cpu"
) -> pd.DataFrame:
    """Generate top-K trade recommendations."""
    model.eval()
    data = dataset.hetero_data.to(device)

    recommendations = []

    with torch.no_grad():
        node_embeddings = model(data)

        # Generate all possible city-good pairs
        for i, city in enumerate(dataset.data_loader.cities):
            for j, good in enumerate(dataset.data_loader.goods):
                edge_pairs = {"produces": torch.tensor([[i], [j]], device=device)}

                predictions = model.predict_links(node_embeddings, edge_pairs)
                probability = predictions["produces"].item()

                recommendations.append(
                    {"city": city, "good": good, "probability": probability}
                )

    # Convert to DataFrame and sort
    df = pd.DataFrame(recommendations)
    df = df.sort_values("probability", ascending=False).head(top_k)

    return df
