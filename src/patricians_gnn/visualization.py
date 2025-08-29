"""
Visualization module for supply chain analysis.

This module provides essential visualizations for understanding
GNN embeddings, network structure, and optimization results.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from .optimization import AllocationPlan

logger = logging.getLogger(__name__)

# Set matplotlib style
plt.style.use("default")
plt.rcParams["figure.figsize"] = (12, 8)
plt.rcParams["font.size"] = 10


class BasicVisualizer:
    """
    Essential visualizations for supply chain analysis.

    Provides basic plotting capabilities for embeddings, network structure,
    and optimization results without complex interactive features.
    """

    def __init__(self, output_dir: Union[str, Path] = "outputs/"):
        """
        Initialize the visualizer.

        Args:
            output_dir: Directory to save generated plots
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Color schemes
        self.city_color = "#1f77b4"  # Blue
        self.resource_color = "#ff7f0e"  # Orange
        self.edge_color = "#d62728"  # Red
        self.background_color = "#f8f9fa"

        logger.info(
            f"Initialized BasicVisualizer with output directory: {self.output_dir}"
        )

    def plot_embeddings(
        self,
        embeddings: np.ndarray,
        labels: List[str],
        title: str = "Node Embeddings",
        filename: str = "embeddings.png",
        method: str = "pca",
    ) -> Optional[Path]:
        """
        Create 2D visualization of node embeddings.

        Args:
            embeddings: Node embeddings matrix [num_nodes, embedding_dim]
            labels: Node labels
            title: Plot title
            filename: Output filename
            method: Dimensionality reduction method ('pca' or 'tsne')

        Returns:
            Path to saved plot file
        """
        logger.info(f"Creating embedding plot with {method.upper()}: {title}")

        if embeddings.shape[0] != len(labels):
            logger.error(
                f"Embeddings shape {embeddings.shape} doesn't match labels length {len(labels)}"
            )
            return None

        # Reduce to 2D
        if embeddings.shape[1] > 2:
            if method == "pca":
                reducer = PCA(n_components=2, random_state=42)
                embeddings_2d = reducer.fit_transform(embeddings)
                explained_var = reducer.explained_variance_ratio_.sum()
                subtitle = f"PCA (explained variance: {explained_var:.3f})"
            elif method == "tsne":
                # Use PCA first if high dimensional
                if embeddings.shape[1] > 50:
                    pca = PCA(n_components=50, random_state=42)
                    embeddings = pca.fit_transform(embeddings)

                reducer = TSNE(
                    n_components=2, random_state=42, perplexity=min(30, len(labels) - 1)
                )
                embeddings_2d = reducer.fit_transform(embeddings)
                subtitle = "t-SNE"
            else:
                raise ValueError(f"Unknown method: {method}")
        else:
            embeddings_2d = embeddings
            subtitle = "2D Embeddings"

        # Create plot
        fig, ax = plt.subplots(figsize=(12, 8))
        fig.patch.set_facecolor(self.background_color)

        # Determine colors based on node type
        colors = []
        for label in labels:
            if any(
                city_word in label.lower()
                for city_word in [
                    "burg",
                    "stad",
                    "holm",
                    "rig",
                    "beck",
                    "men",
                    "oslo",
                    "london",
                ]
            ):
                colors.append(self.city_color)
            else:
                colors.append(self.resource_color)

        # Scatter plot
        scatter = ax.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            c=colors,
            s=100,
            alpha=0.7,
            edgecolors="white",
            linewidth=1,
        )

        # Add labels
        for i, label in enumerate(labels):
            ax.annotate(
                label,
                (embeddings_2d[i, 0], embeddings_2d[i, 1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.8,
            )

        # Formatting
        ax.set_title(f"{title}\n{subtitle}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Component 1", fontsize=12)
        ax.set_ylabel("Component 2", fontsize=12)
        ax.grid(True, alpha=0.3)

        # Legend
        city_patch = mpatches.Patch(color=self.city_color, label="Cities")
        resource_patch = mpatches.Patch(color=self.resource_color, label="Resources")
        ax.legend(handles=[city_patch, resource_patch], loc="upper right")

        # Save plot
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(
            output_path, dpi=300, bbox_inches="tight", facecolor=self.background_color
        )
        plt.close()

        logger.info(f"Saved embedding plot: {output_path}")
        return output_path

    def plot_network_structure(
        self,
        graph: nx.Graph,
        title: str = "Trade Network Structure",
        filename: str = "network.png",
        layout: str = "spring",
    ) -> Optional[Path]:
        """
        Create visualization of network structure.

        Args:
            graph: NetworkX graph to visualize
            title: Plot title
            filename: Output filename
            layout: Layout algorithm ('spring', 'circular', 'kamada_kawai')

        Returns:
            Path to saved plot file
        """
        logger.info(f"Creating network plot: {title}")

        if graph.number_of_nodes() == 0:
            logger.warning("Empty graph provided")
            return None

        # Create plot
        fig, ax = plt.subplots(figsize=(14, 10))
        fig.patch.set_facecolor(self.background_color)

        # Generate layout
        if layout == "spring":
            pos = nx.spring_layout(graph, k=3, iterations=50, seed=42)
        elif layout == "circular":
            pos = nx.circular_layout(graph)
        elif layout == "kamada_kawai":
            pos = nx.kamada_kawai_layout(graph)
        else:
            pos = nx.spring_layout(graph, seed=42)

        # Separate nodes by type
        city_nodes = [
            node
            for node, data in graph.nodes(data=True)
            if data.get("node_type") == "city"
        ]
        resource_nodes = [
            node
            for node, data in graph.nodes(data=True)
            if data.get("node_type") == "resource"
        ]

        # Draw edges by type
        production_edges = [
            (u, v)
            for u, v, data in graph.edges(data=True)
            if data.get("edge_type") == "produces"
        ]
        distance_edges = [
            (u, v)
            for u, v, data in graph.edges(data=True)
            if data.get("edge_type") == "distance"
        ]
        requirement_edges = [
            (u, v)
            for u, v, data in graph.edges(data=True)
            if data.get("edge_type") == "requires"
        ]

        # Draw different edge types
        if production_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=production_edges,
                edge_color=self.edge_color,
                alpha=0.6,
                width=1.5,
                style="-",
                ax=ax,
            )

        if distance_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=distance_edges,
                edge_color="gray",
                alpha=0.4,
                width=1.0,
                style="--",
                ax=ax,
            )

        if requirement_edges:
            nx.draw_networkx_edges(
                graph,
                pos,
                edgelist=requirement_edges,
                edge_color="green",
                alpha=0.5,
                width=1.0,
                style=":",
                ax=ax,
            )

        # Draw nodes
        if city_nodes:
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=city_nodes,
                node_color=self.city_color,
                node_size=300,
                alpha=0.8,
                ax=ax,
            )

        if resource_nodes:
            nx.draw_networkx_nodes(
                graph,
                pos,
                nodelist=resource_nodes,
                node_color=self.resource_color,
                node_size=200,
                alpha=0.8,
                ax=ax,
            )

        # Add labels
        nx.draw_networkx_labels(graph, pos, font_size=8, font_weight="bold", ax=ax)

        # Formatting
        ax.set_title(title, fontsize=16, fontweight="bold")
        ax.axis("off")

        # Legend
        legend_elements = [
            mpatches.Patch(color=self.city_color, label="Cities"),
            mpatches.Patch(color=self.resource_color, label="Resources"),
        ]

        if production_edges:
            legend_elements.append(
                plt.Line2D([0], [0], color=self.edge_color, lw=2, label="Production")
            )
        if distance_edges:
            legend_elements.append(
                plt.Line2D(
                    [0], [0], color="gray", lw=2, linestyle="--", label="Distance"
                )
            )
        if requirement_edges:
            legend_elements.append(
                plt.Line2D(
                    [0], [0], color="green", lw=2, linestyle=":", label="Requirements"
                )
            )

        ax.legend(handles=legend_elements, loc="upper left", bbox_to_anchor=(0, 1))

        # Save plot
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(
            output_path, dpi=300, bbox_inches="tight", facecolor=self.background_color
        )
        plt.close()

        logger.info(f"Saved network plot: {output_path}")
        return output_path

    def plot_allocation_results(
        self,
        allocation_plan: AllocationPlan,
        title: str = "Supply Chain Allocation Results",
        filename: str = "allocation_results.png",
    ) -> Optional[Path]:
        """
        Visualize optimization results and allocation plan.

        Args:
            allocation_plan: AllocationPlan with optimization results
            title: Plot title
            filename: Output filename

        Returns:
            Path to saved plot file
        """
        logger.info(f"Creating allocation results plot: {title}")

        if not allocation_plan.allocations:
            logger.warning("No allocations to visualize")
            return None

        # Prepare data
        cities = list(allocation_plan.allocations.keys())
        resources = set()
        for city_allocation in allocation_plan.allocations.values():
            resources.update(city_allocation.keys())
        resources = sorted(list(resources))

        if not resources:
            logger.warning("No resources in allocation plan")
            return None

        # Create allocation matrix
        allocation_matrix = np.zeros((len(cities), len(resources)))
        for i, city in enumerate(cities):
            for j, resource in enumerate(resources):
                allocation_matrix[i, j] = allocation_plan.allocations[city].get(
                    resource, 0
                )

        # Create subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        fig.patch.set_facecolor(self.background_color)
        fig.suptitle(title, fontsize=16, fontweight="bold")

        # 1. Allocation matrix heatmap
        im1 = ax1.imshow(allocation_matrix, cmap="YlOrRd", aspect="auto")
        ax1.set_title("Production Allocation by City", fontweight="bold")
        ax1.set_xlabel("Resources")
        ax1.set_ylabel("Cities")
        ax1.set_xticks(range(len(resources)))
        ax1.set_xticklabels(resources, rotation=45, ha="right")
        ax1.set_yticks(range(len(cities)))
        ax1.set_yticklabels(cities)

        # Add colorbar
        cbar1 = plt.colorbar(im1, ax=ax1)
        cbar1.set_label("Production Quantity")

        # Add values to heatmap
        for i in range(len(cities)):
            for j in range(len(resources)):
                if allocation_matrix[i, j] > 0:
                    ax1.text(
                        j,
                        i,
                        f"{allocation_matrix[i, j]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white",
                    )

        # 2. Total production by resource
        resource_totals = allocation_matrix.sum(axis=0)
        bars2 = ax2.bar(
            resources, resource_totals, color=self.resource_color, alpha=0.7
        )
        ax2.set_title("Total Production by Resource", fontweight="bold")
        ax2.set_xlabel("Resources")
        ax2.set_ylabel("Total Quantity")
        ax2.tick_params(axis="x", rotation=45)

        # Add value labels on bars
        for bar, value in zip(bars2, resource_totals):
            if value > 0:
                ax2.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(resource_totals) * 0.01,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        # 3. Total production by city
        city_totals = allocation_matrix.sum(axis=1)
        bars3 = ax3.bar(cities, city_totals, color=self.city_color, alpha=0.7)
        ax3.set_title("Total Production by City", fontweight="bold")
        ax3.set_xlabel("Cities")
        ax3.set_ylabel("Total Quantity")
        ax3.tick_params(axis="x", rotation=45)

        # Add value labels on bars
        for bar, value in zip(bars3, city_totals):
            if value > 0:
                ax3.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + max(city_totals) * 0.01,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

        # 4. Cost breakdown
        cost_data = {
            "Total Cost": allocation_plan.total_cost,
            "Distribution Equity": allocation_plan.distribution_equity,
            "Optimization Time (s)": allocation_plan.optimization_time,
        }

        # Create text-based summary
        ax4.axis("off")
        ax4.set_title("Optimization Summary", fontweight="bold")

        summary_text = f"""
Optimization Results:
{'='*20}
Total Cost: {allocation_plan.total_cost:.2f}
Distribution Equity: {allocation_plan.distribution_equity:.3f}
Feasible Solution: {'✓' if allocation_plan.feasible else '✗'}
Optimization Time: {allocation_plan.optimization_time:.3f}s

Production Summary:
{'='*20}
Total Cities: {len(cities)}
Total Resources: {len(resources)}
Total Production: {allocation_matrix.sum():.1f}
Avg per City: {allocation_matrix.sum()/len(cities):.1f}
        """.strip()

        ax4.text(
            0.1,
            0.9,
            summary_text,
            transform=ax4.transAxes,
            fontsize=10,
            verticalalignment="top",
            fontfamily="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.8),
        )

        # Transport costs if available
        if allocation_plan.transport_costs:
            transport_text = "\nTransport Costs by City:\n" + "=" * 25 + "\n"
            for city, cost in sorted(allocation_plan.transport_costs.items()):
                transport_text += f"{city}: {cost:.2f}\n"

            ax4.text(
                0.6,
                0.9,
                transport_text.strip(),
                transform=ax4.transAxes,
                fontsize=9,
                verticalalignment="top",
                fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightblue", alpha=0.8),
            )

        # Save plot
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(
            output_path, dpi=300, bbox_inches="tight", facecolor=self.background_color
        )
        plt.close()

        logger.info(f"Saved allocation results plot: {output_path}")
        return output_path

    def plot_training_history(
        self,
        history: Dict[str, List],
        title: str = "Training History",
        filename: str = "training_history.png",
    ) -> Optional[Path]:
        """
        Plot training history metrics.

        Args:
            history: Training history dictionary
            title: Plot title
            filename: Output filename

        Returns:
            Path to saved plot file
        """
        logger.info(f"Creating training history plot: {title}")

        if not history or "epoch" not in history:
            logger.warning("No training history data provided")
            return None

        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        fig.patch.set_facecolor(self.background_color)
        fig.suptitle(title, fontsize=16, fontweight="bold")

        epochs = history["epoch"]

        # Plot loss
        if "loss" in history:
            ax1.plot(epochs, history["loss"], "b-", linewidth=2, label="Training Loss")
            ax1.set_title("Training Loss", fontweight="bold")
            ax1.set_xlabel("Epoch")
            ax1.set_ylabel("Loss")
            ax1.grid(True, alpha=0.3)
            ax1.legend()

        # Plot accuracy
        if "production_accuracy" in history:
            ax2.plot(
                epochs,
                history["production_accuracy"],
                "g-",
                linewidth=2,
                label="Production Accuracy",
            )
            ax2.set_title("Production Accuracy", fontweight="bold")
            ax2.set_xlabel("Epoch")
            ax2.set_ylabel("Accuracy")
            ax2.grid(True, alpha=0.3)
            ax2.legend()

            # Add target line if reasonable
            if max(history["production_accuracy"]) > 0.5:
                ax2.axhline(
                    y=0.85, color="r", linestyle="--", alpha=0.7, label="Target (0.85)"
                )
                ax2.legend()

        # Save plot
        output_path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(
            output_path, dpi=300, bbox_inches="tight", facecolor=self.background_color
        )
        plt.close()

        logger.info(f"Saved training history plot: {output_path}")
        return output_path
