"""
Graph Neural Network models for supply chain optimization.

This module implements heterogeneous GNN architectures for learning
trade network patterns and predicting production capabilities.
"""

import logging
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import GCNConv, HeteroConv, Linear, SAGEConv

logger = logging.getLogger(__name__)


class TradeNetworkGNN(nn.Module):
    """
    Primary heterogeneous GNN for supply chain optimization.

    Uses separate message passing for different edge types:
    - city -> resource (production)
    - resource -> city (supply)
    - resource -> resource (requirements)
    - city -> city (distances)
    """

    def __init__(self, hidden_dim: int = 64, num_layers: int = 3, dropout: float = 0.1):
        """
        Initialize the GNN model.

        Args:
            hidden_dim: Hidden dimension for embeddings
            num_layers: Number of GNN layers
            dropout: Dropout rate for regularization
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout

        # Input projection layers
        self.city_input_proj = Linear(-1, hidden_dim)
        self.resource_input_proj = Linear(-1, hidden_dim)

        # Heterogeneous convolution layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv(
                {
                    ("city", "produces", "resource"): SAGEConv(
                        (hidden_dim, hidden_dim), hidden_dim, aggr="mean"
                    ),
                    ("resource", "supplied_to", "city"): SAGEConv(
                        (hidden_dim, hidden_dim), hidden_dim, aggr="mean"
                    ),
                    ("resource", "requires", "resource"): SAGEConv(
                        hidden_dim, hidden_dim, aggr="mean"
                    ),
                    ("city", "connected_to", "city"): SAGEConv(
                        hidden_dim, hidden_dim, aggr="mean"
                    ),
                },
                aggr="sum",
            )
            self.convs.append(conv)

        # Output layers for different tasks
        self.production_predictor = nn.Sequential(
            Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        self.supply_predictor = nn.Sequential(
            Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        # Batch normalization
        self.city_norm = nn.BatchNorm1d(hidden_dim)
        self.resource_norm = nn.BatchNorm1d(hidden_dim)

        logger.info(
            f"Initialized TradeNetworkGNN with {hidden_dim}D embeddings and {num_layers} layers"
        )

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the GNN.

        Args:
            data: HeteroData object with node features and edge indices

        Returns:
            Dictionary with node embeddings and predictions
        """
        # Project input features
        x_dict = {
            "city": self.city_input_proj(data["city"].x),
            "resource": self.resource_input_proj(data["resource"].x),
        }

        # Apply GNN layers
        for i, conv in enumerate(self.convs):
            x_dict = conv(x_dict, data.edge_index_dict)

            # Apply activation and normalization
            if "city" in x_dict:
                x_dict["city"] = F.relu(x_dict["city"])
                if x_dict["city"].shape[0] > 1:  # Batch norm requires > 1 sample
                    x_dict["city"] = self.city_norm(x_dict["city"])
                x_dict["city"] = F.dropout(
                    x_dict["city"], p=self.dropout, training=self.training
                )

            if "resource" in x_dict:
                x_dict["resource"] = F.relu(x_dict["resource"])
                if x_dict["resource"].shape[0] > 1:
                    x_dict["resource"] = self.resource_norm(x_dict["resource"])
                x_dict["resource"] = F.dropout(
                    x_dict["resource"], p=self.dropout, training=self.training
                )

        return x_dict

    def predict_production(
        self, city_emb: torch.Tensor, resource_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict production capability between cities and resources.

        Args:
            city_emb: City embeddings [num_cities, hidden_dim]
            resource_emb: Resource embeddings [num_resources, hidden_dim]

        Returns:
            Production probability matrix [num_cities, num_resources]
        """
        # Create all pairs of city-resource combinations
        num_cities, num_resources = city_emb.shape[0], resource_emb.shape[0]

        city_expanded = city_emb.unsqueeze(1).expand(num_cities, num_resources, -1)
        resource_expanded = resource_emb.unsqueeze(0).expand(
            num_cities, num_resources, -1
        )

        # Concatenate city and resource embeddings
        pair_features = torch.cat([city_expanded, resource_expanded], dim=-1)
        pair_features = pair_features.view(-1, 2 * self.hidden_dim)

        # Predict production probabilities
        production_probs = self.production_predictor(pair_features)
        return production_probs.view(num_cities, num_resources)

    def predict_supply(
        self, city_emb: torch.Tensor, resource_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict supply availability between resources and cities.

        Args:
            city_emb: City embeddings [num_cities, hidden_dim]
            resource_emb: Resource embeddings [num_resources, hidden_dim]

        Returns:
            Supply probability matrix [num_resources, num_cities]
        """
        # Create all pairs of resource-city combinations
        num_cities, num_resources = city_emb.shape[0], resource_emb.shape[0]

        resource_expanded = resource_emb.unsqueeze(1).expand(
            num_resources, num_cities, -1
        )
        city_expanded = city_emb.unsqueeze(0).expand(num_resources, num_cities, -1)

        # Concatenate resource and city embeddings
        pair_features = torch.cat([resource_expanded, city_expanded], dim=-1)
        pair_features = pair_features.view(-1, 2 * self.hidden_dim)

        # Predict supply probabilities
        supply_probs = self.supply_predictor(pair_features)
        return supply_probs.view(num_resources, num_cities)


class SimpleHeteroGNN(nn.Module):
    """
    Simplified baseline heterogeneous GNN for comparison.

    Uses fewer layers and simpler architecture for faster training
    and as a baseline comparison.
    """

    def __init__(self, hidden_dim: int = 32, num_layers: int = 2):
        """
        Initialize the simplified GNN model.

        Args:
            hidden_dim: Hidden dimension for embeddings
            num_layers: Number of GNN layers
        """
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Input projection layers
        self.city_input_proj = Linear(-1, hidden_dim)
        self.resource_input_proj = Linear(-1, hidden_dim)

        # Simplified heterogeneous convolutions
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = HeteroConv(
                {
                    ("city", "produces", "resource"): GCNConv(hidden_dim, hidden_dim),
                    ("resource", "supplied_to", "city"): GCNConv(
                        hidden_dim, hidden_dim
                    ),
                },
                aggr="mean",
            )
            self.convs.append(conv)

        # Simple output layer
        self.production_predictor = nn.Sequential(
            Linear(2 * hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

        logger.info(
            f"Initialized SimpleHeteroGNN with {hidden_dim}D embeddings and {num_layers} layers"
        )

    def forward(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the simplified GNN.

        Args:
            data: HeteroData object with node features and edge indices

        Returns:
            Dictionary with node embeddings
        """
        # Project input features
        x_dict = {
            "city": self.city_input_proj(data["city"].x),
            "resource": self.resource_input_proj(data["resource"].x),
        }

        # Apply GNN layers
        for conv in self.convs:
            x_dict = conv(x_dict, data.edge_index_dict)

            # Simple activation
            if "city" in x_dict:
                x_dict["city"] = F.relu(x_dict["city"])
            if "resource" in x_dict:
                x_dict["resource"] = F.relu(x_dict["resource"])

        return x_dict

    def predict_production(
        self, city_emb: torch.Tensor, resource_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Predict production capability (simplified version).

        Args:
            city_emb: City embeddings [num_cities, hidden_dim]
            resource_emb: Resource embeddings [num_resources, hidden_dim]

        Returns:
            Production probability matrix [num_cities, num_resources]
        """
        # Simple dot product similarity
        return torch.sigmoid(torch.mm(city_emb, resource_emb.t()))


class GNNTrainer:
    """
    Trainer class for GNN models with multi-task learning.
    """

    def __init__(self, model: nn.Module, device: str = "cpu"):
        """
        Initialize the trainer.

        Args:
            model: GNN model to train
            device: Device to use for training
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = None
        self.scheduler = None

    def setup_optimization(self, lr: float = 0.01, weight_decay: float = 1e-4):
        """
        Setup optimizer and scheduler.

        Args:
            lr: Learning rate
            weight_decay: Weight decay for regularization
        """
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode="min", factor=0.5, patience=10
        )

    def train_step(
        self, data: HeteroData, production_targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Single training step.

        Args:
            data: HeteroData batch
            production_targets: Target production matrix

        Returns:
            Dictionary with loss components
        """
        self.model.train()
        data = data.to(self.device)
        production_targets = production_targets.to(self.device)

        # Forward pass
        embeddings = self.model(data)

        # Predict production capabilities
        if isinstance(self.model, TradeNetworkGNN):
            production_pred = self.model.predict_production(
                embeddings["city"], embeddings["resource"]
            )
        else:  # SimpleHeteroGNN
            production_pred = self.model.predict_production(
                embeddings["city"], embeddings["resource"]
            )

        # Compute loss
        production_loss = F.binary_cross_entropy(production_pred, production_targets)
        total_loss = production_loss

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()
        self.optimizer.step()

        return {
            "total_loss": total_loss.item(),
            "production_loss": production_loss.item(),
        }

    def evaluate(
        self, data: HeteroData, production_targets: torch.Tensor
    ) -> Dict[str, float]:
        """
        Evaluate model performance.

        Args:
            data: HeteroData batch
            production_targets: Target production matrix

        Returns:
            Dictionary with evaluation metrics
        """
        self.model.eval()
        data = data.to(self.device)
        production_targets = production_targets.to(self.device)

        with torch.no_grad():
            # Forward pass
            embeddings = self.model(data)

            # Predict production capabilities
            if isinstance(self.model, TradeNetworkGNN):
                production_pred = self.model.predict_production(
                    embeddings["city"], embeddings["resource"]
                )
            else:
                production_pred = self.model.predict_production(
                    embeddings["city"], embeddings["resource"]
                )

            # Compute metrics
            production_loss = F.binary_cross_entropy(
                production_pred, production_targets
            )

            # Accuracy (threshold at 0.5)
            production_acc = (
                ((production_pred > 0.5) == (production_targets > 0.5)).float().mean()
            )

        return {
            "production_loss": production_loss.item(),
            "production_accuracy": production_acc.item(),
        }

    def train_multi_task(
        self, dataset, epochs: int = 100, verbose: bool = True
    ) -> Dict:
        """
        Train model with multi-task learning.

        Args:
            dataset: TradeDataset instance
            epochs: Number of training epochs
            verbose: Whether to print progress

        Returns:
            Training history
        """
        if self.optimizer is None:
            self.setup_optimization()

        data = dataset.hetero_data
        production_targets = dataset.get_production_matrix()

        history = {"loss": [], "accuracy": []}

        logger.info(f"Starting training for {epochs} epochs")

        for epoch in range(epochs):
            # Training step
            train_metrics = self.train_step(data, production_targets)

            # Evaluation step
            eval_metrics = self.evaluate(data, production_targets)

            # Update scheduler
            self.scheduler.step(eval_metrics["production_loss"])

            # Store history
            history["loss"].append(eval_metrics["production_loss"])
            history["accuracy"].append(eval_metrics["production_accuracy"])

            # Print progress
            if verbose and (epoch + 1) % 20 == 0:
                logger.info(
                    f"Epoch {epoch+1}/{epochs}: "
                    f"Loss: {eval_metrics['production_loss']:.4f}, "
                    f"Accuracy: {eval_metrics['production_accuracy']:.4f}"
                )

        logger.info("Training completed")
        return history

    def get_embeddings(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Get learned embeddings for cities and resources.

        Args:
            data: HeteroData object

        Returns:
            Dictionary with city and resource embeddings
        """
        self.model.eval()
        data = data.to(self.device)

        with torch.no_grad():
            embeddings = self.model(data)

        return {
            "cities": embeddings["city"].cpu(),
            "resources": embeddings["resource"].cpu(),
        }
