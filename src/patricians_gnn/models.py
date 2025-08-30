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

    def estimate_production(
        self, city_emb: torch.Tensor, resource_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Estimate production capabilities between cities and resources.

        NOTE: This method expects GNN-processed embeddings from forward().
        Use optimize_allocation() for end-to-end optimization.

        Args:
            city_emb: GNN-processed city embeddings [num_cities, hidden_dim]
            resource_emb: GNN-processed resource embeddings [num_resources, hidden_dim]

        Returns:
            Production capability matrix [num_cities, num_resources]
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

        # Estimate production capabilities
        production_capabilities = self.production_predictor(pair_features)
        return production_capabilities.view(num_cities, num_resources)

    def assess_supply(
        self, city_emb: torch.Tensor, resource_emb: torch.Tensor
    ) -> torch.Tensor:
        """
        Assess supply availability between resources and cities.

        NOTE: This method expects GNN-processed embeddings from forward().
        Use optimize_allocation() for end-to-end optimization.

        Args:
            city_emb: GNN-processed city embeddings [num_cities, hidden_dim]
            resource_emb: GNN-processed resource embeddings [num_resources, hidden_dim]

        Returns:
            Supply availability matrix [num_resources, num_cities]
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

        # Assess supply availability
        supply_availability = self.supply_predictor(pair_features)
        return supply_availability.view(num_resources, num_cities)

    def optimize_allocation(self, data: HeteroData) -> Dict[str, torch.Tensor]:
        """
        Complete supply chain optimization: GNN processing + capability/availability assessment.

        This is the primary method for supply chain optimization as it ensures GNN message
        passing is applied before estimating production capabilities and supply availability.

        Args:
            data: HeteroData with node features and edge indices

        Returns:
            Dictionary containing:
                - city_embeddings: GNN-processed city embeddings
                - resource_embeddings: GNN-processed resource embeddings
                - production_capabilities: Production capability matrix [cities, resources]
                - supply_availability: Supply availability matrix [resources, cities]
        """
        # Apply GNN message passing to get enhanced embeddings
        embeddings = self.forward(data)

        # Use GNN-enhanced embeddings for capability/availability assessment
        production_capabilities = self.estimate_production(
            embeddings["city"], embeddings["resource"]
        )
        supply_availability = self.assess_supply(
            embeddings["city"], embeddings["resource"]
        )

        return {
            "city_embeddings": embeddings["city"],
            "resource_embeddings": embeddings["resource"],
            "production_capabilities": production_capabilities,
            "supply_availability": supply_availability,
        }
