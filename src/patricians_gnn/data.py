"""
Data loading and preprocessing for supply chain optimization.

This module provides classes to load trade network data from DrawIO files
and convert it into formats suitable for Graph Neural Network training
and supply chain optimization.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

from .drawio_parser import CityData, DrawIOParser, ProductionEdge, ResourceData

logger = logging.getLogger(__name__)


class TradeDataLoader:
    """Load and preprocess trade network data for optimization."""

    def __init__(self, data_path: str = "data/"):
        """
        Initialize data loader.

        Args:
            data_path: Path to directory containing DrawIO files
        """
        self.data_path = Path(data_path)
        self.parser = DrawIOParser()
        self.graph = None
        self.cities = {}
        self.resources = {}
        self.production_edges = []
        self.distance_edges = []

    def load_from_drawio(self) -> nx.Graph:
        """
        Load trade network data from DrawIO files.

        Returns:
            NetworkX graph representation of trade network

        Raises:
            FileNotFoundError: If required DrawIO files are missing
            ValueError: If data validation fails
        """
        logger.info(f"Loading trade network data from {self.data_path}")

        try:
            # Parse all DrawIO files
            self.parser.parse_all(str(self.data_path))

            # Validate parsed data
            validation_errors = self.parser.validate_data()
            if validation_errors:
                error_msg = "Data validation failed:\n" + "\n".join(validation_errors)
                logger.error(error_msg)
                raise ValueError(error_msg)

            # Store parsed data
            self.cities = self.parser.cities
            self.resources = self.parser.resources
            self.production_edges = self.parser.production_edges
            self.distance_edges = self.parser.distance_edges

            # Create NetworkX graph
            self.graph = self._create_networkx_graph()

            summary = self.parser.get_summary()
            logger.info(f"Successfully loaded trade network: {summary}")

            return self.graph

        except Exception as e:
            logger.error(f"Failed to load data from DrawIO files: {e}")
            raise

    def _create_networkx_graph(self) -> nx.Graph:
        """
        Create NetworkX graph from parsed data.

        Returns:
            NetworkX graph with cities and resources as nodes
        """
        G = nx.Graph()

        # Add city nodes
        for city_name, city_data in self.cities.items():
            G.add_node(
                city_name,
                node_type="city",
                poor=city_data.poor,
                wealthy=city_data.wealthy,
                rich=city_data.rich,
                total_population=city_data.total_population,
                x=city_data.x,
                y=city_data.y,
            )

        # Add resource nodes
        for resource_name, resource_data in self.resources.items():
            G.add_node(
                resource_name,
                node_type="resource",
                x=resource_data.x,
                y=resource_data.y,
                requirements=list(resource_data.requirements.keys()),
            )

        # Add production edges (city -> resource)
        for edge in self.production_edges:
            if edge.city in self.cities and edge.resource in self.resources:
                G.add_edge(
                    edge.city,
                    edge.resource,
                    edge_type="produces",
                    production_cost=edge.production_cost,
                )

        # Add distance edges (city -> city)
        for edge in self.distance_edges:
            if edge.city_a in self.cities and edge.city_b in self.cities:
                G.add_edge(
                    edge.city_a,
                    edge.city_b,
                    edge_type="distance",
                    distance=edge.distance,
                )

        # Add resource requirement edges (resource -> resource)
        for resource_name, resource_data in self.resources.items():
            for req_resource, amount in resource_data.requirements.items():
                if req_resource in self.resources:
                    G.add_edge(
                        req_resource,
                        resource_name,
                        edge_type="requires",
                        requirement_amount=amount,
                    )

        logger.info(
            f"Created NetworkX graph with {G.number_of_nodes()} nodes and {G.number_of_edges()} edges"
        )
        return G

    def create_optimization_dataset(self) -> "TradeDataset":
        """
        Create dataset optimized for supply chain optimization tasks.

        Returns:
            TradeDataset instance ready for GNN training
        """
        if self.graph is None:
            self.load_from_drawio()

        return TradeDataset(
            graph=self.graph,
            cities=self.cities,
            resources=self.resources,
            production_edges=self.production_edges,
            distance_edges=self.distance_edges,
        )

    def get_distance_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get distance matrix between cities.

        Returns:
            Tuple of (distance_matrix, city_names)
        """
        city_names = list(self.cities.keys())
        n_cities = len(city_names)
        city_to_idx = {city: idx for idx, city in enumerate(city_names)}

        # Initialize with infinite distances
        distance_matrix = np.full((n_cities, n_cities), np.inf)

        # Set diagonal to zero
        np.fill_diagonal(distance_matrix, 0)

        # Fill in direct distances
        for edge in self.distance_edges:
            if edge.city_a in city_to_idx and edge.city_b in city_to_idx:
                i = city_to_idx[edge.city_a]
                j = city_to_idx[edge.city_b]
                distance_matrix[i, j] = edge.distance
                distance_matrix[j, i] = edge.distance  # Symmetric

        # Use Floyd-Warshall to compute shortest paths
        for k in range(n_cities):
            for i in range(n_cities):
                for j in range(n_cities):
                    if (
                        distance_matrix[i, k] + distance_matrix[k, j]
                        < distance_matrix[i, j]
                    ):
                        distance_matrix[i, j] = (
                            distance_matrix[i, k] + distance_matrix[k, j]
                        )

        return distance_matrix, city_names


class TradeDataset:
    """Dataset class for GNN training and optimization."""

    def __init__(
        self,
        graph: nx.Graph,
        cities: Dict[str, CityData],
        resources: Dict[str, ResourceData],
        production_edges: List[ProductionEdge],
        distance_edges: List,
    ):
        """
        Initialize dataset.

        Args:
            graph: NetworkX graph representation
            cities: Dictionary of city data
            resources: Dictionary of resource data
            production_edges: List of production relationships
            distance_edges: List of distance relationships
        """
        self.graph = graph
        self.cities = cities
        self.resources = resources
        self.production_edges = production_edges
        self.distance_edges = distance_edges

        # Node mappings
        self.city_names = list(cities.keys())
        self.resource_names = list(resources.keys())
        self.city_to_idx = {city: idx for idx, city in enumerate(self.city_names)}
        self.resource_to_idx = {
            resource: idx for idx, resource in enumerate(self.resource_names)
        }

        # Create PyTorch Geometric data
        self.hetero_data = self._create_hetero_data()

    def _create_hetero_data(self) -> HeteroData:
        """
        Create PyTorch Geometric HeteroData object.

        Returns:
            HeteroData object ready for GNN training
        """
        data = HeteroData()

        # City node features
        city_features = []
        for city_name in self.city_names:
            city = self.cities[city_name]
            features = [
                city.poor / 1000.0,  # Normalize population
                city.wealthy / 100.0,
                city.rich / 10.0,
                city.total_population / 1110.0,  # Max possible population
                city.x / 1500.0,  # Normalize coordinates (assuming max canvas size)
                city.y / 1400.0,
            ]
            city_features.append(features)

        data["city"].x = torch.tensor(city_features, dtype=torch.float)
        data["city"].num_nodes = len(self.city_names)

        # Resource node features
        resource_features = []
        for resource_name in self.resource_names:
            resource = self.resources[resource_name]
            features = [
                len(resource.requirements),  # Number of input requirements
                resource.x / 2000.0,  # Normalize coordinates
                resource.y / 1200.0,
                1.0 if resource.requirements else 0.0,  # Is processed good
            ]
            resource_features.append(features)

        data["resource"].x = torch.tensor(resource_features, dtype=torch.float)
        data["resource"].num_nodes = len(self.resource_names)

        # Production edges (city -> resource)
        production_src, production_dst, production_attrs = [], [], []
        for edge in self.production_edges:
            if edge.city in self.city_to_idx and edge.resource in self.resource_to_idx:
                production_src.append(self.city_to_idx[edge.city])
                production_dst.append(self.resource_to_idx[edge.resource])
                production_attrs.append(
                    [edge.production_cost / 100.0]
                )  # Normalize cost

        if production_src:
            data["city", "produces", "resource"].edge_index = torch.tensor(
                [production_src, production_dst], dtype=torch.long
            )
            data["city", "produces", "resource"].edge_attr = torch.tensor(
                production_attrs, dtype=torch.float
            )

        # Supply edges (resource -> city) - reverse of production for bipartite structure
        if production_src:
            data["resource", "supplied_to", "city"].edge_index = torch.tensor(
                [production_dst, production_src], dtype=torch.long
            )
            data["resource", "supplied_to", "city"].edge_attr = torch.tensor(
                production_attrs, dtype=torch.float
            )

        # Resource requirement edges (resource -> resource)
        req_src, req_dst, req_attrs = [], [], []
        for resource_name, resource_data in self.resources.items():
            if resource_name in self.resource_to_idx:
                dst_idx = self.resource_to_idx[resource_name]
                for req_resource, amount in resource_data.requirements.items():
                    if req_resource in self.resource_to_idx:
                        src_idx = self.resource_to_idx[req_resource]
                        req_src.append(src_idx)
                        req_dst.append(dst_idx)
                        req_attrs.append([amount])

        if req_src:
            data["resource", "requires", "resource"].edge_index = torch.tensor(
                [req_src, req_dst], dtype=torch.long
            )
            data["resource", "requires", "resource"].edge_attr = torch.tensor(
                req_attrs, dtype=torch.float
            )

        # City distance edges (city -> city)
        dist_src, dist_dst, dist_attrs = [], [], []
        for edge in self.distance_edges:
            if edge.city_a in self.city_to_idx and edge.city_b in self.city_to_idx:
                src_idx = self.city_to_idx[edge.city_a]
                dst_idx = self.city_to_idx[edge.city_b]
                dist_src.extend([src_idx, dst_idx])  # Add both directions
                dist_dst.extend([dst_idx, src_idx])
                dist_attrs.extend(
                    [[edge.distance / 10.0], [edge.distance / 10.0]]
                )  # Normalize distance

        if dist_src:
            data["city", "connected_to", "city"].edge_index = torch.tensor(
                [dist_src, dist_dst], dtype=torch.long
            )
            data["city", "connected_to", "city"].edge_attr = torch.tensor(
                dist_attrs, dtype=torch.float
            )

        logger.info(
            f"Created HeteroData with {data.num_nodes} total nodes and {data.num_edges} total edges"
        )
        return data

    def get_production_matrix(self) -> torch.Tensor:
        """
        Get binary production capability matrix (cities x resources).

        Returns:
            Binary tensor indicating which cities can produce which resources
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        production_matrix = torch.zeros(n_cities, n_resources, dtype=torch.float)

        for edge in self.production_edges:
            if edge.city in self.city_to_idx and edge.resource in self.resource_to_idx:
                city_idx = self.city_to_idx[edge.city]
                resource_idx = self.resource_to_idx[edge.resource]
                production_matrix[city_idx, resource_idx] = 1.0

        return production_matrix

    def get_cost_matrix(self) -> torch.Tensor:
        """
        Get production cost matrix (cities x resources).

        Returns:
            Tensor with production costs, inf for impossible productions
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        cost_matrix = torch.full((n_cities, n_resources), float("inf"))

        for edge in self.production_edges:
            if edge.city in self.city_to_idx and edge.resource in self.resource_to_idx:
                city_idx = self.city_to_idx[edge.city]
                resource_idx = self.resource_to_idx[edge.resource]
                cost_matrix[city_idx, resource_idx] = edge.production_cost

        return cost_matrix

    def create_train_test_split(
        self, test_ratio: float = 0.2
    ) -> Tuple["TradeDataset", "TradeDataset"]:
        """
        Create train/test split for link prediction tasks.

        Args:
            test_ratio: Ratio of edges to use for testing

        Returns:
            Tuple of (train_dataset, test_dataset)
        """
        # For now, return the same dataset for both (can be enhanced later)
        # In practice, you'd remove some edges for testing
        return self, self

    def __len__(self) -> int:
        """Return number of production relationships."""
        return len(self.production_edges)

    def summary(self) -> Dict:
        """
        Get dataset summary statistics.

        Returns:
            Dictionary with summary information
        """
        return {
            "num_cities": len(self.city_names),
            "num_resources": len(self.resource_names),
            "num_production_edges": len(self.production_edges),
            "num_distance_edges": len(self.distance_edges),
            "total_population": sum(
                city.total_population for city in self.cities.values()
            ),
            "avg_production_cost": np.mean(
                [edge.production_cost for edge in self.production_edges]
            ),
            "city_features_dim": self.hetero_data["city"].x.shape[1],
            "resource_features_dim": self.hetero_data["resource"].x.shape[1],
        }

    def get_distance_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Get distance matrix between cities.

        Returns:
            Tuple of (distance_matrix, city_names)
        """
        city_names = list(self.cities.keys())
        n_cities = len(city_names)
        city_to_idx = {city: idx for idx, city in enumerate(city_names)}

        # Initialize with infinite distances
        distance_matrix = np.full((n_cities, n_cities), np.inf)

        # Set diagonal to zero
        np.fill_diagonal(distance_matrix, 0)

        # Fill in direct distances
        for edge in self.distance_edges:
            if edge.city_a in city_to_idx and edge.city_b in city_to_idx:
                i = city_to_idx[edge.city_a]
                j = city_to_idx[edge.city_b]
                distance_matrix[i, j] = edge.distance
                distance_matrix[j, i] = edge.distance  # Symmetric

        # Use Floyd-Warshall to compute shortest paths
        for k in range(n_cities):
            for i in range(n_cities):
                for j in range(n_cities):
                    if (
                        distance_matrix[i, k] + distance_matrix[k, j]
                        < distance_matrix[i, j]
                    ):
                        distance_matrix[i, j] = (
                            distance_matrix[i, k] + distance_matrix[k, j]
                        )

        return distance_matrix, city_names
