"""Data loading and preprocessing for Patricians IV trade networks."""

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import networkx as nx
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import HeteroData

from .drawio_parser import DrawIOParser


class TradeDataLoader:
    """Load and preprocess Patricians IV trade network data."""

    def __init__(self, data_path: Union[str, Path]):
        """Initialize with path to trade data file."""
        self.data_path = Path(data_path)
        self.cities = []
        self.goods = []
        self.trade_links = []
        self.graph = None

    def load_from_xml(self) -> nx.Graph:
        """Load trade network from XML/DrawIO files or fall back to hardcoded data."""
        # Try to load from DrawIO files first
        try:
            return self._load_from_drawio_files()
        except (FileNotFoundError, Exception) as e:
            print(f"Failed to load from DrawIO files: {e}")
            print("Falling back to hardcoded trade network data...")
            self._create_hardcoded_network()
            return self.graph

    def _load_from_drawio_files(self) -> nx.Graph:
        """Load trade network from DrawIO XML files."""
        # Assume DrawIO files are in the data directory relative to data_path
        data_dir = self.data_path.parent if self.data_path.is_file() else self.data_path

        parser = DrawIOParser(data_dir)
        cities, resources, relationships = parser.parse_all()

        # Extract unique city and resource names
        self.cities = [city["name"] for city in cities]
        self.goods = [resource["name"] for resource in resources]

        # Create NetworkX graph
        self.graph = nx.MultiDiGraph()

        # Add city nodes
        for city in cities:
            self.graph.add_node(
                city["name"],
                node_type="city",
                population=city["population"],
                produces=city["produces"],
            )

        # Add resource nodes
        for resource in resources:
            self.graph.add_node(
                resource["name"],
                node_type="good",
                requirements=resource.get("requirements", {}),
            )

        # Add production relationships
        for rel in relationships:
            if rel["relationship_type"] == "produces":
                self.graph.add_edge(
                    rel["city"],
                    rel["resource"],
                    edge_type="produces",
                    weight=rel.get("weight", 1.0),
                )

        # Add resource requirement edges (from resources.drawio)
        for resource in resources:
            for req_resource, req_amount in resource.get("requirements", {}).items():
                if req_resource in self.goods:
                    self.graph.add_edge(
                        resource["name"],
                        req_resource,
                        edge_type="requires",
                        weight=req_amount,
                    )

        print(
            f"Loaded {len(self.cities)} cities and {len(self.goods)} goods from DrawIO files"
        )
        print(
            f"Created graph with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges"
        )

        return self.graph

    def _create_hardcoded_network(self) -> None:
        """Create the trade network from hardcoded data."""
        # Cities from your README
        self.cities = [
            "Alborg",
            "Bergen",
            "Bremen",
            "Bruges",
            "Danzig",
            "Edinburg",
            "Hamburg",
            "London",
            "Lubeck",
            "Malmo",
            "Oslo",
            "Reval",
            "Riga",
            "Rostock",
            "Stettin",
            "Stockholm",
            "Visby",
        ]

        # Goods from your README
        self.goods = [
            "Wood",
            "Brick",
            "Grain",
            "Hemp",
            "Wool",
            "Iron",
            "Honey",
            "Salt",
            "Tools",
            "Mead",
            "Textile",
            "Beer",
            "Fish",
            "Clothing",
            "Cheese",
            "Pitch",
            "Pelts",
            "Meat",
            "Wine",
        ]

        # City -> Good production relationships
        city_productions = {
            "Alborg": ["Grain", "Hemp", "Wool", "Meat"],
            "Bergen": ["Wood", "Brick", "Iron", "Fish", "Meat", "Clothing"],
            "Bremen": ["Wood", "Grain", "Hemp", "Wool", "Tools", "Beer"],
            "Bruges": ["Grain", "Hemp", "Wool", "Wine"],
            "Danzig": ["Wood", "Brick", "Honey", "Pitch", "Clothing"],
            "Edinburg": ["Wood", "Hemp", "Iron", "Mead", "Textile"],
            "Hamburg": ["Brick", "Grain", "Tools", "Beer", "Salt"],
            "London": ["Brick", "Grain", "Wool", "Textile"],
            "Lubeck": ["Grain", "Hemp", "Tools", "Beer", "Salt"],
            "Malmo": ["Wood", "Brick", "Wool", "Cheese"],
            "Oslo": ["Wood", "Brick", "Iron", "Fish", "Mead"],
            "Reval": ["Wood", "Brick", "Iron", "Clothing", "Pelts"],
            "Riga": ["Wood", "Hemp", "Honey", "Pelts"],
            "Rostock": ["Grain", "Hemp", "Honey", "Tools", "Beer"],
            "Stettin": ["Grain", "Hemp", "Honey", "Tools", "Pitch"],
            "Stockholm": ["Wood", "Hemp", "Iron", "Mead", "Fish"],
            "Visby": ["Brick", "Hemp", "Honey", "Cheese"],
        }

        # Good -> Good production dependencies
        good_dependencies = {
            "Wood": ["Salt", "Tools", "Pitch"],
            "Grain": ["Beer"],
            "Hemp": ["Fish", "Pelts"],
            "Wool": ["Textile"],
            "Iron": ["Tools"],
            "Honey": ["Mead"],
            "Salt": ["Fish", "Meat"],
            "Textile": ["Clothing"],
            "Tools": ["Pelts"],
        }

        # Create bipartite graph
        self.graph = nx.Graph()

        # Add nodes with types
        for city in self.cities:
            self.graph.add_node(city, node_type="city")

        for good in self.goods:
            self.graph.add_node(good, node_type="good")

        # Add city -> good edges (production)
        for city, goods_produced in city_productions.items():
            for good in goods_produced:
                self.graph.add_edge(city, good, edge_type="produces")

        # Add good -> good edges (dependencies)
        for input_good, output_goods in good_dependencies.items():
            for output_good in output_goods:
                self.graph.add_edge(input_good, output_good, edge_type="requires")

    def to_hetero_data(self) -> HeteroData:
        """Convert NetworkX graph to PyTorch Geometric HeteroData."""
        if self.graph is None:
            self.load_from_xml()

        data = HeteroData()

        # Create node mappings
        city_to_idx = {city: i for i, city in enumerate(self.cities)}
        good_to_idx = {good: i for i, good in enumerate(self.goods)}

        # Add node features (start with simple ones)
        data["city"].x = torch.eye(len(self.cities))  # One-hot encoding
        data["good"].x = torch.eye(len(self.goods))  # One-hot encoding

        # Extract edges by type
        city_good_edges = []  # produces
        good_good_edges = []  # requires

        for u, v, edge_data in self.graph.edges(data=True):
            edge_type = edge_data.get("edge_type", "unknown")

            if edge_type == "produces":
                if u in city_to_idx and v in good_to_idx:
                    city_good_edges.append([city_to_idx[u], good_to_idx[v]])

            elif edge_type == "requires":
                if u in good_to_idx and v in good_to_idx:
                    good_good_edges.append([good_to_idx[u], good_to_idx[v]])

        # Add edge indices
        if city_good_edges:
            data["city", "produces", "good"].edge_index = (
                torch.tensor(city_good_edges, dtype=torch.long).t().contiguous()
            )

        if good_good_edges:
            data["good", "requires", "good"].edge_index = (
                torch.tensor(good_good_edges, dtype=torch.long).t().contiguous()
            )

        return data

    def get_statistics(self) -> Dict[str, int]:
        """Get basic network statistics."""
        if self.graph is None:
            self.load_from_xml()

        return {
            "num_cities": len(self.cities),
            "num_goods": len(self.goods),
            "num_nodes": self.graph.number_of_nodes(),
            "num_edges": self.graph.number_of_edges(),
            "num_produces_edges": len(
                [
                    e
                    for e in self.graph.edges(data=True)
                    if e[2].get("edge_type") == "produces"
                ]
            ),
            "num_requires_edges": len(
                [
                    e
                    for e in self.graph.edges(data=True)
                    if e[2].get("edge_type") == "requires"
                ]
            ),
        }


class TradeDataset:
    """Dataset wrapper for training and evaluation."""

    def __init__(self, data_loader: TradeDataLoader):
        """Initialize with a data loader."""
        self.data_loader = data_loader
        self.hetero_data = data_loader.to_hetero_data()

    def train_test_split(
        self, test_ratio: float = 0.2
    ) -> Tuple[HeteroData, HeteroData]:
        """Split edges into train/test sets."""
        # TODO: Implement proper edge splitting for link prediction
        return self.hetero_data, self.hetero_data

    def negative_sampling(self, num_negatives: int = None) -> torch.Tensor:
        """Generate negative edges for link prediction."""
        # TODO: Implement negative edge sampling
        pass
