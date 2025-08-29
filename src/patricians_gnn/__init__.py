"""
Patricians IV Supply Chain Optimization with Graph Neural Networks.

A GNN-based system for optimizing medieval trade networks in Patricians IV,
focusing on minimizing transportation costs while ensuring equal distribution.
"""

from .data import TradeDataLoader, TradeDataset
from .drawio_parser import CityData, DrawIOParser, ProductionEdge, ResourceData
from .models import GNNTrainer, SimpleHeteroGNN, TradeNetworkGNN
from .optimization import AllocationPlan, SupplyChainOptimizer
from .training import StreamlinedTrainer, TrainingResults
from .visualization import BasicVisualizer

__version__ = "0.1.0"
__author__ = "Borja"

__all__ = [
    # Data loading and parsing
    "TradeDataLoader",
    "TradeDataset",
    "DrawIOParser",
    "CityData",
    "ResourceData",
    "ProductionEdge",
    # GNN models
    "TradeNetworkGNN",
    "SimpleHeteroGNN",
    "GNNTrainer",
    # Training
    "StreamlinedTrainer",
    "TrainingResults",
    # Optimization
    "SupplyChainOptimizer",
    "AllocationPlan",
    # Visualization
    "BasicVisualizer",
]
