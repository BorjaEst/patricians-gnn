"""
Patricians IV Supply Chain Optimization with Graph Neural Networks.

A GNN-based system for optimizing medieval trade networks in Patricians IV,
focusing on minimizing transportation costs while ensuring equal distribution.
"""

from .data import TradeDataLoader, TradeDataset
from .drawio_parser import CityData, DrawIOParser, ProductionEdge, ResourceData
from .models import TradeNetworkGNN
from .optimization import AllocationPlan, SupplyChainOptimizer
from .training import TradeNetworkTrainer, TrainingResults
from .visualization import BasicVisualizer

__version__ = "0.1.0"
__author__ = "Borja"

__all__ = [
    # Core components
    "TradeDataLoader",
    "TradeDataset",
    "DrawIOParser",
    # Models and training
    "TradeNetworkGNN",
    "TradeNetworkTrainer",
    # Optimization
    "SupplyChainOptimizer",
    # Visualization
    "BasicVisualizer",
    # CLI
    "app",
]
