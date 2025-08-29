"""
Patricians IV GNN - Graph Neural Network analysis of medieval trade networks.

A modern implementation using PyTorch Geometric to analyze trade relationships
between Hanseatic League cities and resources in the Patricians IV universe.
"""

__version__ = "0.1.0"
__author__ = "Borja"
__email__ = "borja@example.com"

from .data import TradeDataLoader, TradeDataset
from .evaluation import evaluate_model, predict_trade_links, visualize_embeddings
from .models import LinkPredictor, SimpleHeteroGNN, SimpleTradeGNN, TradeNetworkGNN
from .training import LinkPredictionTrainer, create_trainer

__all__ = [
    "TradeNetworkGNN",
    "SimpleTradeGNN",
    "LinkPredictor",
    "SimpleHeteroGNN",
    "TradeDataLoader",
    "TradeDataset",
    "LinkPredictionTrainer",
    "create_trainer",
    "evaluate_model",
    "predict_trade_links",
    "visualize_embeddings",
]
