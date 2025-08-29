"""Training utilities for GNN models."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score, roc_auc_score
from torch_geometric.data import HeteroData
from tqdm import tqdm

from .data import TradeDataset
from .models import SimpleTradeGNN


class LinkPredictionTrainer:
    """Trainer for link prediction tasks."""

    def __init__(
        self,
        model: SimpleTradeGNN,
        dataset: TradeDataset,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-4,
        device: str = "cpu",
    ):
        """Initialize trainer.

        Args:
            model: GNN model to train
            dataset: Training dataset
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            device: Device to run training on
        """
        self.model = model.to(device)
        self.dataset = dataset
        self.device = device

        self.optimizer = optim.Adam(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.criterion = nn.BCELoss()

        # Training history
        self.train_losses = []
        self.val_metrics = []

    def train_epoch(self, data: HeteroData) -> float:
        """Train for one epoch."""
        self.model.train()
        self.optimizer.zero_grad()

        # Forward pass
        node_embeddings = self.model(data)

        # Generate positive and negative edges for training
        pos_edges, neg_edges = self._sample_edges(data)

        # Predict links
        pos_predictions = self.model.predict_links(node_embeddings, pos_edges)
        neg_predictions = self.model.predict_links(node_embeddings, neg_edges)

        # Compute loss
        loss = 0.0
        for edge_type in pos_predictions:
            # Positive loss
            pos_targets = torch.ones_like(pos_predictions[edge_type])
            loss += self.criterion(pos_predictions[edge_type], pos_targets)

            # Negative loss
            neg_targets = torch.zeros_like(neg_predictions[edge_type])
            loss += self.criterion(neg_predictions[edge_type], neg_targets)

        # Backward pass
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate(self, data: HeteroData) -> Dict[str, float]:
        """Evaluate model performance."""
        self.model.eval()

        with torch.no_grad():
            node_embeddings = self.model(data)

            # Generate test edges
            pos_edges, neg_edges = self._sample_edges(data, is_eval=True)

            # Predict links
            pos_predictions = self.model.predict_links(node_embeddings, pos_edges)
            neg_predictions = self.model.predict_links(node_embeddings, neg_edges)

            # Compute metrics
            metrics = {}
            for edge_type in pos_predictions:
                # Combine positive and negative predictions
                y_true = (
                    torch.cat(
                        [
                            torch.ones_like(pos_predictions[edge_type]),
                            torch.zeros_like(neg_predictions[edge_type]),
                        ]
                    )
                    .cpu()
                    .numpy()
                )

                y_scores = (
                    torch.cat([pos_predictions[edge_type], neg_predictions[edge_type]])
                    .cpu()
                    .numpy()
                )

                # Compute AUC metrics
                try:
                    auc = roc_auc_score(y_true, y_scores)
                    ap = average_precision_score(y_true, y_scores)

                    metrics[f"{edge_type}_auc"] = auc
                    metrics[f"{edge_type}_ap"] = ap
                except ValueError:
                    # Handle edge case where only one class is present
                    metrics[f"{edge_type}_auc"] = 0.5
                    metrics[f"{edge_type}_ap"] = 0.5

        return metrics

    def train(
        self, num_epochs: int = 100, eval_every: int = 10, verbose: bool = True
    ) -> Dict[str, List[float]]:
        """Train the model for multiple epochs."""
        data = self.dataset.hetero_data.to(self.device)

        if verbose:
            pbar = tqdm(range(num_epochs), desc="Training")
        else:
            pbar = range(num_epochs)

        for epoch in pbar:
            # Training step
            train_loss = self.train_epoch(data)
            self.train_losses.append(train_loss)

            # Evaluation step
            if epoch % eval_every == 0:
                metrics = self.evaluate(data)
                self.val_metrics.append(metrics)

                if verbose:
                    metrics_str = ", ".join(
                        [f"{k}: {v:.3f}" for k, v in metrics.items()]
                    )
                    pbar.set_postfix_str(f"Loss: {train_loss:.3f}, {metrics_str}")

        return {"train_losses": self.train_losses, "val_metrics": self.val_metrics}

    def _sample_edges(
        self, data: HeteroData, num_negatives: int = None, is_eval: bool = False
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Sample positive and negative edges for training/evaluation."""
        pos_edges = {}
        neg_edges = {}

        # Sample produces edges (city -> good)
        if ("city", "produces", "good") in data.edge_index_dict:
            edge_index = data.edge_index_dict[("city", "produces", "good")]
            pos_edges["produces"] = edge_index

            # Generate negative edges
            num_cities = data["city"].x.size(0)
            num_goods = data["good"].x.size(0)
            num_pos = edge_index.size(1)

            if num_negatives is None:
                num_negatives = num_pos

            # Random negative sampling
            neg_city_idx = torch.randint(0, num_cities, (num_negatives,))
            neg_good_idx = torch.randint(0, num_goods, (num_negatives,))
            neg_edges["produces"] = torch.stack([neg_city_idx, neg_good_idx])

        # Sample requires edges (good -> good)
        if ("good", "requires", "good") in data.edge_index_dict:
            edge_index = data.edge_index_dict[("good", "requires", "good")]
            pos_edges["requires"] = edge_index

            # Generate negative edges
            num_goods = data["good"].x.size(0)
            num_pos = edge_index.size(1)

            if num_negatives is None:
                num_negatives = num_pos

            neg_good1_idx = torch.randint(0, num_goods, (num_negatives,))
            neg_good2_idx = torch.randint(0, num_goods, (num_negatives,))
            neg_edges["requires"] = torch.stack([neg_good1_idx, neg_good2_idx])

        return pos_edges, neg_edges


def create_trainer(
    dataset: TradeDataset,
    hidden_dim: int = 64,
    num_layers: int = 3,
    learning_rate: float = 0.01,
    device: str = "cpu",
) -> LinkPredictionTrainer:
    """Create a configured trainer instance."""

    # Get input dimensions from dataset
    city_dim = dataset.hetero_data["city"].x.size(1)
    good_dim = dataset.hetero_data["good"].x.size(1)

    # Create model
    model = SimpleTradeGNN(
        city_input_dim=city_dim,
        good_input_dim=good_dim,
        hidden_dim=hidden_dim,
    )

    # Create trainer
    trainer = LinkPredictionTrainer(
        model=model, dataset=dataset, learning_rate=learning_rate, device=device
    )

    return trainer
