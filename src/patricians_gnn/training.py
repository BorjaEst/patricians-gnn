"""
Training framework for supply chain optimization models.

This module provides streamlined training for GNN models with
multi-task learning for production and supply prediction.
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import TradeDataset
from .models import TradeNetworkGNN

logger = logging.getLogger(__name__)


class TradeNetworkTrainer:
    """
    Specialized trainer for TradeNetworkGNN models.

    Optimized specifically for supply chain optimization tasks
    with the TradeNetworkGNN architecture.
    """

    def __init__(
        self, model: TradeNetworkGNN, dataset: TradeDataset, device: str = "auto"
    ):
        """
        Initialize the trainer for TradeNetworkGNN.

        Args:
            model: TradeNetworkGNN model to train
            dataset: TradeDataset instance
            device: Device to use ('auto', 'cpu', 'cuda')
        """
        # Device selection
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = model.to(self.device)
        self.dataset = dataset

        # Optimization setup
        self.optimizer = None
        self.scheduler = None

        # Training state
        self.training_history = {}
        self.best_accuracy = 0.0
        self.best_model_state = None

        logger.info(f"Initialized TradeNetworkTrainer on device: {self.device}")
        logger.info(f"Model: {type(model).__name__}")
        logger.info(
            f"Dataset: {len(dataset.city_names)} cities, {len(dataset.resource_names)} resources"
        )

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

    def train_step(self, data, production_targets) -> Dict[str, float]:
        """Single training step."""
        self.model.train()

        # Forward pass
        embeddings = self.model(data)
        production_pred = self.model.estimate_production(
            embeddings["city"], embeddings["resource"]
        )

        # Compute loss
        production_loss = F.binary_cross_entropy(production_pred, production_targets)

        # Backward pass
        self.optimizer.zero_grad()
        production_loss.backward()
        self.optimizer.step()

        return {
            "total_loss": production_loss.item(),
            "production_loss": production_loss.item(),
        }

    def evaluate(self, data, production_targets) -> Dict[str, float]:
        """Evaluate model performance."""
        self.model.eval()

        with torch.no_grad():
            embeddings = self.model(data)
            production_pred = self.model.estimate_production(
                embeddings["city"], embeddings["resource"]
            )

            production_loss = F.binary_cross_entropy(
                production_pred, production_targets
            )
            production_acc = (
                ((production_pred > 0.5) == (production_targets > 0.5)).float().mean()
            )

        return {
            "production_loss": production_loss.item(),
            "production_accuracy": production_acc.item(),
        }

    def train_multi_task(
        self,
        epochs: int = 100,
        learning_rate: float = 0.01,
        weight_decay: float = 1e-4,
        target_accuracy: float = 0.85,
        early_stopping_patience: int = 20,
        verbose: bool = True,
    ) -> "TrainingResults":
        """
        Train model for production and supply prediction simultaneously.

        Args:
            epochs: Maximum number of training epochs
            learning_rate: Learning rate for optimization
            weight_decay: Weight decay for regularization
            target_accuracy: Target accuracy for early stopping
            early_stopping_patience: Patience for early stopping
            verbose: Whether to print training progress

        Returns:
            TrainingResults object with training history and metrics
        """
        logger.info(f"Starting multi-task training for {epochs} epochs")
        logger.info(f"Target accuracy: {target_accuracy:.3f}")

        start_time = time.time()

        # Setup optimization
        self.setup_optimization(lr=learning_rate, weight_decay=weight_decay)

        # Prepare data
        data = self.dataset.hetero_data.to(self.device)
        production_targets = self.dataset.get_production_matrix().to(self.device)

        # Training history
        history = {
            "epoch": [],
            "loss": [],
            "production_accuracy": [],
            "learning_rate": [],
            "time_per_epoch": [],
        }

        best_accuracy = 0.0
        epochs_without_improvement = 0

        for epoch in range(epochs):
            epoch_start = time.time()

            # Training step
            train_metrics = self.train_step(data, production_targets)

            # Evaluation step
            eval_metrics = self.evaluate(data, production_targets)

            # Update scheduler
            self.scheduler.step(eval_metrics["production_loss"])
            current_lr = self.optimizer.param_groups[0]["lr"]

            # Record metrics
            epoch_time = time.time() - epoch_start
            history["epoch"].append(epoch + 1)
            history["loss"].append(eval_metrics["production_loss"])
            history["production_accuracy"].append(eval_metrics["production_accuracy"])
            history["learning_rate"].append(current_lr)
            history["time_per_epoch"].append(epoch_time)

            # Check for improvement
            if eval_metrics["production_accuracy"] > best_accuracy:
                best_accuracy = eval_metrics["production_accuracy"]
                self.best_accuracy = best_accuracy
                self.best_model_state = self.model.state_dict().copy()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            # Print progress
            if verbose and (epoch + 1) % 20 == 0:
                logger.info(
                    f"Epoch {epoch+1:3d}/{epochs}: "
                    f"Loss: {eval_metrics['production_loss']:.4f}, "
                    f"Acc: {eval_metrics['production_accuracy']:.4f}, "
                    f"Best: {best_accuracy:.4f}, "
                    f"LR: {current_lr:.6f}, "
                    f"Time: {epoch_time:.2f}s"
                )

            # Early stopping checks
            if eval_metrics["production_accuracy"] >= target_accuracy:
                logger.info(
                    f"Target accuracy {target_accuracy:.3f} reached at epoch {epoch+1}"
                )
                break

            if epochs_without_improvement >= early_stopping_patience:
                logger.info(
                    f"Early stopping after {epochs_without_improvement} epochs without improvement"
                )
                break

        # Training completed
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f}s ({total_time/60:.1f}m)")
        logger.info(f"Best accuracy: {best_accuracy:.4f}")

        # Restore best model
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
            logger.info("Restored best model state")

        # Store training history
        self.training_history = history

        return TrainingResults(
            history=history,
            best_accuracy=best_accuracy,
            total_time=total_time,
            epochs_completed=len(history["epoch"]),
            target_reached=best_accuracy >= target_accuracy,
        )

    def get_embeddings(self, data) -> Dict[str, torch.Tensor]:
        """Get learned embeddings for cities and resources."""
        self.model.eval()
        data = data.to(self.device)

        with torch.no_grad():
            embeddings = self.model(data)

        return {
            "cities": embeddings["city"].cpu(),
            "resources": embeddings["resource"].cpu(),
        }

    def evaluate_final_performance(self) -> Dict[str, float]:
        """
        Evaluate final model performance on multiple metrics.

        Returns:
            Dictionary with comprehensive evaluation metrics
        """
        logger.info("Evaluating final model performance")

        data = self.dataset.hetero_data.to(self.device)
        production_targets = self.dataset.get_production_matrix().to(self.device)

        # Get embeddings and predictions
        embeddings = self.get_embeddings(data)

        with torch.no_grad():
            production_pred = self.model.estimate_production(
                embeddings["cities"].to(self.device),
                embeddings["resources"].to(self.device),
            )

        # Compute comprehensive metrics
        production_loss = F.binary_cross_entropy(
            production_pred, production_targets
        ).item()
        production_accuracy = (
            ((production_pred > 0.5) == (production_targets > 0.5))
            .float()
            .mean()
            .item()
        )

        # True positives, false positives, etc.
        pred_binary = (production_pred > 0.5).float()
        target_binary = production_targets

        tp = (pred_binary * target_binary).sum().item()
        fp = (pred_binary * (1 - target_binary)).sum().item()
        tn = ((1 - pred_binary) * (1 - target_binary)).sum().item()
        fn = ((1 - pred_binary) * target_binary).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (
            2 * (precision * recall) / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        # Embedding quality metrics
        city_emb_std = embeddings["cities"].std().item()
        resource_emb_std = embeddings["resources"].std().item()

        metrics = {
            "production_loss": production_loss,
            "production_accuracy": production_accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1_score,
            "true_positives": tp,
            "false_positives": fp,
            "true_negatives": tn,
            "false_negatives": fn,
            "city_embedding_std": city_emb_std,
            "resource_embedding_std": resource_emb_std,
            "total_predictions": production_pred.numel(),
            "positive_predictions": pred_binary.sum().item(),
            "positive_targets": target_binary.sum().item(),
        }

        logger.info(f"Final Performance Metrics:")
        logger.info(f"  Accuracy: {production_accuracy:.4f}")
        logger.info(f"  Precision: {precision:.4f}")
        logger.info(f"  Recall: {recall:.4f}")
        logger.info(f"  F1-Score: {f1_score:.4f}")

        return metrics

    def save_model(self, output_path: str) -> None:
        """
        Save trained model and metadata.

        Args:
            output_path: Directory to save model files
        """
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save model state
        model_path = output_dir / "model.pt"
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_class": type(self.model).__name__,
                "model_config": {
                    "hidden_dim": getattr(self.model, "hidden_dim", None),
                    "num_layers": getattr(self.model, "num_layers", None),
                    "dropout": getattr(self.model, "dropout", None),
                },
            },
            model_path,
        )

        # Save training history
        history_path = output_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.training_history, f, indent=2)

        # Save dataset metadata
        metadata_path = output_dir / "dataset_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(
                {
                    "dataset_summary": self.dataset.summary(),
                    "city_names": self.dataset.city_names,
                    "resource_names": self.dataset.resource_names,
                },
                f,
                indent=2,
            )

        logger.info(f"Model saved to {output_dir}")

    def load_model(self, model_path: str) -> None:
        """
        Load pre-trained model.

        Args:
            model_path: Path to saved model file
        """
        checkpoint = torch.load(model_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Model loaded from {model_path}")


class TrainingResults:
    """
    Container for training results and metrics.
    """

    def __init__(
        self,
        history: Dict,
        best_accuracy: float,
        total_time: float,
        epochs_completed: int,
        target_reached: bool,
    ):
        """
        Initialize training results.

        Args:
            history: Training history dictionary
            best_accuracy: Best accuracy achieved
            total_time: Total training time in seconds
            epochs_completed: Number of epochs completed
            target_reached: Whether target accuracy was reached
        """
        self.history = history
        self.best_accuracy = best_accuracy
        self.total_time = total_time
        self.epochs_completed = epochs_completed
        self.target_reached = target_reached

    def summary(self) -> str:
        """
        Get summary string of training results.

        Returns:
            Formatted summary string
        """
        summary = f"""
Training Results Summary:
========================
Epochs Completed: {self.epochs_completed}
Best Accuracy: {self.best_accuracy:.4f}
Total Time: {self.total_time:.2f}s ({self.total_time/60:.1f}m)
Target Reached: {self.target_reached}
Avg Time per Epoch: {self.total_time/self.epochs_completed:.2f}s
Final Loss: {self.history['loss'][-1]:.4f}
        """.strip()
        return summary

    def is_successful(
        self, min_accuracy: float = 0.8, max_time_minutes: float = 3.0
    ) -> bool:
        """
        Check if training was successful based on criteria.

        Args:
            min_accuracy: Minimum acceptable accuracy
            max_time_minutes: Maximum acceptable training time in minutes

        Returns:
            True if training was successful
        """
        return self.best_accuracy >= min_accuracy and self.total_time <= (
            max_time_minutes * 60
        )
