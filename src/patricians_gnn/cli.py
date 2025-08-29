"""Command line interface for Patricians IV GNN."""

import json
from pathlib import Path
from typing import Optional

import torch
import typer
from rich.console import Console
from rich.progress import track
from rich.table import Table

from .data import TradeDataLoader
from .drawio_parser import DrawIOParser
from .evaluation import predict_trade_links, visualize_embeddings
from .training import create_trainer

app = typer.Typer(
    name="patricians-gnn",
    help="Graph Neural Network analysis of Patricians IV trade networks",
    add_completion=False,
)
console = Console()


@app.command()
def train(
    data_path: Path = typer.Option(
        "data", "--data", "-d", help="Path to the trade network data directory"
    ),
    output_dir: Path = typer.Option(
        "outputs", "--output", "-o", help="Directory to save model and results"
    ),
    epochs: int = typer.Option(100, "--epochs", "-e", help="Number of training epochs"),
    learning_rate: float = typer.Option(
        0.01, "--lr", help="Learning rate for training"
    ),
    hidden_dim: int = typer.Option(64, "--hidden-dim", help="Hidden dimension size"),
    gpu: bool = typer.Option(False, "--gpu", help="Use GPU if available"),
):
    """Train a GNN model on the trade network data."""
    from .data import TradeDataset

    console.print(f"🏛️ Training Patricians IV GNN", style="bold blue")
    console.print(f"Data: {data_path}")
    console.print(f"Output: {output_dir}")
    console.print(f"Epochs: {epochs}, LR: {learning_rate}, Hidden: {hidden_dim}")

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        console.print("📁 Loading trade network data...")
        loader = TradeDataLoader(data_path)
        graph = loader.load_from_xml()
        dataset = TradeDataset(loader)

        console.print(
            f"✅ Loaded: {len(loader.cities)} cities, {len(loader.goods)} goods"
        )

        # Create trainer
        device = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        console.print(f"🚀 Training on device: {device}")

        trainer = create_trainer(
            dataset=dataset,
            hidden_dim=hidden_dim,
            learning_rate=learning_rate,
            device=device,
        )

        # Train model
        console.print("🎯 Starting training...")
        training_history = trainer.train(num_epochs=epochs)

        # Save model
        model_path = output_dir / "model.pt"
        torch.save(trainer.model.state_dict(), model_path)

        # Save training history
        history_path = output_dir / "training_history.json"
        with open(history_path, "w") as f:
            # Convert numpy arrays to lists for JSON serialization
            serializable_history = {
                "train_losses": [
                    float(loss) for loss in training_history["train_losses"]
                ],
                "final_metrics": (
                    training_history.get("val_metrics", [])[-1]
                    if training_history.get("val_metrics")
                    else {}
                ),
            }
            json.dump(serializable_history, f, indent=2)

        console.print(
            f"✨ Training completed! Model saved to {model_path}", style="bold green"
        )

        if training_history["train_losses"]:
            final_loss = training_history["train_losses"][-1]
            console.print(f"📊 Final training loss: {final_loss:.6f}")

    except Exception as e:
        console.print(f"❌ Training failed: {e}", style="bold red")
        raise typer.Exit(1)


@app.command()
def predict(
    model_path: Path = typer.Option(
        "outputs/model.pt", "--model", "-m", help="Path to trained model"
    ),
    data_path: Path = typer.Option(
        "data", "--data", "-d", help="Path to the trade network data directory"
    ),
    city: str = typer.Option(..., "--city", "-c", help="City name for prediction"),
    good: str = typer.Option(..., "--good", "-g", help="Good name for prediction"),
):
    """Make trade predictions for a city-good pair."""
    from .data import TradeDataset
    from .models import SimpleTradeGNN

    console.print(f"🔮 Predicting trade link: {city} → {good}", style="bold blue")

    try:
        # Load data to get proper dimensions and structure
        loader = TradeDataLoader(data_path)
        graph = loader.load_from_xml()
        dataset = TradeDataset(loader)

        # Validate city and good names
        if city not in loader.cities:
            console.print(
                f"❌ City '{city}' not found. Available cities: {', '.join(loader.cities)}",
                style="red",
            )
            raise typer.Exit(1)

        if good not in loader.goods:
            console.print(
                f"❌ Good '{good}' not found. Available goods: {', '.join(loader.goods)}",
                style="red",
            )
            raise typer.Exit(1)

        # Load model
        if not model_path.exists():
            console.print(f"❌ Model file not found: {model_path}", style="red")
            console.print(
                "Run 'patricians-gnn train' first to create a model.", style="yellow"
            )
            raise typer.Exit(1)

        # Create model with proper dimensions
        city_dim = dataset.hetero_data["city"].x.size(1)
        good_dim = dataset.hetero_data["good"].x.size(1)

        model = SimpleTradeGNN(
            city_input_dim=city_dim,
            good_input_dim=good_dim,
            hidden_dim=64,
        )

        # Load trained weights
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()

        # Make prediction using the evaluation function
        prediction = predict_trade_links(
            model=model, dataset=dataset, city=city, good=good
        )

        # Display results
        table = Table(title=f"Trade Prediction: {city} → {good}")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")

        table.add_row("Supply Probability", f"{prediction['supply_probability']:.3f}")
        table.add_row("Recommendation", prediction["recommendation"])

        console.print(table)
        console.print("✨ Prediction completed!", style="bold green")

    except Exception as e:
        console.print(f"❌ Prediction failed: {e}", style="bold red")
        raise typer.Exit(1)


@app.command()
def analyze(
    data_path: Path = typer.Option(
        "data", "--data", "-d", help="Path to the trade network data directory"
    ),
    output_dir: Path = typer.Option(
        "outputs", "--output", "-o", help="Directory to save analysis results"
    ),
):
    """Analyze the trade network structure."""
    console.print(f"📊 Analyzing trade network", style="bold blue")

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        loader = TradeDataLoader(data_path)
        graph = loader.load_from_xml()

        # Get comprehensive statistics
        stats = loader.get_statistics()

        # Create analysis table
        table = Table(title="Trade Network Analysis")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="magenta")

        table.add_row("Cities", str(stats["num_cities"]))
        table.add_row("Goods", str(stats["num_goods"]))
        table.add_row("Production Edges", str(stats["num_produces_edges"]))
        table.add_row("Requirement Edges", str(stats["num_requires_edges"]))
        table.add_row("Total Nodes", str(graph.number_of_nodes()))
        table.add_row("Total Edges", str(graph.number_of_edges()))

        # Network analysis
        import networkx as nx

        # Calculate network metrics (convert multigraph to simple graph for analysis)
        simple_graph = nx.Graph(graph)  # Convert MultiDiGraph to simple Graph

        if simple_graph.number_of_edges() > 0:
            # Get the largest connected component for analysis
            if nx.is_connected(simple_graph):
                avg_clustering = nx.average_clustering(simple_graph)
                table.add_row("Average Clustering", f"{avg_clustering:.3f}")

            # Degree statistics
            degrees = dict(simple_graph.degree())
            avg_degree = sum(degrees.values()) / len(degrees)
            max_degree = max(degrees.values())
            table.add_row("Average Degree", f"{avg_degree:.2f}")
            table.add_row("Maximum Degree", str(max_degree))

            # Find most connected nodes
            sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
            top_nodes = sorted_nodes[:3]
            table.add_row(
                "Top Connected Nodes",
                ", ".join([f"{node}({deg})" for node, deg in top_nodes]),
            )

        console.print(table)

        # Save analysis to file
        analysis_path = output_dir / "network_analysis.json"
        analysis_data = {
            "statistics": stats,
            "network_metrics": {
                "total_nodes": graph.number_of_nodes(),
                "total_edges": graph.number_of_edges(),
                "cities": loader.cities,
                "goods": loader.goods,
            },
        }

        with open(analysis_path, "w") as f:
            json.dump(analysis_data, f, indent=2)

        console.print(f"📁 Analysis saved to {analysis_path}")
        console.print("✨ Analysis completed!", style="bold green")

    except Exception as e:
        console.print(f"❌ Analysis failed: {e}", style="bold red")
        raise typer.Exit(1)


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
