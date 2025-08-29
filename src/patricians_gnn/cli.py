"""
Command Line Interface for Patricians IV Supply Chain Optimization.

This module provides CLI commands for training, prediction, and visualization
of the GNN-based supply chain optimization system.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional

import torch
import typer
from rich import print as rprint
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from .data import TradeDataLoader
from .models import SimpleHeteroGNN, TradeNetworkGNN
from .optimization import SupplyChainOptimizer
from .training import StreamlinedTrainer
from .visualization import BasicVisualizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# CLI app
app = typer.Typer(
    name="patricians-gnn",
    help="Supply chain optimization for Patricians IV trade networks using Graph Neural Networks",
)
console = Console()


@app.command()
def train(
    data_path: Path = typer.Option(
        "data/", help="Path to directory containing DrawIO files"
    ),
    output_dir: Path = typer.Option(
        "outputs/", help="Directory to save trained models and results"
    ),
    epochs: int = typer.Option(100, help="Maximum number of training epochs"),
    learning_rate: float = typer.Option(0.01, help="Learning rate for optimization"),
    hidden_dim: int = typer.Option(64, help="Hidden dimension for embeddings"),
    model_type: str = typer.Option("trade", help="Model type: 'trade' or 'simple'"),
    target_accuracy: float = typer.Option(
        0.85, help="Target accuracy for early stopping"
    ),
    gpu: bool = typer.Option(False, help="Use GPU if available"),
    verbose: bool = typer.Option(True, help="Print training progress"),
):
    """
    Train GNN models on trade network data.

    Loads trade network data from DrawIO files and trains a heterogeneous
    Graph Neural Network for production capability prediction.
    """
    console.print("[bold blue]🏛️ Patricians IV Supply Chain Training[/bold blue]")
    console.print(f"Data path: {data_path}")
    console.print(f"Output directory: {output_dir}")
    console.print(f"Model type: {model_type}")

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task = progress.add_task("Loading trade network data...", total=None)

            loader = TradeDataLoader(str(data_path))
            dataset = loader.create_optimization_dataset()

            progress.update(task, description="✅ Data loaded successfully")

        # Display dataset summary
        summary = dataset.summary()
        table = Table(title="Dataset Summary")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        for key, value in summary.items():
            table.add_row(key.replace("_", " ").title(), str(value))

        console.print(table)

        # Initialize model
        device = "cuda" if gpu and torch.cuda.is_available() else "cpu"
        console.print(f"Using device: {device}")

        if model_type == "trade":
            model = TradeNetworkGNN(hidden_dim=hidden_dim, num_layers=3, dropout=0.1)
        elif model_type == "simple":
            model = SimpleHeteroGNN(hidden_dim=hidden_dim, num_layers=2)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

        console.print(
            f"Initialized {type(model).__name__} with {hidden_dim}D embeddings"
        )

        # Initialize trainer
        trainer = StreamlinedTrainer(model, dataset, device=device)

        # Train model
        console.print("[bold yellow]🚀 Starting training...[/bold yellow]")

        results = trainer.train_multi_task(
            epochs=epochs,
            learning_rate=learning_rate,
            target_accuracy=target_accuracy,
            verbose=verbose,
        )

        # Display results
        console.print("[bold green]✅ Training completed![/bold green]")
        console.print(results.summary())

        # Evaluate final performance
        final_metrics = trainer.evaluate_final_performance()

        metrics_table = Table(title="Final Performance Metrics")
        metrics_table.add_column("Metric", style="cyan")
        metrics_table.add_column("Value", style="green")

        for key, value in final_metrics.items():
            if isinstance(value, float):
                metrics_table.add_row(key.replace("_", " ").title(), f"{value:.4f}")
            else:
                metrics_table.add_row(key.replace("_", " ").title(), str(value))

        console.print(metrics_table)

        # Save model and results
        trainer.save_model(str(output_dir))

        # Save results summary
        results_file = output_dir / "training_results.json"
        with open(results_file, "w") as f:
            json.dump(
                {
                    "training_summary": {
                        "best_accuracy": results.best_accuracy,
                        "total_time": results.total_time,
                        "epochs_completed": results.epochs_completed,
                        "target_reached": results.target_reached,
                    },
                    "final_metrics": final_metrics,
                    "dataset_summary": summary,
                },
                f,
                indent=2,
            )

        console.print(f"[bold green]💾 Results saved to {output_dir}[/bold green]")

        # Check success criteria
        if results.is_successful():
            console.print("[bold green]🎉 Training successful![/bold green]")
        else:
            console.print(
                "[bold yellow]⚠️ Training completed but may not meet performance criteria[/bold yellow]"
            )

    except Exception as e:
        console.print(f"[bold red]❌ Training failed: {e}[/bold red]")
        logger.error(f"Training error: {e}", exc_info=True)
        raise typer.Exit(1)


@app.command()
def predict(
    targets_file: Path = typer.Argument(..., help="JSON file with production targets"),
    model_path: Path = typer.Option("outputs/model.pt", help="Path to trained model"),
    data_path: Path = typer.Option(
        "data/", help="Path to directory containing DrawIO files"
    ),
    output_file: Optional[Path] = typer.Option(
        None, help="File to save allocation results"
    ),
    equal_distribution: bool = typer.Option(
        True, help="Enforce equal distribution constraint"
    ),
    redundancy: float = typer.Option(1.1, help="Production redundancy factor"),
    verbose: bool = typer.Option(True, help="Print detailed results"),
):
    """
    Predict optimal allocation for production targets.

    Takes a JSON file with production targets and returns an optimal
    allocation plan that minimizes transportation costs while ensuring
    equal distribution of resources across cities.
    """
    console.print("[bold blue]🎯 Supply Chain Optimization[/bold blue]")

    try:
        # Load production targets
        if not targets_file.exists():
            console.print(
                f"[bold red]❌ Targets file not found: {targets_file}[/bold red]"
            )
            raise typer.Exit(1)

        with open(targets_file, "r") as f:
            production_targets = json.load(f)

        console.print(f"Production targets: {production_targets}")

        # Load data and model
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            task1 = progress.add_task("Loading trade network data...", total=None)

            loader = TradeDataLoader(str(data_path))
            dataset = loader.create_optimization_dataset()

            progress.update(task1, description="✅ Data loaded")

            task2 = progress.add_task("Loading trained model...", total=None)

            # Load model
            if not model_path.exists():
                console.print(
                    f"[bold red]❌ Model file not found: {model_path}[/bold red]"
                )
                raise typer.Exit(1)

            checkpoint = torch.load(model_path, map_location="cpu")
            model_class = checkpoint.get("model_class", "TradeNetworkGNN")
            model_config = checkpoint.get("model_config", {})

            if model_class == "TradeNetworkGNN":
                model = TradeNetworkGNN(
                    **{k: v for k, v in model_config.items() if v is not None}
                )
            else:
                model = SimpleHeteroGNN(
                    **{k: v for k, v in model_config.items() if v is not None}
                )

            model.load_state_dict(checkpoint["model_state_dict"])

            progress.update(task2, description="✅ Model loaded")

        # Initialize optimizer
        optimizer = SupplyChainOptimizer(model, dataset)

        # Optimize allocation
        console.print("[bold yellow]⚡ Optimizing allocation...[/bold yellow]")

        allocation_plan = optimizer.optimize_allocation(
            production_targets=production_targets,
            equal_distribution=equal_distribution,
            redundancy_level=redundancy,
        )

        # Display results
        console.print("[bold green]✅ Optimization completed![/bold green]")

        if verbose:
            _display_allocation_results(allocation_plan, production_targets)

        # Save results if requested
        if output_file:
            _save_allocation_results(allocation_plan, production_targets, output_file)
            console.print(f"[bold green]💾 Results saved to {output_file}[/bold green]")

        # Return success code
        if allocation_plan.feasible:
            console.print("[bold green]🎉 Optimization successful![/bold green]")
        else:
            console.print(
                "[bold yellow]⚠️ Optimization completed with fallback solution[/bold yellow]"
            )

    except Exception as e:
        console.print(f"[bold red]❌ Prediction failed: {e}[/bold red]")
        logger.error(f"Prediction error: {e}", exc_info=True)
        raise typer.Exit(1)


@app.command()
def visualize(
    model_path: Path = typer.Option("outputs/model.pt", help="Path to trained model"),
    data_path: Path = typer.Option(
        "data/", help="Path to directory containing DrawIO files"
    ),
    output_dir: Path = typer.Option(
        "outputs/", help="Directory to save visualizations"
    ),
    plot_embeddings: bool = typer.Option(True, help="Generate embedding plots"),
    plot_network: bool = typer.Option(True, help="Generate network diagrams"),
    plot_allocation: Optional[Path] = typer.Option(
        None, help="JSON file with allocation to visualize"
    ),
):
    """
    Generate visualizations for embeddings and network structure.

    Creates plots showing learned city and resource embeddings,
    network structure, and allocation results if provided.
    """
    console.print("[bold blue]📊 Generating Visualizations[/bold blue]")

    try:
        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load data and model
        loader = TradeDataLoader(str(data_path))
        dataset = loader.create_optimization_dataset()

        if model_path.exists():
            checkpoint = torch.load(model_path, map_location="cpu")
            model_class = checkpoint.get("model_class", "TradeNetworkGNN")
            model_config = checkpoint.get("model_config", {})

            if model_class == "TradeNetworkGNN":
                model = TradeNetworkGNN(
                    **{k: v for k, v in model_config.items() if v is not None}
                )
            else:
                model = SimpleHeteroGNN(
                    **{k: v for k, v in model_config.items() if v is not None}
                )

            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            console.print(
                "[bold yellow]⚠️ No model found, using random embeddings[/bold yellow]"
            )
            model = TradeNetworkGNN()

        # Initialize visualizer
        visualizer = BasicVisualizer(output_dir)

        generated_plots = []

        # Generate embedding plots
        if plot_embeddings:
            console.print("📈 Generating embedding plots...")

            # Get embeddings
            data = dataset.hetero_data
            model.eval()
            with torch.no_grad():
                embeddings = model(data)

            # Plot city embeddings
            city_plot = visualizer.plot_embeddings(
                (
                    embeddings["city"].numpy()
                    if "city" in embeddings
                    else embeddings["cities"].numpy()
                ),
                dataset.city_names,
                title="City Embeddings",
                filename="city_embeddings.png",
            )
            generated_plots.append(city_plot)

            # Plot resource embeddings
            resource_plot = visualizer.plot_embeddings(
                (
                    embeddings["resource"].numpy()
                    if "resource" in embeddings
                    else embeddings["resources"].numpy()
                ),
                dataset.resource_names,
                title="Resource Embeddings",
                filename="resource_embeddings.png",
            )
            generated_plots.append(resource_plot)

        # Generate network diagram
        if plot_network:
            console.print("🕸️ Generating network diagram...")
            network_plot = visualizer.plot_network_structure(
                dataset.graph, filename="trade_network.png"
            )
            generated_plots.append(network_plot)

        # Generate allocation visualization
        if plot_allocation and plot_allocation.exists():
            console.print("🎯 Generating allocation visualization...")

            with open(plot_allocation, "r") as f:
                allocation_data = json.load(f)

            # Convert to AllocationPlan format (simplified)
            from .optimization import AllocationPlan

            allocation_plan = AllocationPlan(
                allocations=allocation_data.get("allocations", {}),
                total_cost=allocation_data.get("total_cost", 0.0),
                distribution_equity=allocation_data.get("distribution_equity", 0.0),
                transport_costs=allocation_data.get("transport_costs", {}),
                production_costs=allocation_data.get("production_costs", {}),
                feasible=allocation_data.get("feasible", True),
                optimization_time=allocation_data.get("optimization_time", 0.0),
            )

            allocation_plot = visualizer.plot_allocation_results(
                allocation_plan, filename="allocation_results.png"
            )
            generated_plots.append(allocation_plot)

        # Report generated plots
        console.print("[bold green]✅ Visualizations generated![/bold green]")

        plots_table = Table(title="Generated Plots")
        plots_table.add_column("Plot Type", style="cyan")
        plots_table.add_column("File", style="green")

        for plot_path in generated_plots:
            if plot_path:
                plot_type = plot_path.stem.replace("_", " ").title()
                plots_table.add_row(plot_type, str(plot_path))

        console.print(plots_table)

    except Exception as e:
        console.print(f"[bold red]❌ Visualization failed: {e}[/bold red]")
        logger.error(f"Visualization error: {e}", exc_info=True)
        raise typer.Exit(1)


def _display_allocation_results(allocation_plan, production_targets):
    """Display allocation results in a formatted table."""

    # Summary table
    summary_table = Table(title="Optimization Summary")
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="green")

    summary_table.add_row("Total Cost", f"{allocation_plan.total_cost:.2f}")
    summary_table.add_row(
        "Distribution Equity", f"{allocation_plan.distribution_equity:.3f}"
    )
    summary_table.add_row("Feasible", "✅" if allocation_plan.feasible else "❌")
    summary_table.add_row(
        "Optimization Time", f"{allocation_plan.optimization_time:.3f}s"
    )

    console.print(summary_table)

    # Allocation details
    if allocation_plan.allocations:
        allocation_table = Table(title="City Allocations")
        allocation_table.add_column("City", style="cyan")

        # Add columns for each resource
        for resource in production_targets.keys():
            allocation_table.add_column(resource, style="green")

        for city, city_allocation in allocation_plan.allocations.items():
            row = [city]
            for resource in production_targets.keys():
                quantity = city_allocation.get(resource, 0.0)
                row.append(f"{quantity:.1f}" if quantity > 0 else "-")
            allocation_table.add_row(*row)

        console.print(allocation_table)


def _save_allocation_results(allocation_plan, production_targets, output_file):
    """Save allocation results to JSON file."""

    results = {
        "production_targets": production_targets,
        "optimization_summary": {
            "total_cost": allocation_plan.total_cost,
            "distribution_equity": allocation_plan.distribution_equity,
            "feasible": allocation_plan.feasible,
            "optimization_time": allocation_plan.optimization_time,
        },
        "allocations": allocation_plan.allocations,
        "transport_costs": allocation_plan.transport_costs,
        "production_costs": allocation_plan.production_costs,
    }

    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    app()
