#!/usr/bin/env python3
"""
Patricians IV GNN - Complete Example

This example demonstrates the complete workflow of the Patricians IV
Graph Neural Network for trade network analysis, from data loading
through training to prediction and analysis.
"""

from pathlib import Path

import torch

# Import all necessary components
from src.patricians_gnn.data import TradeDataLoader, TradeDataset
from src.patricians_gnn.evaluation import evaluate_model, predict_trade_links
from src.patricians_gnn.training import create_trainer


def main():
    """Run the complete Patricians IV GNN workflow."""

    print("🏛️  Patricians IV GNN - Complete Example")
    print("=" * 50)

    # Step 1: Load Data
    print("\n📁 Step 1: Loading Trade Network Data")
    print("-" * 40)

    # Load from DrawIO files (with fallback to hardcoded data)
    loader = TradeDataLoader("./data")
    graph = loader.load_from_xml()
    dataset = TradeDataset(loader)

    # Display data statistics
    stats = loader.get_statistics()
    print(f"✅ Data loaded successfully:")
    print(f"   Cities: {stats['num_cities']}")
    print(f"   Goods: {stats['num_goods']}")
    print(f"   Production edges: {stats['num_produces_edges']}")
    print(f"   Total nodes: {graph.number_of_nodes()}")
    print(f"   Total edges: {graph.number_of_edges()}")

    # Display some example cities and goods
    print(f"\n📍 Example cities: {', '.join(loader.cities[:5])}")
    print(f"📦 Example goods: {', '.join(loader.goods[:5])}")

    # Step 2: Model Training
    print("\n🎯 Step 2: Training GNN Model")
    print("-" * 40)

    # Create trainer with sensible defaults
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Training on device: {device}")

    trainer = create_trainer(
        dataset=dataset, hidden_dim=64, learning_rate=0.01, device=device
    )

    # Train the model (reduced epochs for quick demo)
    print("🔄 Training model (50 epochs for quick demo)...")
    training_history = trainer.train(num_epochs=50, verbose=True)

    print(f"✅ Training completed!")
    if training_history["train_losses"]:
        final_loss = training_history["train_losses"][-1]
        print(f"📊 Final training loss: {final_loss:.6f}")

    # Save the trained model
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / "example_model.pt"
    torch.save(trainer.model.state_dict(), model_path)
    print(f"💾 Model saved to: {model_path}")

    # Step 3: Make Predictions
    print("\n🔮 Step 3: Making Trade Predictions")
    print("-" * 40)

    # Example predictions for different city-good pairs
    test_cases = [
        ("Bergen", "Tools"),
        ("Hamburg", "Beer"),
        ("Stockholm", "Wine"),
        ("Bruges", "Textile"),
        ("London", "Wool"),
    ]

    print("🔍 Testing trade link predictions:")
    predictions = []

    for city, good in test_cases:
        try:
            prediction = predict_trade_links(
                model=trainer.model,
                dataset=dataset,
                city=city,
                good=good,
                device=device,
            )
            predictions.append(prediction)

            prob = prediction["supply_probability"]
            rec = prediction["recommendation"]
            print(f"   {city:12} → {good:8}: {prob:.3f} ({rec})")

        except Exception as e:
            print(f"   {city:12} → {good:8}: Error - {e}")

    # Step 4: Model Evaluation
    print("\n📊 Step 4: Model Evaluation")
    print("-" * 40)

    try:
        # Evaluate model performance
        evaluation_results = evaluate_model(trainer.model, dataset, device=device)

        print("📈 Model Performance Metrics:")
        for metric_name, value in evaluation_results.items():
            if isinstance(value, (int, float)):
                print(f"   {metric_name}: {value:.3f}")
            else:
                print(f"   {metric_name}: {value}")

    except Exception as e:
        print(f"⚠️  Evaluation skipped: {e}")

    # Step 5: Network Analysis
    print("\n🕸️  Step 5: Network Analysis")
    print("-" * 40)

    # Analyze network structure
    import networkx as nx

    # Convert to simple graph for analysis
    simple_graph = nx.Graph(graph)

    print("🔍 Network Structure Analysis:")
    print(f"   Graph density: {nx.density(simple_graph):.3f}")

    if simple_graph.number_of_edges() > 0:
        # Degree statistics
        degrees = dict(simple_graph.degree())
        avg_degree = sum(degrees.values()) / len(degrees)
        max_degree = max(degrees.values())

        print(f"   Average degree: {avg_degree:.2f}")
        print(f"   Maximum degree: {max_degree}")

        # Most connected nodes
        sorted_nodes = sorted(degrees.items(), key=lambda x: x[1], reverse=True)
        top_nodes = sorted_nodes[:3]
        print(
            f"   Top connected nodes: {', '.join([f'{node}({deg})' for node, deg in top_nodes])}"
        )

    # Step 6: Practical Applications
    print("\n💡 Step 6: Practical Applications")
    print("-" * 40)

    print("🎮 Game AI Applications:")
    print("   • Intelligent NPC traders making realistic decisions")
    print("   • Dynamic market simulation with network effects")
    print("   • Adaptive difficulty based on trade network impact")

    print("\n📈 Economic Analysis Applications:")
    print("   • Supply chain optimization and bottleneck identification")
    print("   • Investment strategy for production capabilities")
    print("   • Risk assessment for market disruptions")

    print("\n🏛️ Historical Research Applications:")
    print("   • Understanding medieval Hanseatic League trade patterns")
    print("   • Comparative analysis of historical vs. modern networks")
    print("   • Economic network evolution studies")

    # Summary
    print("\n🎉 Example Completed Successfully!")
    print("=" * 50)
    print(
        f"✅ Trained GNN model on {stats['num_cities']} cities and {stats['num_goods']} goods"
    )
    print(f"✅ Made predictions for {len(test_cases)} city-good pairs")
    print(f"✅ Analyzed network structure with {graph.number_of_nodes()} nodes")
    print(f"✅ Model saved to: {model_path}")

    print("\n📚 Next Steps:")
    print("   • Try different model architectures (TradeNetworkGNN, SimpleHeteroGNN)")
    print("   • Experiment with hyperparameters (hidden_dim, learning_rate)")
    print("   • Explore visualization with embeddings")
    print("   • Use CLI commands: 'python -m src.patricians_gnn.cli --help'")


if __name__ == "__main__":
    main()
