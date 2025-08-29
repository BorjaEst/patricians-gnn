# Technical Design - Patricians IV Supply Chain Optimization

## System Architecture Overview

### High-Level Architecture

```mermaid
graph TB
    subgraph "Data Source Layer"
        DRAWIO[DrawIO Files]
        CITIES[cities.drawio]
        PROD[production.drawio] 
        RES[resources.drawio]
    end
    
    subgraph "Data Processing Layer"
        PARSER[DrawIOParser]
        LOADER[TradeDataLoader]
        DATASET[TradeDataset]
    end
    
    subgraph "Model Layer"
        GNN1[TradeNetworkGNN]
        GNN2[SimpleHeteroGNN]
        OPTIMIZER[SupplyChainOptimizer]
    end
    
    subgraph "Interface Layer" 
        CLI[CLI Interface]
        VIZ[Visualizations]
    end
    
    DRAWIO --> PARSER
    PARSER --> LOADER
    LOADER --> DATASET
    DATASET --> GNN1
    DATASET --> GNN2
    GNN1 --> OPTIMIZER
    GNN2 --> OPTIMIZER
    OPTIMIZER --> CLI
    CLI --> VIZ
```

## Component Design

### 1. Simplified Data Architecture

#### DrawIOParser (`src/patricians_gnn/drawio_parser.py`)

```python
class DrawIOParser:
    """Parse DrawIO XML files to extract trade network data."""
    
    def parse_cities(self, file_path: str) -> Dict[str, CityData]:
        """Extract city data with name, produces, population."""
        
    def parse_production(self, file_path: str) -> List[ProductionEdge]:
        """Extract city-resource production relationships."""
        
    def parse_resources(self, file_path: str) -> Dict[str, ResourceData]:
        """Extract resource transformation dependencies."""
```

**Design Decisions:**
- **Simplified Parsing**: Focus only on essential data extraction
- **Robust Error Handling**: Graceful degradation with detailed logging
- **Validation**: Basic consistency checks for production chains

#### TradeDataLoader (`src/patricians_gnn/data.py`)

```python
class TradeDataLoader:
    """Load and preprocess trade network data for optimization."""
    
    def load_from_drawio(self) -> nx.Graph:
        """Primary data loading from DrawIO files."""
        
    def create_optimization_dataset(self) -> TradeDataset:
        """Create dataset optimized for supply chain tasks."""
```

**Simplified Data Flow:**
1. **DrawIO Parsing** → Structured Data → NetworkX Graph
2. **Graph Conversion** → PyTorch Geometric HeteroData format
3. **Feature Engineering** → Node embeddings for optimization

### 2. Streamlined Model Architecture

#### Core GNN Models (Maximum 2)

```python
class TradeNetworkGNN(nn.Module):
    """Primary heterogeneous GNN for supply chain optimization."""
    
    def __init__(self, hidden_dim=64, num_layers=3, dropout=0.1):
        """Configurable architecture with reasonable defaults."""
        
class SimpleHeteroGNN(nn.Module):
    """Simplified baseline model for comparison."""
    
    def __init__(self, hidden_dim=32, num_layers=2):
        """Lightweight alternative architecture."""
```

**Architectural Focus:**
- **Production Prediction**: City → Good capabilities
- **Supply Prediction**: Multi-hop availability modeling
- **Shared Embeddings**: Efficient representation learning

### 3. Supply Chain Optimization Engine

#### SupplyChainOptimizer (`src/patricians_gnn/optimization.py`)

```python
class SupplyChainOptimizer:
    """Multi-commodity facility location optimization."""
    
    def optimize_allocation(self, 
                          production_targets: Dict[str, int],
                          model_predictions: torch.Tensor) -> AllocationPlan:
        """Minimize transport costs with equal distribution."""
        
    def calculate_transportation_costs(self, 
                                     allocation: Dict,
                                     distances: torch.Tensor) -> float:
        """Cost calculation based on distance metrics."""
```

**Optimization Strategy:**
- **Objective**: Minimize total transportation costs
- **Constraint**: Equal distribution to all cities
- **Input**: Production targets per resource
- **Output**: Optimal allocation per city

### 4. Simplified Training Architecture

#### StreamlinedTrainer (`src/patricians_gnn/training.py`)

```python
class StreamlinedTrainer:
    """Focused trainer for supply chain optimization tasks."""
    
    def train_multi_task(self, 
                        dataset: TradeDataset,
                        epochs: int = 100) -> TrainingResults:
        """Train both production and supply prediction simultaneously."""
```

**Training Focus:**
- **Multi-task Learning**: Production + Supply prediction
- **Fast Training**: Under 3 minutes target
- **Simple Metrics**: Accuracy and loss tracking

### 5. Minimal CLI Interface

#### CLI Design (`src/patricians_gnn/cli.py`)

```python
@app.command()
def train(data_path: Path = "data/", epochs: int = 100, gpu: bool = False):
    """Train GNN models on trade network data."""

@app.command() 
def predict(targets_file: Path, model_path: Path = "outputs/model.pt"):
    """Predict optimal allocation for production targets."""

@app.command()
def visualize(model_path: Path = "outputs/model.pt", output_dir: Path = "outputs/"):
    """Generate embedding visualizations and network diagrams."""
```

**Simplified Commands:**
- **train**: Basic model training with essential parameters
- **predict**: Supply chain optimization from production targets
- **visualize**: Essential visualizations only

### 6. Essential Visualization Suite

#### BasicVisualizer (`src/patricians_gnn/visualization.py`)

```python
class BasicVisualizer:
    """Essential visualizations for supply chain analysis."""
    
    def plot_embeddings(self, embeddings: torch.Tensor, labels: List[str]):
        """2D embedding visualization with city/good separation."""
        
    def plot_network_structure(self, graph: nx.Graph):
        """Basic network diagram showing connections."""
        
    def plot_allocation_results(self, allocation: AllocationPlan):
        """Visualization of optimal production allocation."""
```

## Removed Components

### Components Eliminated for Simplification:

1. **Complex CLI**: Advanced subcommands, extensive parameter validation
2. **Multi-Model Comparison**: Reduced from 3+ models to 2 maximum  
3. **Advanced Evaluation**: Complex metrics framework, statistical analysis
4. **Comprehensive Visualizations**: Interactive plots, detailed analysis dashboards
5. **Advanced Optimization**: Complex constraint handling, multi-objective optimization

## Data Flow Architecture

### Simplified Pipeline

```mermaid
flowchart LR
    subgraph "Input"
        TARGETS[Production Targets]
        DRAWIO[DrawIO Files]
    end
    
    subgraph "Processing"
        PARSE[Parse & Load]
        TRAIN[Train GNN]
        PREDICT[Generate Predictions]
        OPTIMIZE[Optimize Allocation]
    end
    
    subgraph "Output"
        ALLOCATION[Allocation Plan]
        VIZ[Visualizations]
    end
    
    TARGETS --> OPTIMIZE
    DRAWIO --> PARSE
    PARSE --> TRAIN
    TRAIN --> PREDICT
    PREDICT --> OPTIMIZE
    OPTIMIZE --> ALLOCATION
    OPTIMIZE --> VIZ
```

## Performance Design

### Computational Targets

**Training Performance:**
- **Time**: Under 3 minutes on modern CPU
- **Memory**: Efficient for 17 cities, 19 goods
- **GPU Support**: Optional acceleration

**Optimization Performance:**
- **Solver**: Fast heuristic algorithms
- **Scalability**: Linear with network size
- **Response Time**: Under 1 second for allocation

## Configuration Management

### Simplified Configuration

```python
@dataclass
class OptimizationConfig:
    """Core configuration for supply chain optimization."""
    hidden_dim: int = 64
    num_layers: int = 3
    learning_rate: float = 0.01
    epochs: int = 100
    equal_distribution: bool = True
    transport_cost_weight: float = 1.0
```

## Integration Design

### Core API

```python
class SupplyChainSystem:
    """Main system interface for supply chain optimization."""
    
    def __init__(self, data_path: str = "data/"):
        """Initialize with DrawIO data source."""
        
    def train_models(self) -> TrainingResults:
        """Train both GNN models."""
        
    def optimize_production(self, 
                          targets: Dict[str, int]) -> AllocationPlan:
        """Generate optimal allocation plan."""
        
    def visualize_results(self, allocation: AllocationPlan):
        """Create essential visualizations."""
```

This simplified design focuses on the core objective of supply chain optimization while maintaining the essential GNN capabilities for learning trade network patterns. The architecture removes complexity while preserving the functionality needed for your learning project.
