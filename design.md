# Technical Design - Patricians IV GNN Trade Network Analysis

## System Architecture Overview

### High-Level Architecture

```mermaid
graph TB
    subgraph "Data Source Layer"
        DRAWIO[DrawIO XML Files]
        CITIES[cities.drawio]
        PROD[production.drawio]
        RES[resources.drawio]
        HC[Hardcoded Fallback]
    end

    subgraph "Data Pipeline Layer"
        DIP[DrawIOParser]
        VAL[Data Validation]
        TDL[TradeDataLoader]
        TDS[TradeDataset]
    end

    subgraph "Model Layer"
        TGNN[TradeNetworkGNN]
        SGNN[SimpleTradeGNN]
        SHGNN[SimpleHeteroGNN]
        LP[LinkPredictor]
    end

    subgraph "Training Layer"
        LPT[LinkPredictionTrainer]
        CT[create_trainer]
        TO[Training Optimizer]
        EV[Evaluation]
    end

    subgraph "Interface Layer"
        CLI[Command Line Interface]
        NB[Jupyter Notebooks]
        API[Python API]
    end

    subgraph "Output Layer"
        VIZ[Visualizations]
        PRED[Predictions]
        ANAL[Analysis Results]
        MODELS[Saved Models]
        EXPORT[Data Exports]
    end

    CITIES --> DIP
    PROD --> DIP
    RES --> DIP
    HC --> TDL
    DIP --> VAL
    VAL --> TDL
    TDL --> TDS
    TDS --> TGNN
    TDS --> SGNN
    TDS --> SHGNN
    TGNN --> LP
    SGNN --> LP
    SHGNN --> LP

    TDS --> LPT
    TGNN --> LPT
    LPT --> CT
    CT --> TO
    LPT --> EV

    CLI --> DIP
    CLI --> CT
    NB --> CT
    API --> CT

    EV --> VIZ
    LPT --> PRED
    EV --> ANAL
    LPT --> MODELS
    DIP --> EXPORT
```

## Component Design

### 1. Data Architecture

#### DrawIOParser (`src/patricians_gnn/drawio_parser.py`)

```python
class DrawIOParser:
    """Parse DrawIO XML files to extract trade network data."""

    def __init__(self, data_dir: Union[str, Path]):
        self.data_dir = Path(data_dir)
        self.cities_file = self.data_dir / "cities.drawio"
        self.production_file = self.data_dir / "production.drawio"
        self.resources_file = self.data_dir / "resources.drawio"

    def parse_all(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Parse all drawio files and return cities, resources, and relationships."""
```

**Design Decisions:**

- **Modular Parsing**: Separate methods for each DrawIO file type (cities, production, resources)
- **XML Validation**: Comprehensive validation with detailed error messages and consistency checks
- **Flexible Structure**: Handles DrawIO's mxGraphModel format with object elements and edge connections
- **Robust Error Handling**: Graceful degradation with detailed logging for parsing failures

**Data Extraction Pipeline:**

1. **cities.drawio** → Extract city objects with name, produces list, population data
2. **production.drawio** → Parse city-resource edge connections with weights
3. **resources.drawio** → Extract resource requirements and production chains
4. **Validation** → Cross-reference consistency and relationship integrity

#### TradeDataLoader (`src/patricians_gnn/data.py`)

```python
class TradeDataLoader:
    """Load and preprocess Patricians IV trade network data."""

    def __init__(self, data_path: Union[str, Path]):
        self.data_path = Path(data_path)
        self.cities: List[str] = []
        self.goods: List[str] = []
        self.graph: Optional[nx.Graph] = None

    def load_from_xml(self) -> nx.Graph:
        """Load from DrawIO files or fall back to hardcoded data."""
```

**Design Decisions:**

- **Primary Source Strategy**: DrawIO files as primary data source with hardcoded fallback
- **NetworkX Foundation**: Maintains existing graph manipulation capabilities
- **Backward Compatibility**: Preserves existing API while adding DrawIO support
- **Error Resilience**: Automatic fallback ensures system availability even with corrupted data files

**Data Flow:**

1. **DrawIO Parsing** → Structured Data → NetworkX Graph → Validation
2. **Hardcoded Fallback** → Direct NetworkX Graph creation
3. **Graph Conversion** → PyTorch Geometric HeteroData format

#### Data Pipeline Workflow

```mermaid
flowchart TD
    A[DrawIO Files] --> B{Parser}
    B -->|cities.drawio| C[Extract Cities]
    B -->|production.drawio| D[Extract Production Links]
    B -->|resources.drawio| E[Extract Resource Requirements]

    C --> F[Data Validation]
    D --> F
    E --> F

    F -->|Pass| G[Build NetworkX Graph]
    F -->|Fail| H[Error Logging + Fallback]
    H --> I[Hardcoded Network]

    G --> J[Convert to HeteroData]
    I --> J

    J --> K[GNN Training]

    G --> L[Export Options]
    L --> M[JSON Export]
    L --> N[CSV Export]
    L --> O[NetworkX Pickle]
```

**Data Processing Steps:**

1. **File Discovery**: Locate cities.drawio, production.drawio, resources.drawio in data directory
2. **XML Parsing**: Parse mxGraphModel structure to extract objects and edges
3. **Entity Extraction**: Extract cities with attributes (name, produces, population)
4. **Relationship Mapping**: Build city-resource and resource-resource relationships
5. **Validation**: Cross-reference consistency, check for missing entities
6. **Network Construction**: Build NetworkX MultiDiGraph with typed nodes and edges
7. **Format Conversion**: Transform to PyTorch Geometric HeteroData for GNN compatibility

#### TradeDataset (`src/patricians_gnn/data.py`)

```python
class TradeDataset:
    """PyTorch Geometric dataset for trade network."""

    def __init__(self, data_loader: TradeDataLoader):
        self.data_loader = data_loader
        self.hetero_data: Optional[HeteroData] = None
        self._create_hetero_data()
```

**Design Principles:**

- **Heterogeneous Structure**: Separate node types for cities and goods
- **Edge Type Mapping**: Multiple relationship types (produces, requires)
- **Feature Engineering**: One-hot encoding for node identification

### 2. Model Architecture

#### Core GNN Design

```python
class TradeNetworkGNN(nn.Module):
    """Heterogeneous GNN for trade network analysis."""

    def __init__(self, city_input_dim=17, good_input_dim=19,
                 hidden_dim=64, num_layers=3, dropout=0.1):
        # Input projections
        self.city_input_proj = Linear(city_input_dim, hidden_dim)
        self.good_input_proj = Linear(good_input_dim, hidden_dim)

        # Heterogeneous convolution layers
        self.convs = nn.ModuleList([
            HeteroConv({
                ("city", "produces", "good"): SAGEConv(hidden_dim, hidden_dim),
                ("good", "requires", "good"): SAGEConv(hidden_dim, hidden_dim),
            }, aggr="sum")
            for _ in range(num_layers)
        ])

        # Task-specific output heads
        self.link_predictor_produces = LinkPredictor(hidden_dim)
        self.link_predictor_requires = LinkPredictor(hidden_dim)
```

**Architectural Choices:**

1. **Heterogeneous Design**

   - **Rationale**: Cities and goods have fundamentally different characteristics
   - **Implementation**: Separate input projections and message passing
   - **Benefits**: Captures asymmetric relationships and domain knowledge

2. **Multi-Layer Message Passing**

   - **Layer Count**: 3 layers for optimal performance/complexity trade-off
   - **Convolution Type**: SAGEConv for inductive learning capabilities
   - **Aggregation**: Sum aggregation for additive effect modeling

3. **Multi-Task Architecture**
   - **Production Prediction**: City → Good relationships
   - **Requirement Prediction**: Good → Good dependencies
   - **Shared Embeddings**: Common representations for efficiency

#### Link Predictor Design

```python
class LinkPredictor(nn.Module):
    """Predicts links between node embeddings."""

    def __init__(self, hidden_dim: int):
        self.lin1 = Linear(2 * hidden_dim, hidden_dim)
        self.lin2 = Linear(hidden_dim, hidden_dim // 2)
        self.lin3 = Linear(hidden_dim // 2, 1)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        # Concatenate embeddings
        x = torch.cat([x1, x2], dim=-1)

        # Multi-layer prediction
        x = F.relu(self.lin1(x))
        x = F.dropout(x, p=0.1, training=self.training)
        x = F.relu(self.lin2(x))
        x = self.lin3(x)

        return torch.sigmoid(x)
```

**Design Rationale:**

- **Concatenation Strategy**: Simple and effective for pairwise prediction
- **Multi-layer Depth**: Three layers for non-linear relationship modeling
- **Sigmoid Activation**: Outputs interpretable probabilities

### 3. Training Architecture

#### LinkPredictionTrainer (`src/patricians_gnn/training.py`)

```python
class LinkPredictionTrainer:
    """Trainer for link prediction tasks."""

    def __init__(self, model, dataset, learning_rate=0.01, device="cpu"):
        self.model = model.to(device)
        self.dataset = dataset
        self.optimizer = optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()
        self.device = device
```

**Training Strategy:**

- **Optimizer**: Adam for adaptive learning rates
- **Loss Function**: Binary cross-entropy for link prediction
- **Batch Processing**: Full-batch training for small network size
- **Evaluation**: AUC and Average Precision metrics

#### Training Pipeline

```mermaid
sequenceDiagram
    participant Trainer
    participant Model
    participant Dataset
    participant Evaluator

    Trainer->>Dataset: Get training data
    Dataset-->>Trainer: HeteroData + labels

    loop Training Epochs
        Trainer->>Model: Forward pass
        Model-->>Trainer: Node embeddings
        Trainer->>Model: Link prediction
        Model-->>Trainer: Predictions
        Trainer->>Trainer: Compute loss
        Trainer->>Model: Backpropagation

        alt Evaluation epoch
            Trainer->>Evaluator: Evaluate model
            Evaluator-->>Trainer: Metrics
        end
    end

    Trainer->>Trainer: Save best model
```

### 4. Interface Design

#### Command Line Interface (`src/patricians_gnn/cli.py`)

```python
@app.command()
def train(
    data_path: Path = "data/goods.xml",
    output_dir: Path = "outputs",
    epochs: int = 100,
    learning_rate: float = 0.01,
    hidden_dim: int = 64,
    gpu: bool = False
):
    """Train a GNN model on the trade network data."""
```

**CLI Design Principles:**

- **Sensible Defaults**: Common configurations work out-of-the-box
- **Flexibility**: All major parameters configurable
- **Clear Output**: Progress bars and structured results
- **Error Handling**: Meaningful error messages and validation

#### API Design

```python
# High-level API for common tasks
from patricians_gnn import create_trainer, TradeDataLoader

# Simple training workflow
loader = TradeDataLoader("data/goods.xml")
trainer = create_trainer(dataset=loader.create_dataset())
results = trainer.train(epochs=100)

# Prediction workflow
predictions = predict_trade_links(trainer.model, dataset, [('Bergen', 'Tools')])
```

### 5. Data Flow Architecture

#### Graph Construction Pipeline

```mermaid
flowchart LR
    subgraph "Input Sources"
        XML[XML File]
        HC[Hardcoded Data]
    end

    subgraph "Processing"
        Parse[XML Parser]
        Valid[Validation]
        Convert[NetworkX Graph]
        Transform[PyG Transform]
    end

    subgraph "Output"
        HData[HeteroData]
        Features[Node Features]
        Edges[Edge Indices]
        Labels[Training Labels]
    end

    XML --> Parse
    HC --> Convert
    Parse --> Valid
    Valid --> Convert
    Convert --> Transform
    Transform --> HData
    Transform --> Features
    Transform --> Edges
    Transform --> Labels
```

#### Feature Engineering

**City Features (17-dimensional one-hot):**

```python
city_features = torch.eye(len(cities))  # [17, 17]
# Each city gets unique one-hot encoding
```

**Good Features (19-dimensional one-hot):**

```python
good_features = torch.eye(len(goods))   # [19, 19]
# Each good gets unique one-hot encoding
```

**Edge Types:**

- `("city", "produces", "good")`: Direct production relationships
- `("good", "requires", "good")`: Resource transformation dependencies

### 6. Evaluation Architecture

#### Metrics Framework

```python
class EvaluationMetrics:
    """Comprehensive evaluation metrics for link prediction."""

    def compute_metrics(self, y_true, y_pred, y_scores):
        return {
            'auc': roc_auc_score(y_true, y_scores),
            'average_precision': average_precision_score(y_true, y_scores),
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred)
        }
```

#### Visualization Pipeline

```python
def visualize_embeddings(model, dataset, output_dir="outputs/"):
    """Create comprehensive embedding visualizations."""

    # Extract embeddings
    embeddings = model(dataset.hetero_data)

    # Dimensionality reduction
    city_2d = TSNE(n_components=2).fit_transform(embeddings['city'])
    good_2d = TSNE(n_components=2).fit_transform(embeddings['good'])

    # Create visualizations
    plot_embeddings(city_2d, good_2d, output_dir)
    create_similarity_heatmap(embeddings, output_dir)
    generate_network_diagram(dataset.data_loader.graph, output_dir)
```

## Performance Design

### Computational Complexity

**Training Complexity:**

- **Time**: O(E _ H _ L) where E = edges, H = hidden dim, L = layers
- **Space**: O(N \* H + E) where N = nodes
- **Expected**: ~2-3 minutes for 36 nodes, 94 edges on CPU

**Inference Complexity:**

- **Time**: O(1) for single prediction after embedding computation
- **Space**: O(H) for embedding storage
- **Expected**: <1ms per query

### Memory Optimization

```python
# Gradient checkpointing for large models
def forward_with_checkpointing(self, x_dict, edge_index_dict):
    for i, conv in enumerate(self.convs):
        if i > 0:  # Checkpoint intermediate layers
            x_dict = checkpoint(conv, x_dict, edge_index_dict)
        else:
            x_dict = conv(x_dict, edge_index_dict)
    return x_dict
```

### Scalability Considerations

**Current Scale:**

- 17 cities, 19 goods (36 nodes total)
- ~94 edges
- 64-dimensional embeddings
- 3-layer GNN architecture

**Scaling Strategy:**

- **Horizontal**: Batch processing for multiple predictions
- **Vertical**: Larger hidden dimensions for complex relationships
- **Temporal**: Model versioning for evolving trade networks

## Security and Error Handling

### Input Validation

```python
def validate_trade_network(graph: nx.Graph) -> None:
    """Validate trade network structure and data."""

    # Check bipartite structure
    city_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'city']
    good_nodes = [n for n, d in graph.nodes(data=True) if d.get('node_type') == 'good']

    if not city_nodes or not good_nodes:
        raise ValueError("Network must contain both cities and goods")

    # Validate edge types
    valid_edge_types = {'produces', 'requires'}
    for _, _, data in graph.edges(data=True):
        if data.get('edge_type') not in valid_edge_types:
            raise ValueError(f"Invalid edge type: {data.get('edge_type')}")
```

### Error Recovery

```python
class TradeNetworkError(Exception):
    """Base exception for trade network operations."""
    pass

class DataLoadingError(TradeNetworkError):
    """Raised when data loading fails."""
    pass

class ModelTrainingError(TradeNetworkError):
    """Raised when model training fails."""
    pass

# Graceful fallback for data loading
def load_with_fallback(xml_path: str) -> nx.Graph:
    try:
        return load_from_xml(xml_path)
    except DataLoadingError:
        logger.warning("XML loading failed, using hardcoded network")
        return create_hardcoded_network()
```

## Configuration Management

### Model Configuration

```python
@dataclass
class ModelConfig:
    """Configuration for GNN models."""

    city_input_dim: int = 17
    good_input_dim: int = 19
    hidden_dim: int = 64
    num_layers: int = 3
    dropout: float = 0.1
    learning_rate: float = 0.01
    batch_size: int = 1  # Full batch for small network

    def validate(self) -> None:
        """Validate configuration parameters."""
        if self.hidden_dim <= 0:
            raise ValueError("Hidden dimension must be positive")
        if not 0 <= self.dropout <= 1:
            raise ValueError("Dropout must be between 0 and 1")
```

### Training Configuration

```python
@dataclass
class TrainingConfig:
    """Configuration for training process."""

    epochs: int = 100
    eval_every: int = 10
    early_stopping: bool = True
    patience: int = 20
    min_delta: float = 1e-4
    save_best: bool = True
    checkpoint_dir: str = "outputs/checkpoints"
```

## Integration Points

### External System Integration

```python
class TradeNetworkAPI:
    """API for external system integration."""

    def __init__(self, model_path: str):
        self.model = torch.load(model_path)
        self.model.eval()

    def predict_trade_link(self, city: str, good: str) -> Dict[str, float]:
        """API endpoint for trade prediction."""
        # Implementation with input validation and error handling
        pass

    def get_similar_cities(self, city: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """API endpoint for similarity analysis."""
        pass

    def analyze_supply_chain(self, good: str) -> Dict[str, Any]:
        """API endpoint for supply chain analysis."""
        pass
```

### Future Extensions

**Planned Enhancements:**

1. **Temporal Modeling**: Time-series trade pattern analysis
2. **Multi-Modal Features**: Geographic, economic, and social factors
3. **Reinforcement Learning**: Dynamic trade strategy optimization
4. **Large-Scale Networks**: Support for 100+ cities and goods
5. **Real-Time Updates**: Online learning for evolving trade patterns

## Testing Strategy

### Unit Testing Architecture

```python
class TestTradeDataLoader:
    """Test suite for data loading functionality."""

    def test_xml_loading(self):
        """Test XML data loading and validation."""
        pass

    def test_hardcoded_fallback(self):
        """Test fallback to hardcoded network."""
        pass

    def test_graph_conversion(self):
        """Test NetworkX to PyTorch Geometric conversion."""
        pass

class TestGNNModels:
    """Test suite for GNN model architectures."""

    def test_forward_pass(self):
        """Test model forward pass with synthetic data."""
        pass

    def test_link_prediction(self):
        """Test link prediction functionality."""
        pass
```

### Integration Testing

```python
def test_end_to_end_training():
    """Test complete training pipeline."""
    # Create synthetic data
    # Initialize model and trainer
    # Run short training
    # Validate outputs and metrics
    pass

def test_prediction_pipeline():
    """Test prediction workflow."""
    # Load pre-trained model
    # Make various predictions
    # Validate output format and values
    pass
```

This technical design provides a comprehensive blueprint for implementing, maintaining, and extending the Patricians IV GNN trade network analysis system.
