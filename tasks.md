# Implementation Tasks - Patricians IV Supply Chain Optimization

## Implementation Plan - Simplified Focus

### Phase 1: Core Data Pipeline (Priority: Essential)

#### Task 1.1: DrawIO Parser Implementation

- **Description**: Implement simplified DrawIO XML parsing for cities, production, and resources
- **Expected Outcome**: Basic parser that extracts essential trade network data
- **Dependencies**: None
- **Status**: TODO
- **Files**: `src/patricians_gnn/drawio_parser.py`

#### Task 1.2: Data Loading Optimization

- **Description**: Streamline TradeDataLoader for supply chain focus
- **Expected Outcome**: Efficient data loading with supply chain optimization support
- **Dependencies**: Task 1.1
- **Status**: TODO
- **Files**: `src/patricians_gnn/data.py`

#### Task 1.3: Dataset Simplification

- **Description**: Simplify TradeDataset for optimization tasks
- **Expected Outcome**: Clean dataset interface for GNN training
- **Dependencies**: Task 1.2
- **Status**: TODO
- **Files**: `src/patricians_gnn/data.py`

### Phase 2: Streamlined Model Architecture (Priority: Essential)

#### Task 2.1: Primary GNN Model

- **Description**: Implement TradeNetworkGNN for supply chain optimization
- **Expected Outcome**: Working heterogeneous GNN with 64-dim embeddings
- **Dependencies**: Task 1.3
- **Status**: TODO
- **Files**: `src/patricians_gnn/models.py`

#### Task 2.2: Baseline Model

- **Description**: Implement SimpleHeteroGNN as comparison baseline
- **Expected Outcome**: Lightweight alternative model architecture
- **Dependencies**: Task 2.1
- **Status**: TODO
- **Files**: `src/patricians_gnn/models.py`

#### Task 2.3: Multi-task Training

- **Description**: Implement training for production and supply prediction
- **Expected Outcome**: Single trainer supporting both prediction tasks
- **Dependencies**: Task 2.2
- **Status**: TODO
- **Files**: `src/patricians_gnn/training.py`

### Phase 3: Supply Chain Optimization Engine (Priority: Essential)

#### Task 3.1: Core Optimizer

- **Description**: Implement SupplyChainOptimizer for allocation optimization
- **Expected Outcome**: Working optimizer that minimizes transport costs
- **Dependencies**: Task 2.3
- **Status**: TODO
- **Files**: `src/patricians_gnn/optimization.py`

#### Task 3.2: Transportation Cost Calculation

- **Description**: Implement distance-based cost calculation from DrawIO
- **Expected Outcome**: Accurate cost modeling for route optimization
- **Dependencies**: Task 3.1
- **Status**: TODO
- **Files**: `src/patricians_gnn/optimization.py`

#### Task 3.3: Equal Distribution Constraint

- **Description**: Implement equal distribution requirement across cities
- **Expected Outcome**: Constraint handling ensuring fair resource allocation
- **Dependencies**: Task 3.2
- **Status**: TODO
- **Files**: `src/patricians_gnn/optimization.py`

### Phase 4: Essential CLI Interface (Priority: Medium)

#### Task 4.1: Train Command

- **Description**: Implement basic training CLI with essential parameters
- **Expected Outcome**: Simple CLI for model training
- **Dependencies**: Task 2.3
- **Status**: TODO
- **Files**: `src/patricians_gnn/cli.py`

#### Task 4.2: Predict Command

- **Description**: Implement prediction CLI for supply chain optimization
- **Expected Outcome**: CLI accepts targets, returns allocation plan
- **Dependencies**: Task 3.3
- **Status**: TODO
- **Files**: `src/patricians_gnn/cli.py`

#### Task 4.3: Visualize Command

- **Description**: Implement visualization CLI for embeddings and results
- **Expected Outcome**: Basic visualization generation
- **Dependencies**: Task 4.2
- **Status**: TODO
- **Files**: `src/patricians_gnn/cli.py`

### Phase 5: Basic Visualizations (Priority: Medium)

#### Task 5.1: Embedding Plots

- **Description**: Implement 2D embedding visualization
- **Expected Outcome**: Clear separation of city/good embeddings
- **Dependencies**: Task 4.1
- **Status**: TODO
- **Files**: `src/patricians_gnn/visualization.py`

#### Task 5.2: Network Diagrams

- **Description**: Implement basic network structure visualization
- **Expected Outcome**: Clear graph showing cities and connections
- **Dependencies**: Task 5.1
- **Status**: TODO
- **Files**: `src/patricians_gnn/visualization.py`

#### Task 5.3: Allocation Results

- **Description**: Implement optimization results visualization
- **Expected Outcome**: Clear display of optimal allocation per city
- **Dependencies**: Task 5.2
- **Status**: TODO
- **Files**: `src/patricians_gnn/visualization.py`

### Phase 6: Integration and Testing (Priority: Medium)

#### Task 6.1: End-to-End Integration

- **Description**: Integrate all components into working system
- **Expected Outcome**: Complete workflow from DrawIO to optimization
- **Dependencies**: Task 5.3
- **Status**: TODO
- **Files**: All modules

#### Task 6.2: Basic Testing

- **Description**: Implement essential unit tests for core functionality
- **Expected Outcome**: Reliable core functionality validation
- **Dependencies**: Task 6.1
- **Status**: TODO
- **Files**: `tests/`

#### Task 6.3: Performance Validation

- **Description**: Verify training completes under 3 minutes
- **Expected Outcome**: Performance targets met
- **Dependencies**: Task 6.2
- **Status**: TODO

## Removed/Simplified Components

### Features Eliminated for Focus:

1. **Advanced CLI Features**: Complex parameter validation, extensive subcommands
2. **Multiple Model Comparison**: Reduced from 3+ architectures to 2 maximum
3. **Advanced Evaluation Framework**: Complex metrics, statistical analysis
4. **Comprehensive Visualizations**: Interactive plots, detailed dashboards
5. **Advanced Optimization**: Multi-objective optimization, complex constraints

### Simplified Scope:

- **Data Pipeline**: DrawIO parsing only (no hardcoded fallback)
- **Models**: 2 architectures maximum for comparison
- **CLI**: 3 commands only (train, predict, visualize)
- **Optimization**: Single objective (minimize transport costs + equal distribution)
- **Visualizations**: Essential plots only (embeddings, network, results)

## Success Criteria

### Minimum Viable Product (MVP):

1. **Core Functionality**: DrawIO → GNN → Optimization → Allocation Plan
2. **Performance**: Training under 3 minutes, optimization under 1 second
3. **Usability**: Simple CLI interface with clear error messages
4. **Accuracy**: Meaningful embeddings and reasonable optimization results

### Implementation Timeline:

- **Week 1**: Phase 1 & 2 (Data pipeline + Models)
- **Week 2**: Phase 3 & 4 (Optimization + CLI)
- **Week 3**: Phase 5 & 6 (Visualization + Integration)

This simplified task plan focuses on the essential supply chain optimization objective while maintaining GNN learning capabilities for your personal learning project.
