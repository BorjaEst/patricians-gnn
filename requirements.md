# Requirements Specification - Patricians IV Supply Chain Optimization

## Project Overview

**Purpose**: Optimize supply chain allocation for Patricians IV medieval trade network using Graph Neural Networks to minimize transportation costs while ensuring equal distribution of resources across cities.

**Primary Goal**: Input production targets → output optimal production allocation per city
**Users**: Personal learning project
**Success Criteria**: Minimize transport costs with equal resource distribution

**Scope**: 17 major Hanseatic cities, 19 different trade goods, focused on supply chain optimization and transportation routing.

## Functional Requirements (EARS Notation)

### FR-001: Data Loading and Preprocessing

**WHEN** the system loads trade network data from DrawIO XML files **THE SYSTEM SHALL** parse cities.drawio, production.drawio, and resources.drawio to extract structured trade network information.

**WHEN** processing DrawIO files **THE SYSTEM SHALL** extract city attributes including name, produces list, and population data (poor, wealthy, rich).

**WHEN** processing production relationships **THE SYSTEM SHALL** parse XML edges connecting cities to resources with appropriate weights and relationship types.

**WHEN** DrawIO files are unavailable **THE SYSTEM SHALL** fall back to hardcoded network data to ensure system availability.

**THE SYSTEM SHALL** validate data consistency across DrawIO files including city-resource relationships and reference integrity.

**WHEN** creating the network structure **THE SYSTEM SHALL** build a bipartite graph with 17+ cities and 19+ goods as distinct node types from parsed data.

### FR-002: Graph Neural Network Architecture

**THE SYSTEM SHALL** implement a heterogeneous GNN using PyTorch Geometric framework with separate message passing for city-good interactions.

**WHEN** initializing the model **THE SYSTEM SHALL** support configurable parameters including hidden dimensions (default 64), number of layers (default 3), and dropout rate (default 0.1).

**THE SYSTEM SHALL** implement a single heterogeneous GNN architecture (TradeNetworkGNN) for supply chain optimization tasks.

### FR-003: GNN-Enhanced Link Prediction Capabilities

**THE SYSTEM SHALL** predict production relationships using GNN message passing for supply chain optimization requirements.

**THE SYSTEM SHALL** predict supply relationships using network-aware embeddings to support distribution planning.

**WHEN** making link predictions **THE SYSTEM SHALL** apply HeteroConv message passing through forward() before generating probability scores.

**THE SYSTEM SHALL** provide optimize_allocation() method that combines GNN forward pass with production capability estimation and supply availability assessment.

**WHEN** making predictions **THE SYSTEM SHALL** return probability scores for production and supply capabilities to support optimization decisions.

### FR-004: Node Embedding Learning

**THE SYSTEM SHALL** generate 64-dimensional embeddings for cities capturing their trade characteristics and capabilities.

**THE SYSTEM SHALL** generate 64-dimensional embeddings for goods reflecting their category (raw material vs. processed) and production complexity.

**WHEN** computing embeddings **THE SYSTEM SHALL** enable similarity analysis between cities based on learned trade patterns.

### FR-005: Unified Training and Optimization

**THE SYSTEM SHALL** provide a specialized TradeNetworkTrainer optimized for the single TradeNetworkGNN model.

**WHEN** training the model **THE SYSTEM SHALL** integrate all training logic directly without nested trainer abstractions.

**THE SYSTEM SHALL** complete training in under 3 minutes on modern hardware with configurable epochs (default 100).

**THE SYSTEM SHALL** provide real-time inference capabilities with response times under 1 millisecond per query.

### FR-006: Economic Analysis Features

**THE SYSTEM SHALL** identify supply chain bottlenecks and efficient distribution networks.

**WHEN** analyzing trade routes **THE SYSTEM SHALL** recommend optimal paths for specific goods between cities.

**THE SYSTEM SHALL** simulate market disruptions and predict their propagation through the trade network.

### FR-007: Visualization and Analysis

**THE SYSTEM SHALL** generate embeddings visualizations showing learned city and good representations in 2D space.

**WHEN** analyzing network structure **THE SYSTEM SHALL** create network diagrams with cities, goods, and their relationships.

**THE SYSTEM SHALL** provide basic analysis capabilities for understanding learned representations.

### FR-008: Command Line Interface

**THE SYSTEM SHALL** provide CLI commands for training, prediction, and visualization.

**WHEN** using CLI for training **THE SYSTEM SHALL** accept parameters for data path, output directory, epochs, learning rate, hidden dimensions, and GPU usage.

**WHEN** making predictions via CLI **THE SYSTEM SHALL** accept production targets and return optimal allocation per city.

**WHEN** using visualization commands **THE SYSTEM SHALL** generate embedding plots and network diagrams.

### FR-009: Data Pipeline Management

**THE SYSTEM SHALL** provide a DrawIOParser class to extract trade network data from XML-based diagram files.

**WHEN** parsing cities.drawio **THE SYSTEM SHALL** extract city objects with label, type, produces, and population attributes.

**WHEN** parsing production.drawio **THE SYSTEM SHALL** extract production relationships between cities and resources with edge weights.

**WHEN** parsing resources.drawio **THE SYSTEM SHALL** extract resource nodes and their production requirements from other resources.

**THE SYSTEM SHALL** validate parsed data for consistency including duplicate detection and reference verification.

**WHEN** data validation fails **THE SYSTEM SHALL** provide detailed error messages with file locations and recommendations for fixes.

**THE SYSTEM SHALL** provide distribution plans that satisfy complete coverage requirement for all cities and all resources.

### FR-016: Core Optimization Framework

**THE SYSTEM SHALL** support basic optimization with cost minimization and equal distribution as primary objectives.

**WHEN** solving optimization problems **THE SYSTEM SHALL** provide configurable redundancy levels and basic constraint parameters.

**THE SYSTEM SHALL** generate optimization solutions with core performance metrics including total transportation cost and distribution equity score.

**THE SYSTEM SHALL** support basic what-if analysis by allowing users to modify production targets and recalculate optimal allocations.

## Non-Functional Requirements

### NFR-001: Performance

- Training completion: Under 3 minutes on modern hardware
- Inference speed: Under 1 millisecond per query
- Memory usage: Efficient for 17 cities and 19 goods

### NFR-002: Usability

- Simple CLI interface with three commands: train, predict, visualize
- Clear error messages and validation feedback
- Intuitive DrawIO file format support

### NFR-003: Maintainability

- Maximum 2 model architectures for comparison
- Modular design with clear separation of concerns
- Comprehensive documentation for DrawIO file format

### SR-001: Data Protection

**THE SYSTEM SHALL** handle input data without exposing sensitive information in logs or outputs.

**WHEN** processing trade data **THE SYSTEM SHALL** validate inputs to prevent injection attacks.

**THE SYSTEM SHALL** use secure file handling practices for all data operations.

## Acceptance Criteria

### AC-001: Core Functionality

- [ ] Load 17-city, 19-good trade network successfully
- [ ] Train GNN model with >85% production accuracy
- [ ] Generate meaningful embeddings for cities and goods
- [ ] Predict trade relationships with confidence scores
- [ ] Complete training in under 3 minutes on standard hardware

### AC-002: Advanced Features

- [ ] Perform supply chain analysis and bottleneck identification
- [ ] Simulate market disruptions and predict propagation
- [ ] Provide route optimization recommendations
- [ ] Generate comprehensive evaluation metrics
- [ ] Create publication-quality visualizations

### AC-003: Optimization Capabilities

- [ ] Optimize production allocation for given resource targets
- [ ] Calculate exact quantities including production chain dependencies
- [ ] Ensure equal distribution of resources across all cities
- [ ] Minimize total transportation costs using distance-based routing
- [ ] Support configurable redundancy levels for risk mitigation
- [ ] Handle multi-commodity optimization with consolidated shipping

### AC-004: Technical Quality

- [ ] Achieve >80% unit test coverage
- [ ] Pass all integration tests
- [ ] Meet performance benchmarks for training and inference
- [ ] Demonstrate reproducible results across runs
- [ ] Provide comprehensive documentation and examples

## Assumptions and Constraints

### Assumptions

- Trade network data represents historical Hanseatic League patterns
- Production capabilities are relatively stable over time
- Network topology changes are infrequent
- Users have basic understanding of graph neural networks

### Optimization Assumptions

- **Static Allocation**: System optimizes for current state, not dynamic reallocation over time
- **Steady-State Operations**: No seasonal variations in production or demand
- **Unlimited Production Capacity**: Cities can produce unlimited quantities of resources they can make
- **Linear Transportation Costs**: Costs are proportional to distance from cities.drawio edge weights
- **Equal Distribution Requirement**: All cities receive equal quantities regardless of size or wealth
- **No Route Restrictions**: All city-to-city connections available for trade
- **Equal Resource Priority**: All resources treated with same importance level
- **Simplified Algorithm Approach**: Focus on linear programming for core optimization before advanced metaheuristics

### Production Chain Assumptions

- **Exact Quantity Planning**: System calculates precise amounts, not relative priorities
- **Dependency Modeling**: Resource transformation chains fully captured in production relationships
- **No Production Delays**: Instantaneous transformation of inputs to outputs
- **Perfect Quality**: No waste or loss in production or transportation processes

### Constraints

- Limited to medieval trade goods and cities from Patricians IV
- Model complexity constrained by available computational resources
- Training data is limited to game-based trade relationships
- Performance targets based on single-GPU or CPU-only execution
- Optimization algorithms must handle networks up to 50 cities and 100 goods
- Redundancy levels configurable but limited by network connectivity
- Transportation routes limited to connections defined in cities.drawio
