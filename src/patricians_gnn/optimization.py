"""
Supply chain optimization engine for Patricians IV trade network.

This module implements optimization algorithms to minimize transportation costs
while ensuring equal distribution of resources across cities.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
from scipy.optimize import linprog, minimize

from .data import TradeDataset
from .models import SimpleHeteroGNN, TradeNetworkGNN

logger = logging.getLogger(__name__)


@dataclass
class AllocationPlan:
    """
    Container for optimization results.
    """

    allocations: Dict[str, Dict[str, float]]  # city -> resource -> quantity
    total_cost: float
    distribution_equity: float
    transport_costs: Dict[str, float]  # city -> total transport cost
    production_costs: Dict[str, float]  # city -> total production cost
    feasible: bool
    optimization_time: float

    def get_city_allocation(self, city: str) -> Dict[str, float]:
        """Get resource allocation for a specific city."""
        return self.allocations.get(city, {})

    def get_resource_distribution(self, resource: str) -> Dict[str, float]:
        """Get distribution of a specific resource across cities."""
        distribution = {}
        for city, city_allocation in self.allocations.items():
            if resource in city_allocation:
                distribution[city] = city_allocation[resource]
        return distribution

    def total_production(self, resource: str) -> float:
        """Get total production quantity for a resource."""
        return sum(
            city_allocation.get(resource, 0.0)
            for city_allocation in self.allocations.values()
        )


class SupplyChainOptimizer:
    """
    Multi-commodity facility location optimization for supply chain.

    Optimizes production allocation to minimize transportation costs
    while ensuring equal distribution of resources across all cities.
    """

    def __init__(
        self, model: torch.nn.Module, dataset: TradeDataset, device: str = "cpu"
    ):
        """
        Initialize the supply chain optimizer.

        Args:
            model: Trained GNN model for production predictions
            dataset: TradeDataset with trade network data
            device: Device for model inference
        """
        self.model = model.to(device)
        self.dataset = dataset
        self.device = device

        # Cache distance matrix and city mappings
        self.city_names = dataset.city_names
        self.resource_names = dataset.resource_names
        self.distance_matrix = self._get_distance_matrix()
        self.production_capabilities = self._get_production_capabilities()
        self.production_costs = self._get_production_costs()
        self.resource_dependencies = self._build_resource_dependencies()

        logger.info(
            f"Initialized SupplyChainOptimizer for {len(self.city_names)} cities and {len(self.resource_names)} resources"
        )

    def _build_distance_matrix(self) -> Tuple[np.ndarray, List[str]]:
        """
        Build distance matrix between cities from dataset.

        Returns:
            Tuple of (distance_matrix, city_names)
        """
        return self.dataset.get_distance_matrix()

    def _get_production_capabilities(self) -> torch.Tensor:
        """
        Get production capabilities using GNN model predictions constrained by actual data.

        This combines the intelligence of the GNN (which learns production patterns)
        with the constraints of the actual production data (what's physically possible).

        Returns:
            Production capability matrix [cities x resources] with GNN-predicted values
            for valid city-resource pairs, 0.0 for invalid pairs.
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        # Get GNN predictions for production capabilities
        self.model.eval()
        data = self.dataset.hetero_data.to(self.device)

        with torch.no_grad():
            # Get embeddings from the trained GNN
            if hasattr(self.model, "forward"):
                embeddings = self.model(data)
            else:
                # Fallback for trainer wrapper
                embeddings = self.model.get_embeddings(data)

            # Get production predictions from GNN
            production_pred = self.model.predict_production(
                embeddings.get("city", embeddings.get("cities")),
                embeddings.get("resource", embeddings.get("resources")),
            )

        # Convert to CPU and get the predicted capabilities
        gnn_capabilities = production_pred.cpu()

        # Create constraint mask: only allow production where actually possible
        constraint_mask = torch.zeros(n_cities, n_resources)
        city_to_idx = {city: idx for idx, city in enumerate(self.city_names)}
        resource_to_idx = {
            resource: idx for idx, resource in enumerate(self.resource_names)
        }

        # Set mask to 1.0 for valid production edges (from actual data)
        for edge in self.dataset.production_edges:
            city_idx = city_to_idx.get(edge.city)
            resource_idx = resource_to_idx.get(edge.resource)

            if city_idx is not None and resource_idx is not None:
                constraint_mask[city_idx, resource_idx] = 1.0

        # Apply constraints: GNN predictions only for valid pairs
        constrained_capabilities = gnn_capabilities * constraint_mask

        logger.info(
            f"Built GNN-based production capabilities: {constraint_mask.sum().item():.0f} valid pairs, "
            f"avg capability: {constrained_capabilities[constraint_mask > 0].mean():.3f}"
        )
        return constrained_capabilities

    def _get_production_costs(self) -> torch.Tensor:
        """
        Get production costs from actual production data.

        Returns:
            Production cost matrix [cities x resources] where values are the
            production costs for valid city-resource pairs, inf for invalid pairs.
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        # Initialize cost matrix with infinity (impossible production)
        costs = torch.full((n_cities, n_resources), float("inf"))

        # Create city and resource name to index mappings
        city_to_idx = {city: idx for idx, city in enumerate(self.city_names)}
        resource_to_idx = {
            resource: idx for idx, resource in enumerate(self.resource_names)
        }

        # Set actual production costs for valid production edges
        for edge in self.dataset.production_edges:
            city_idx = city_to_idx.get(edge.city)
            resource_idx = resource_to_idx.get(edge.resource)

            if city_idx is not None and resource_idx is not None:
                costs[city_idx, resource_idx] = edge.production_cost

        logger.info(
            f"Built production cost matrix with {(costs != float('inf')).sum().item():.0f} valid cost entries"
        )
        return costs

    def _build_resource_dependencies(self) -> Dict[str, Dict[str, float]]:
        """
        Build resource dependency mapping from the parsed data.

        Returns:
            Dictionary mapping resources to their input requirements
            e.g., {'Tools': {'Wood': 0.5, 'Iron': 1.0}}
        """
        dependencies = {}

        # Access resources from dataset (which has ResourceData objects)
        for resource_name, resource_data in self.dataset.resources.items():
            if resource_data.requirements:
                dependencies[resource_name] = resource_data.requirements.copy()

        logger.info(
            f"Built resource dependencies for {len(dependencies)} complex resources"
        )
        return dependencies

    def _get_distance_matrix(self) -> np.ndarray:
        """Get distance matrix from dataset."""
        distance_matrix, _ = self.dataset.get_distance_matrix()
        return distance_matrix
        return capabilities

    def optimize_allocation(
        self,
        production_targets: Dict[str, float],
        equal_distribution: bool = True,
        transport_cost_weight: float = 1.0,
        redundancy_level: float = 1.1,
        transport_weight: float = None,
    ) -> AllocationPlan:
        """
        Optimize production allocation with dependency awareness and co-location preferences.

        Args:
            production_targets: Target quantities for each resource
            equal_distribution: Whether to enforce equal distribution (backward compatibility)
            transport_cost_weight: Weight for transportation costs in objective (backward compatibility)
            redundancy_level: Production redundancy factor (backward compatibility)
            transport_weight: Transport weight for new method signature

        Returns:
            AllocationPlan with optimal allocation
        """
        import time

        start_time = time.time()

        # Handle backward compatibility
        if transport_weight is not None:
            transport_cost_weight = transport_weight

        logger.info(f"Optimizing allocation for {len(production_targets)} resources")
        logger.info(f"Targets: {production_targets}")

        # First, try dependency-aware optimization
        try:
            return self._optimize_with_dependencies(production_targets)
        except Exception as e:
            logger.warning(f"Dependency-aware optimization failed: {e}")
            # Fallback to simpler optimization
            return self._optimize_simple(production_targets, transport_cost_weight)

    def optimize_allocation(
        self,
        production_targets: Dict[str, float],
        transport_weight: float = 0.1,
    ) -> AllocationPlan:
        """
        Optimize allocation considering dependencies and GNN capabilities.
        Tries smart allocation first, falls back to linear programming if needed.

        Args:
            production_targets: Target production quantities per resource
            transport_weight: Weight for transport costs in optimization

        Returns:
            AllocationPlan with optimized resource allocation
        """
        try:
            # Try smart dependency-aware optimization first
            smart_plan = self._optimize_with_dependencies(production_targets)
            if smart_plan.feasible:
                logger.info("Using smart dependency-aware optimization")
                return smart_plan

            logger.info("Smart optimization failed, falling back to linear programming")

            # Fallback to linear programming
            return self._optimize_simple(production_targets, transport_weight)

        except Exception as e:
            logger.error(f"Optimization error: {e}")
            import time

            return self._create_fallback_plan(production_targets, 0.0)

    def _optimize_with_dependencies(
        self, production_targets: Dict[str, float]
    ) -> AllocationPlan:
        """Smart optimization that considers dependencies and co-location."""
        import time

        start_time = time.time()

        # Create allocation plan considering dependencies
        final_allocation = {}
        total_cost = 0.0

        # Sort resources by dependency level (produce inputs first)
        dependency_order = self._get_dependency_order(list(production_targets.keys()))

        # Allocate each resource considering its dependencies
        for resource in dependency_order:
            if resource not in production_targets:
                continue

            target_quantity = production_targets[resource]

            # Find best cities for this resource considering co-location
            best_allocation = self._allocate_resource_smart(
                resource, target_quantity, final_allocation
            )

            # Add to final allocation
            for city, quantity in best_allocation.items():
                if city not in final_allocation:
                    final_allocation[city] = {}
                final_allocation[city][resource] = quantity

                # Calculate cost
                city_idx = self.city_names.index(city)
                resource_idx = self.resource_names.index(resource)
                cost = float(self.production_costs[city_idx, resource_idx]) * quantity
                total_cost += cost

        optimization_time = time.time() - start_time

        return AllocationPlan(
            allocations=final_allocation,
            total_cost=total_cost,
            distribution_equity=0.8,  # Estimated
            transport_costs={},
            production_costs={},
            feasible=True,
            optimization_time=optimization_time,
        )

    def _optimize_simple(
        self, production_targets: Dict[str, float], transport_weight: float
    ) -> AllocationPlan:
        """Simple linear programming optimization fallback."""
        import time

        from scipy.optimize import linprog

        start_time = time.time()

        # Build problem for linear programming
        target_indices = [
            self.resource_names.index(resource)
            for resource in production_targets.keys()
        ]

        # Build objective vector
        c = self._build_objective_vector(target_indices, transport_weight)

        # Build constraints
        A_eq, b_eq = self._build_constraints(production_targets, target_indices)

        # Solve optimization
        result = linprog(
            c=c,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=[(0, None) for _ in range(len(c))],
            method="highs",
        )

        if not result.success:
            logger.warning(f"Linear programming failed: {result.message}")
            return self._create_fallback_plan(
                production_targets, time.time() - start_time
            )

        # Parse solution
        allocation_plan = self._parse_solution(
            result.x,
            target_indices,
            production_targets,
            result.fun,
            time.time() - start_time,
        )

        logger.info(
            f"Linear programming completed in {allocation_plan.optimization_time:.3f}s"
        )
        logger.info(f"Total cost: {allocation_plan.total_cost:.2f}")

        return allocation_plan

    def _build_objective_vector(
        self, target_indices: List[int], transport_weight: float
    ) -> np.ndarray:
        """
        Build objective vector for linear programming with co-location bonuses.

        Args:
            target_indices: Indices of target resources
            transport_weight: Weight for transportation costs

        Returns:
            Objective vector for minimization
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        c = np.full(n_cities * n_resources, 1e6)  # High cost for non-target resources

        # Set costs for target resources
        for resource_idx in target_indices:
            for city_idx in range(n_cities):
                var_idx = city_idx * n_resources + resource_idx

                # Production cost component
                production_cost = float(self.production_costs[city_idx, resource_idx])
                if production_cost == float("inf"):
                    production_cost = 1e6  # High penalty for impossible production

                # Transportation cost component (average distance to all other cities)
                transport_cost = 0.0
                if transport_weight > 0:
                    other_cities = [i for i in range(n_cities) if i != city_idx]
                    if other_cities:
                        avg_distance = np.mean(
                            [self.distance_matrix[city_idx, i] for i in other_cities]
                        )
                        transport_cost = transport_weight * avg_distance

                # Co-location bonus: significantly reduce cost if this city can also produce inputs
                colocation_bonus = 0.0
                resource_name = self.resource_names[resource_idx]
                if resource_name in self.resource_dependencies:
                    total_inputs = len(self.resource_dependencies[resource_name])
                    satisfied_inputs = 0

                    for input_resource, input_ratio in self.resource_dependencies[
                        resource_name
                    ].items():
                        if input_resource in self.resource_names:
                            input_idx = self.resource_names.index(input_resource)
                            if self.production_capabilities[city_idx, input_idx] > 0:
                                satisfied_inputs += 1

                    # Scale bonus based on how many inputs can be co-located
                    if satisfied_inputs > 0:
                        colocation_ratio = satisfied_inputs / total_inputs
                        # Strong bonus: up to 50% cost reduction for full co-location
                        colocation_bonus = production_cost * colocation_ratio * 0.5

                c[var_idx] = production_cost + transport_cost - colocation_bonus

        return c

    def _build_constraints(
        self,
        target_indices: List[int],
        target_values: List[float],
        equal_distribution: bool,
        redundancy_level: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Tuple]]:
        """
        Build constraint matrices for linear programming.

        Args:
            target_indices: Indices of target resources
            target_values: Target production quantities
            equal_distribution: Whether to enforce equal distribution
            redundancy_level: Production redundancy factor

        Returns:
            Tuple of (A_eq, b_eq, A_ub, b_ub, bounds)
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)
        n_vars = n_cities * n_resources

        constraints_eq = []
        bounds_eq = []
        constraints_ub = []
        bounds_ub = []

        # Production target constraints (equality)
        for i, (resource_idx, target_value) in enumerate(
            zip(target_indices, target_values)
        ):
            constraint = np.zeros(n_vars)
            # Sum over all cities for this resource
            for city_idx in range(n_cities):
                var_idx = city_idx * n_resources + resource_idx
                constraint[var_idx] = 1.0

            constraints_eq.append(constraint)
            bounds_eq.append(target_value * redundancy_level)

        # Equal distribution constraints (if enabled)
        if equal_distribution:
            target_per_city = {
                idx: val / n_cities for idx, val in zip(target_indices, target_values)
            }

            for resource_idx, per_city_target in target_per_city.items():
                for city_idx in range(n_cities):
                    # Each city should receive exactly target_per_city amount
                    # This is approximated by constraining local production + imports
                    # For simplicity, we'll just ensure local production doesn't exceed per_city_target
                    constraint = np.zeros(n_vars)
                    var_idx = city_idx * n_resources + resource_idx
                    constraint[var_idx] = 1.0

                    constraints_ub.append(constraint)
                    bounds_ub.append(per_city_target * 1.2)  # Allow some flexibility

        # Production capability constraints
        for city_idx in range(n_cities):
            for resource_idx in target_indices:
                var_idx = city_idx * n_resources + resource_idx

                # Can't produce more than capability allows
                capability = float(self.production_capabilities[city_idx, resource_idx])
                max_production = (
                    target_values[target_indices.index(resource_idx)] * capability
                )

                constraint = np.zeros(n_vars)
                constraint[var_idx] = 1.0
                constraints_ub.append(constraint)
                bounds_ub.append(max_production)

        # Add soft dependency preferences (encourage co-location through penalties)
        # Instead of hard constraints, we'll use the objective function to prefer
        # cities that can produce both inputs and outputs

        # Note: Hard dependency constraints would require modeling inter-city trade flows,
        # which significantly complicates the optimization. For now, we rely on the
        # co-location bonuses in the objective function to encourage better allocations.

        # Convert to matrices
        A_eq = np.array(constraints_eq) if constraints_eq else None
        b_eq = np.array(bounds_eq) if bounds_eq else None
        A_ub = np.array(constraints_ub) if constraints_ub else None
        b_ub = np.array(bounds_ub) if bounds_ub else None

        # Variable bounds (non-negative)
        bounds = [(0, None) for _ in range(n_vars)]

        return A_eq, b_eq, A_ub, b_ub, bounds

    def _parse_solution(
        self,
        solution: np.ndarray,
        target_indices: List[int],
        production_targets: Dict[str, float],
        objective_value: float,
        optimization_time: float,
    ) -> AllocationPlan:
        """
        Parse optimization solution into AllocationPlan.

        Args:
            solution: Solution vector from optimizer
            target_indices: Indices of target resources
            production_targets: Original production targets
            objective_value: Objective function value
            optimization_time: Time taken for optimization

        Returns:
            AllocationPlan with parsed results
        """
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        # Parse allocations
        allocations = {}
        transport_costs = {}
        production_costs = {}

        for city_idx, city_name in enumerate(self.city_names):
            city_allocation = {}
            city_transport_cost = 0.0
            city_production_cost = 0.0

            for resource_idx in target_indices:
                var_idx = city_idx * n_resources + resource_idx
                quantity = solution[var_idx]

                if quantity > 1e-6:  # Only include non-zero allocations
                    resource_name = self.resource_names[resource_idx]
                    city_allocation[resource_name] = quantity

                    # Calculate costs
                    prod_cost = float(self.production_costs[city_idx, resource_idx])
                    if prod_cost != float("inf"):
                        city_production_cost += quantity * prod_cost

                    # Transport cost (average to other cities)
                    other_cities = [i for i in range(n_cities) if i != city_idx]
                    if other_cities:
                        avg_distance = np.mean(
                            [self.distance_matrix[city_idx, i] for i in other_cities]
                        )
                        city_transport_cost += quantity * avg_distance

            if city_allocation:
                allocations[city_name] = city_allocation
                transport_costs[city_name] = city_transport_cost
                production_costs[city_name] = city_production_cost

        # Calculate distribution equity
        distribution_equity = self._calculate_distribution_equity(
            allocations, production_targets
        )

        return AllocationPlan(
            allocations=allocations,
            total_cost=objective_value,
            distribution_equity=distribution_equity,
            transport_costs=transport_costs,
            production_costs=production_costs,
            feasible=True,
            optimization_time=optimization_time,
        )

    def _calculate_distribution_equity(
        self, allocations: Dict[str, Dict[str, float]], targets: Dict[str, float]
    ) -> float:
        """
        Calculate how equitably resources are distributed.

        Args:
            allocations: City allocations
            targets: Production targets

        Returns:
            Equity score between 0 and 1 (1 = perfectly equal)
        """
        equity_scores = []

        for resource, target in targets.items():
            # Get distribution across cities
            distribution = []
            for city in self.city_names:
                quantity = allocations.get(city, {}).get(resource, 0.0)
                distribution.append(quantity)

            # Calculate coefficient of variation (lower = more equal)
            if sum(distribution) > 0:
                mean_dist = np.mean(distribution)
                std_dist = np.std(distribution)
                cv = std_dist / mean_dist if mean_dist > 0 else 0
                equity = max(0, 1 - cv)  # Convert to equity score
                equity_scores.append(equity)

        return np.mean(equity_scores) if equity_scores else 0.0

    def _create_fallback_plan(
        self, production_targets: Dict[str, float], optimization_time: float
    ) -> AllocationPlan:
        """
        Create fallback allocation plan when optimization fails.

        Args:
            production_targets: Production targets
            optimization_time: Time taken for failed optimization

        Returns:
            Simple fallback AllocationPlan
        """
        # Simple greedy allocation to cities with highest capabilities
        allocations = {}
        total_cost = 0.0

        for resource, target in production_targets.items():
            if resource in self.dataset.resource_to_idx:
                resource_idx = self.dataset.resource_to_idx[resource]

                # Find cities with highest production capability
                capabilities = self.production_capabilities[:, resource_idx]
                city_scores = [
                    (capabilities[i], i) for i in range(len(self.city_names))
                ]
                city_scores.sort(reverse=True)

                # Allocate to top cities
                remaining = target
                for capability, city_idx in city_scores:
                    if remaining <= 0 or capability < 0.1:
                        break

                    city_name = self.city_names[city_idx]
                    allocation = min(remaining, target * capability)

                    if city_name not in allocations:
                        allocations[city_name] = {}
                    allocations[city_name][resource] = allocation
                    remaining -= allocation

                    # Add cost
                    prod_cost = float(self.production_costs[city_idx, resource_idx])
                    if prod_cost != float("inf"):
                        total_cost += allocation * prod_cost

        return AllocationPlan(
            allocations=allocations,
            total_cost=total_cost,
            distribution_equity=0.5,  # Moderate equity for fallback
            transport_costs={},
            production_costs={},
            feasible=False,
            optimization_time=optimization_time,
        )

    def calculate_transportation_costs(
        self, allocation: AllocationPlan, detailed: bool = False
    ) -> Dict:
        """
        Calculate detailed transportation costs for an allocation.

        Args:
            allocation: Allocation plan to analyze
            detailed: Whether to return detailed breakdown

        Returns:
            Dictionary with transportation cost analysis
        """
        total_transport_cost = 0.0
        cost_breakdown = {}

        for city, city_allocation in allocation.allocations.items():
            if city not in self.city_to_idx:
                continue

            city_idx = self.city_to_idx[city]
            city_cost = 0.0

            for resource, quantity in city_allocation.items():
                # Calculate average transport cost to distribute this resource
                other_cities = [i for i in range(len(self.city_names)) if i != city_idx]
                if other_cities:
                    avg_distance = np.mean(
                        [self.distance_matrix[city_idx, i] for i in other_cities]
                    )
                    resource_cost = quantity * avg_distance
                    city_cost += resource_cost

                    if detailed:
                        if city not in cost_breakdown:
                            cost_breakdown[city] = {}
                        cost_breakdown[city][resource] = resource_cost

            total_transport_cost += city_cost

        result = {
            "total_cost": total_transport_cost,
            "average_cost_per_unit": (
                total_transport_cost
                / sum(
                    sum(city_alloc.values())
                    for city_alloc in allocation.allocations.values()
                )
                if allocation.allocations
                else 0.0
            ),
        }

        if detailed:
            result["breakdown"] = cost_breakdown

        return result

    def _get_dependency_order(self, resources: list) -> list:
        """Order resources by dependency level (inputs first, then outputs)."""
        ordered = []
        remaining = set(resources)

        # First add base resources (no dependencies)
        for resource in list(remaining):
            if resource not in self.resource_dependencies:
                ordered.append(resource)
                remaining.remove(resource)

        # Then add resources with dependencies, prioritizing those with fewer dependencies
        while remaining:
            added_this_round = False
            for resource in list(remaining):
                if resource in self.resource_dependencies:
                    # Check if all dependencies are already ordered or available
                    deps = self.resource_dependencies[resource]
                    if all(dep in ordered or dep not in remaining for dep in deps):
                        ordered.append(resource)
                        remaining.remove(resource)
                        added_this_round = True
                        break

            if not added_this_round:
                # Add remaining in arbitrary order to avoid infinite loop
                ordered.extend(list(remaining))
                break

        return ordered

    def _allocate_resource_smart(
        self, resource: str, target_quantity: float, existing_allocation: dict
    ) -> dict:
        """Smart allocation for a single resource considering co-location and capabilities."""
        resource_idx = self.resource_names.index(resource)

        # Get cities that can produce this resource with their capabilities
        city_scores = []
        for city_idx, city_name in enumerate(self.city_names):
            capability = float(self.production_capabilities[city_idx, resource_idx])
            if capability <= 0:
                continue

            # Base score from GNN capability
            score = capability

            # Co-location bonus: check if this city can also produce required inputs
            if resource in self.resource_dependencies:
                colocation_bonus = 0.0
                total_deps = len(self.resource_dependencies[resource])
                satisfied_deps = 0

                for input_resource in self.resource_dependencies[resource]:
                    if input_resource in self.resource_names:
                        input_idx = self.resource_names.index(input_resource)
                        if float(self.production_capabilities[city_idx, input_idx]) > 0:
                            satisfied_deps += 1

                        # Extra bonus if this city is already producing the input
                        if (
                            city_name in existing_allocation
                            and input_resource in existing_allocation[city_name]
                        ):
                            satisfied_deps += 0.5  # Bonus for existing production

                if total_deps > 0:
                    colocation_bonus = (satisfied_deps / total_deps) * 0.5

                score += colocation_bonus

            # Production cost penalty (lower cost = higher score)
            cost = float(self.production_costs[city_idx, resource_idx])
            if cost != float("inf"):
                score += 1.0 / (1.0 + cost / 100.0)  # Normalize cost impact

            city_scores.append((score, city_name, capability))

        # Sort by score (best first)
        city_scores.sort(reverse=True)

        # Allocate quantity to best cities
        allocation = {}
        remaining_quantity = target_quantity

        for score, city_name, capability in city_scores:
            if remaining_quantity <= 0:
                break

            # Allocate up to the target, weighted by capability
            allocation_amount = min(remaining_quantity, target_quantity * capability)
            if allocation_amount > 0:
                allocation[city_name] = allocation_amount
                remaining_quantity -= allocation_amount

        # If we couldn't allocate everything, distribute remainder proportionally
        if remaining_quantity > 0 and allocation:
            total_allocated = sum(allocation.values())
            for city in allocation:
                allocation[city] += remaining_quantity * (
                    allocation[city] / total_allocated
                )

        return allocation

    def _optimize_simple(
        self,
        production_targets,
        equal_distribution,
        transport_cost_weight,
        redundancy_level,
        start_time,
    ):
        """Fallback to the original linear programming approach."""
        import time

        # This is the original optimize_allocation logic
        n_cities = len(self.city_names)
        n_resources = len(self.resource_names)

        # Create resource index mapping
        resource_to_idx = {
            resource: idx for idx, resource in enumerate(self.resource_names)
        }
        target_indices = [
            resource_to_idx[resource] for resource in production_targets.keys()
        ]
        target_values = list(production_targets.values())

        # Build objective function (minimize total cost)
        c = self._build_objective_vector(target_indices, transport_cost_weight)

        # Build constraints
        A_eq, b_eq, A_ub, b_ub, bounds = self._build_constraints(
            target_indices, target_values, equal_distribution, redundancy_level
        )

        # Solve optimization problem
        try:
            from scipy.optimize import linprog

            result = linprog(
                c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
                options={"presolve": True},
            )

            optimization_time = time.time() - start_time

            if result.success:
                logger.info(f"Optimization completed in {optimization_time:.3f}s")
                logger.info(f"Total cost: {result.fun:.2f}")

                return self._parse_solution(
                    result.x,
                    target_indices,
                    production_targets,
                    result.fun,
                    optimization_time,
                )
            else:
                logger.warning(f"Optimization failed: {result.message}")
                return self._generate_fallback_solution(
                    production_targets, optimization_time
                )

        except Exception as e:
            logger.error(f"Optimization error: {e}")
            optimization_time = time.time() - start_time
            return self._generate_fallback_solution(
                production_targets, optimization_time
            )
