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
        self.distance_matrix, self.city_names = self._build_distance_matrix()
        self.city_to_idx = {city: idx for idx, city in enumerate(self.city_names)}
        self.resource_names = dataset.resource_names

        # Cache production capabilities
        self.production_capabilities = self._get_production_capabilities()
        self.production_costs = dataset.get_cost_matrix()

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
        Get production capabilities using trained GNN model.

        Returns:
            Production capability matrix [cities x resources]
        """
        self.model.eval()
        data = self.dataset.hetero_data.to(self.device)

        with torch.no_grad():
            # Get embeddings
            if hasattr(self.model, "forward"):
                embeddings = self.model(data)
            else:
                # Fallback for trainer wrapper
                embeddings = self.model.get_embeddings(data)

            # Get production predictions
            if isinstance(self.model, TradeNetworkGNN):
                production_pred = self.model.predict_production(
                    (
                        embeddings["city"]
                        if "city" in embeddings
                        else embeddings["cities"]
                    ),
                    (
                        embeddings["resource"]
                        if "resource" in embeddings
                        else embeddings["resources"]
                    ),
                )
            else:
                production_pred = self.model.predict_production(
                    (
                        embeddings["city"]
                        if "city" in embeddings
                        else embeddings["cities"]
                    ),
                    (
                        embeddings["resource"]
                        if "resource" in embeddings
                        else embeddings["resources"]
                    ),
                )

        return production_pred.cpu()

    def optimize_allocation(
        self,
        production_targets: Dict[str, float],
        equal_distribution: bool = True,
        transport_cost_weight: float = 1.0,
        redundancy_level: float = 1.1,
    ) -> AllocationPlan:
        """
        Optimize production allocation for given resource targets.

        Args:
            production_targets: Target quantities for each resource
            equal_distribution: Whether to enforce equal distribution
            transport_cost_weight: Weight for transportation costs in objective
            redundancy_level: Production redundancy factor (e.g., 1.1 = 10% extra)

        Returns:
            AllocationPlan with optimal allocation
        """
        import time

        start_time = time.time()

        logger.info(f"Optimizing allocation for {len(production_targets)} resources")
        logger.info(f"Targets: {production_targets}")

        # Validate inputs
        for resource in production_targets:
            if resource not in self.resource_names:
                raise ValueError(f"Unknown resource: {resource}")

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

        # Optimization variables: x[i,j] = quantity of resource j produced in city i
        # Flattened as single vector of size (n_cities * n_resources)

        # Build objective function (minimize total cost)
        c = self._build_objective_vector(target_indices, transport_cost_weight)

        # Build constraints
        A_eq, b_eq, A_ub, b_ub, bounds = self._build_constraints(
            target_indices, target_values, equal_distribution, redundancy_level
        )

        # Solve optimization problem
        try:
            result = linprog(
                c,
                A_ub=A_ub,
                b_ub=b_ub,
                A_eq=A_eq,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
            )

            if not result.success:
                logger.warning(f"Optimization failed: {result.message}")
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
                f"Optimization completed in {allocation_plan.optimization_time:.3f}s"
            )
            logger.info(f"Total cost: {allocation_plan.total_cost:.2f}")

            return allocation_plan

        except Exception as e:
            logger.error(f"Optimization error: {e}")
            return self._create_fallback_plan(
                production_targets, time.time() - start_time
            )

    def _build_objective_vector(
        self, target_indices: List[int], transport_weight: float
    ) -> np.ndarray:
        """
        Build objective vector for linear programming.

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

                c[var_idx] = production_cost + transport_cost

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
