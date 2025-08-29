"""
DrawIO XML parser for extracting trade network data from diagram files.

This module parses DrawIO XML files to extract:
- Cities with population and production capabilities
- Production relationships between cities and resources
- Resource transformation dependencies
"""

import logging
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class CityData:
    """City data extracted from DrawIO files."""

    name: str
    poor: int
    wealthy: int
    rich: int
    x: float = 0.0
    y: float = 0.0

    @property
    def total_population(self) -> int:
        """Total population across all social classes."""
        return self.poor + self.wealthy + self.rich


@dataclass
class ResourceData:
    """Resource data extracted from DrawIO files."""

    name: str
    x: float = 0.0
    y: float = 0.0
    requirements: Dict[str, float] = None

    def __post_init__(self):
        if self.requirements is None:
            self.requirements = {}


@dataclass
class ProductionEdge:
    """Production relationship between city and resource."""

    city: str
    resource: str
    production_cost: float


@dataclass
class DistanceEdge:
    """Distance relationship between cities."""

    city_a: str
    city_b: str
    distance: float


class DrawIOParser:
    """Parser for DrawIO XML files to extract trade network data."""

    def __init__(self):
        """Initialize the parser."""
        self.cities: Dict[str, CityData] = {}
        self.resources: Dict[str, ResourceData] = {}
        self.production_edges: List[ProductionEdge] = []
        self.distance_edges: List[DistanceEdge] = []

    def parse_cities(self, file_path: str) -> Dict[str, CityData]:
        """
        Extract city data from cities.drawio file.

        Args:
            file_path: Path to cities.drawio file

        Returns:
            Dictionary mapping city names to CityData objects

        Raises:
            FileNotFoundError: If file doesn't exist
            ET.ParseError: If XML parsing fails
        """
        logger.info(f"Parsing cities from {file_path}")

        if not Path(file_path).exists():
            raise FileNotFoundError(f"Cities file not found: {file_path}")

        tree = ET.parse(file_path)
        root = tree.getroot()

        cities = {}
        city_id_to_name = {}

        # Find all city objects in the XML
        for obj in root.findall(".//object[@type='city']"):
            try:
                # Extract city attributes
                name = obj.get("label", "").strip()
                if not name:
                    logger.warning("City object without name found, skipping")
                    continue

                poor = int(obj.get("poor", 0))
                wealthy = int(obj.get("wealthy", 0))
                rich = int(obj.get("rich", 0))
                city_id = obj.get("id")

                # Extract position from mxCell geometry
                mx_cell = obj.find("mxCell")
                x, y = 0.0, 0.0
                if mx_cell is not None:
                    geometry = mx_cell.find("mxGeometry")
                    if geometry is not None:
                        x = float(geometry.get("x", 0))
                        y = float(geometry.get("y", 0))

                city_data = CityData(
                    name=name, poor=poor, wealthy=wealthy, rich=rich, x=x, y=y
                )

                cities[name] = city_data
                if city_id:
                    city_id_to_name[city_id] = name

                logger.debug(
                    f"Parsed city: {name} (population: {city_data.total_population})"
                )

            except (ValueError, TypeError) as e:
                logger.error(f"Error parsing city {obj.get('label', 'unknown')}: {e}")
                continue

        # Parse distance edges between cities
        for obj in root.findall(".//object[@distance]"):
            try:
                distance = float(obj.get("distance"))
                mx_cell = obj.find("mxCell")
                if mx_cell is not None:
                    source_id = mx_cell.get("source")
                    target_id = mx_cell.get("target")

                    if source_id in city_id_to_name and target_id in city_id_to_name:
                        source_city = city_id_to_name[source_id]
                        target_city = city_id_to_name[target_id]

                        self.distance_edges.append(
                            DistanceEdge(
                                city_a=source_city,
                                city_b=target_city,
                                distance=distance,
                            )
                        )

                        logger.debug(
                            f"Parsed distance: {source_city} -> {target_city} = {distance}"
                        )

            except (ValueError, TypeError) as e:
                logger.error(f"Error parsing distance edge: {e}")
                continue

        logger.info(
            f"Parsed {len(cities)} cities and {len(self.distance_edges)} distance edges"
        )
        self.cities = cities
        return cities

    def parse_production(self, file_path: str) -> List[ProductionEdge]:
        """
        Extract production relationships from production.drawio file.

        Args:
            file_path: Path to production.drawio file

        Returns:
            List of ProductionEdge objects

        Raises:
            FileNotFoundError: If file doesn't exist
            ET.ParseError: If XML parsing fails
        """
        logger.info(f"Parsing production relationships from {file_path}")

        if not Path(file_path).exists():
            raise FileNotFoundError(f"Production file not found: {file_path}")

        tree = ET.parse(file_path)
        root = tree.getroot()

        # Build mapping of cell IDs to entity names
        id_to_name = {}

        # Find all city and resource cells
        for cell in root.findall(".//mxCell[@value]"):
            cell_id = cell.get("id")
            value = cell.get("value", "").strip()
            if cell_id and value:
                id_to_name[cell_id] = value

        production_edges = []

        # Find all production edges (objects with production_cost attribute)
        for obj in root.findall(".//object[@production_cost]"):
            try:
                production_cost = float(obj.get("production_cost"))

                mx_cell = obj.find("mxCell")
                if mx_cell is not None:
                    source_id = mx_cell.get("source")
                    target_id = mx_cell.get("target")

                    if source_id in id_to_name and target_id in id_to_name:
                        city = id_to_name[source_id]
                        resource = id_to_name[target_id]

                        edge = ProductionEdge(
                            city=city,
                            resource=resource,
                            production_cost=production_cost,
                        )
                        production_edges.append(edge)

                        logger.debug(
                            f"Parsed production: {city} -> {resource} (cost: {production_cost})"
                        )

            except (ValueError, TypeError) as e:
                logger.error(f"Error parsing production edge: {e}")
                continue

        logger.info(f"Parsed {len(production_edges)} production relationships")
        self.production_edges = production_edges
        return production_edges

    def parse_resources(self, file_path: str) -> Dict[str, ResourceData]:
        """
        Extract resource transformation dependencies from resources.drawio file.

        Args:
            file_path: Path to resources.drawio file

        Returns:
            Dictionary mapping resource names to ResourceData objects

        Raises:
            FileNotFoundError: If file doesn't exist
            ET.ParseError: If XML parsing fails
        """
        logger.info(f"Parsing resource dependencies from {file_path}")

        if not Path(file_path).exists():
            raise FileNotFoundError(f"Resources file not found: {file_path}")

        tree = ET.parse(file_path)
        root = tree.getroot()

        # Build mapping of cell IDs to resource names and positions
        id_to_resource = {}
        resources = {}

        # Find all resource cells
        for cell in root.findall(".//mxCell[@value]"):
            cell_id = cell.get("id")
            value = cell.get("value", "").strip()
            if cell_id and value:
                id_to_resource[cell_id] = value

                # Extract position
                geometry = cell.find("mxGeometry")
                x, y = 0.0, 0.0
                if geometry is not None:
                    x = float(geometry.get("x", 0))
                    y = float(geometry.get("y", 0))

                if value not in resources:
                    resources[value] = ResourceData(name=value, x=x, y=y)

        # Find all requirement edges (objects with requires attribute)
        for obj in root.findall(".//object[@requires]"):
            try:
                requirement_amount = float(obj.get("requires"))

                mx_cell = obj.find("mxCell")
                if mx_cell is not None:
                    source_id = mx_cell.get("source")
                    target_id = mx_cell.get("target")

                    if source_id in id_to_resource and target_id in id_to_resource:
                        source_resource = id_to_resource[source_id]
                        target_resource = id_to_resource[target_id]

                        # Target resource requires source resource
                        if target_resource in resources:
                            resources[target_resource].requirements[
                                source_resource
                            ] = requirement_amount

                        logger.debug(
                            f"Parsed requirement: {target_resource} requires {requirement_amount} {source_resource}"
                        )

            except (ValueError, TypeError) as e:
                logger.error(f"Error parsing resource requirement: {e}")
                continue

        logger.info(f"Parsed {len(resources)} resources with dependencies")
        self.resources = resources
        return resources

    def parse_all(self, data_path: str) -> None:
        """
        Parse all DrawIO files in the given directory.

        Args:
            data_path: Path to directory containing DrawIO files

        Raises:
            FileNotFoundError: If required files are missing
        """
        data_dir = Path(data_path)

        # Parse each file
        cities_file = data_dir / "cities.drawio"
        production_file = data_dir / "production.drawio"
        resources_file = data_dir / "resources.drawio"

        self.parse_cities(str(cities_file))
        self.parse_production(str(production_file))
        self.parse_resources(str(resources_file))

        logger.info("Successfully parsed all DrawIO files")

    def validate_data(self) -> List[str]:
        """
        Validate parsed data for consistency.

        Returns:
            List of validation error messages
        """
        errors = []

        # Check for cities referenced in production but not in cities
        city_names = set(self.cities.keys())
        production_cities = set(edge.city for edge in self.production_edges)
        missing_cities = production_cities - city_names
        if missing_cities:
            errors.append(
                f"Cities referenced in production but not found: {missing_cities}"
            )

        # Check for resources referenced in production but not in resources
        resource_names = set(self.resources.keys())
        production_resources = set(edge.resource for edge in self.production_edges)
        missing_resources = production_resources - resource_names
        if missing_resources:
            errors.append(
                f"Resources referenced in production but not found: {missing_resources}"
            )

        # Check for circular dependencies in resource requirements
        for resource_name, resource_data in self.resources.items():
            if self._has_circular_dependency(
                resource_name, resource_data.requirements, set()
            ):
                errors.append(
                    f"Circular dependency detected for resource: {resource_name}"
                )

        return errors

    def _has_circular_dependency(
        self, resource: str, requirements: Dict[str, float], visited: set
    ) -> bool:
        """Check if a resource has circular dependencies."""
        if resource in visited:
            return True

        visited.add(resource)

        for req_resource in requirements:
            if req_resource in self.resources:
                if self._has_circular_dependency(
                    req_resource,
                    self.resources[req_resource].requirements,
                    visited.copy(),
                ):
                    return True

        return False

    def get_summary(self) -> Dict:
        """
        Get summary statistics of parsed data.

        Returns:
            Dictionary with summary statistics
        """
        return {
            "cities": len(self.cities),
            "resources": len(self.resources),
            "production_edges": len(self.production_edges),
            "distance_edges": len(self.distance_edges),
            "total_population": sum(
                city.total_population for city in self.cities.values()
            ),
            "validation_errors": len(self.validate_data()),
        }
