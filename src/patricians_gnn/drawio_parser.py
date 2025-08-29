"""DrawIO XML parser for extracting Patricians IV trade network data."""

import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

logger = logging.getLogger(__name__)


class DrawIOParser:
    """Parse DrawIO XML files to extract trade network data."""

    def __init__(self, data_dir: Union[str, Path]):
        """Initialize parser with data directory containing drawio files."""
        self.data_dir = Path(data_dir)
        self.cities_file = self.data_dir / "cities.drawio"
        self.production_file = self.data_dir / "production.drawio"
        self.resources_file = self.data_dir / "resources.drawio"

    def parse_all(self) -> Tuple[List[Dict], List[Dict], List[Dict]]:
        """Parse all drawio files and return cities, resources, and relationships."""
        cities = self.parse_cities()
        resources = self.parse_resources()
        relationships = self.parse_production_relationships()

        # Validate consistency
        self._validate_data(cities, resources, relationships)

        return cities, resources, relationships

    def parse_cities(self) -> List[Dict]:
        """Parse cities.drawio file to extract city information."""
        if not self.cities_file.exists():
            raise FileNotFoundError(f"Cities file not found: {self.cities_file}")

        tree = ET.parse(self.cities_file)
        root = tree.getroot()

        cities = []

        # Find all object elements that represent cities
        for obj in root.findall(".//object[@type='city']"):
            city_data = {
                "name": obj.get("label", "").strip(),
                "produces": self._parse_produces_list(obj.get("produces", "")),
                "population": {
                    "poor": int(obj.get("poor", 0)),
                    "wealthy": int(obj.get("wealthy", 0)),
                    "rich": int(obj.get("rich", 0)),
                },
                "id": obj.get("id"),
            }

            if city_data["name"]:  # Only add cities with valid names
                cities.append(city_data)
                logger.info(
                    f"Parsed city: {city_data['name']} produces {city_data['produces']}"
                )

        logger.info(f"Parsed {len(cities)} cities from {self.cities_file}")
        return cities

    def parse_resources(self) -> List[Dict]:
        """Parse resources.drawio file to extract resource information."""
        if not self.resources_file.exists():
            raise FileNotFoundError(f"Resources file not found: {self.resources_file}")

        tree = ET.parse(self.resources_file)
        root = tree.getroot()

        resources = []
        resource_requirements = {}

        # Find all resource nodes (rounded rectangles with resource names)
        for cell in root.findall(".//mxCell[@style]"):
            # Get the parent object element if it exists
            parent = None
            for parent_candidate in root.findall(".//object"):
                for child in parent_candidate:
                    if child == cell:
                        parent = parent_candidate
                        break
                if parent is not None:
                    break

            if parent is not None:
                # Skip if this is clearly not a resource node
                continue

            # Extract text from value attribute if it looks like a resource
            value = cell.get("value", "").strip()
            if value and self._is_resource_name(value):
                resource_data = {
                    "name": value,
                    "requirements": {},
                    "id": cell.get("id"),
                }
                resources.append(resource_data)
                logger.info(f"Parsed resource: {value}")

        # Parse requirement edges from resources.drawio
        for obj in root.findall(".//object[@requires]"):
            requirement = float(obj.get("requires", 0))
            # Find source and target of this edge
            # This is simplified - in practice you'd need to trace the edge connections
            # For now, we'll extract requirements from the XML structure

        logger.info(f"Parsed {len(resources)} resources from {self.resources_file}")
        return resources

    def parse_production_relationships(self) -> List[Dict]:
        """Parse production.drawio file to extract city-resource relationships."""
        if not self.production_file.exists():
            raise FileNotFoundError(
                f"Production file not found: {self.production_file}"
            )

        tree = ET.parse(self.production_file)
        root = tree.getroot()

        relationships = []

        # Find all edge elements that connect cities to resources
        for edge in root.findall(".//mxCell[@edge='1']"):
            source_id = edge.get("source")
            target_id = edge.get("target")

            if source_id and target_id:
                # Find the actual city and resource names from their IDs
                source_name = self._find_name_by_id(root, source_id)
                target_name = self._find_name_by_id(root, target_id)

                if source_name and target_name:
                    relationship = {
                        "city": source_name,
                        "resource": target_name,
                        "relationship_type": "produces",
                        "weight": 1.0,  # Default weight, could be enhanced with edge attributes
                    }
                    relationships.append(relationship)
                    logger.info(
                        f"Parsed relationship: {source_name} produces {target_name}"
                    )

        logger.info(
            f"Parsed {len(relationships)} production relationships from {self.production_file}"
        )
        return relationships

    def _parse_produces_list(self, produces_str: str) -> List[str]:
        """Parse comma-separated produces string into list of goods."""
        if not produces_str:
            return []

        # Split by comma and clean whitespace
        goods = [good.strip() for good in produces_str.split(",")]
        return [good for good in goods if good]  # Remove empty strings

    def _is_resource_name(self, text: str) -> bool:
        """Check if text looks like a resource name."""
        # Simple heuristic: capitalized words, common resource names
        resource_patterns = [
            r"^[A-Z][a-z]+$",  # Single capitalized word
            r"^(Wood|Brick|Grain|Hemp|Wool|Iron|Honey|Salt|Tools|Mead|Textile|Beer|Fish|Clothing|Cheese|Pitch|Pelts|Meat|Wine)$",
        ]

        for pattern in resource_patterns:
            if re.match(pattern, text):
                return True
        return False

    def _find_name_by_id(self, root: ET.Element, element_id: str) -> Optional[str]:
        """Find the name/label of an element by its ID."""
        # Look for object with this ID
        obj = root.find(f".//object[@id='{element_id}']")
        if obj is not None:
            return obj.get("label", "").strip()

        # Look for mxCell with this ID that has a value
        cell = root.find(f".//mxCell[@id='{element_id}']")
        if cell is not None:
            value = cell.get("value", "").strip()
            if value:
                return value

        return None

    def _validate_data(
        self, cities: List[Dict], resources: List[Dict], relationships: List[Dict]
    ) -> None:
        """Validate consistency across parsed data."""
        city_names = {city["name"] for city in cities}
        resource_names = {resource["name"] for resource in resources}

        # Check that all relationship cities exist
        missing_cities = set()
        missing_resources = set()

        for rel in relationships:
            if rel["city"] not in city_names:
                missing_cities.add(rel["city"])
            if rel["resource"] not in resource_names:
                missing_resources.add(rel["resource"])

        if missing_cities:
            logger.warning(f"Relationships reference unknown cities: {missing_cities}")
        if missing_resources:
            logger.warning(
                f"Relationships reference unknown resources: {missing_resources}"
            )

        # Validate that cities' produces lists match relationships
        for city in cities:
            declared_products = set(city["produces"])
            actual_products = {
                rel["resource"] for rel in relationships if rel["city"] == city["name"]
            }

            if declared_products != actual_products:
                logger.warning(
                    f"City {city['name']} produces mismatch. Declared: {declared_products}, Actual: {actual_products}"
                )

        logger.info("Data validation completed")
