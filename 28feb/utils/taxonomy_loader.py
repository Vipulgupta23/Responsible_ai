"""
Taxonomy loading and flattening utilities.

Loads the structured taxonomy from JSON and provides
a flat list of all tag labels for embedding.
"""

import json
import logging

logger = logging.getLogger(__name__)


def load_taxonomy(taxonomy_path: str) -> dict:
    """
    Load the taxonomy from a JSON file.

    Args:
        taxonomy_path: Path to the taxonomy.json file.

    Returns:
        Dictionary with category names as keys and lists of tags as values.

    Raises:
        FileNotFoundError: If the taxonomy file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    logger.info(f"Loading taxonomy from: {taxonomy_path}")

    with open(taxonomy_path, "r", encoding="utf-8") as f:
        taxonomy = json.load(f)

    total_tags = sum(len(tags) for tags in taxonomy.values())
    logger.info(
        f"Loaded taxonomy with {len(taxonomy)} categories "
        f"and {total_tags} total tags"
    )

    for category, tags in taxonomy.items():
        logger.debug(f"  {category}: {len(tags)} tags")

    return taxonomy


def flatten_tags(taxonomy: dict) -> list[str]:
    """
    Flatten all taxonomy tags into a single list.

    Args:
        taxonomy: Dictionary of category -> list of tag strings.

    Returns:
        Flat list of all tag strings across all categories.
    """
    flat_tags = []
    for category, tags in taxonomy.items():
        flat_tags.extend(tags)

    logger.info(f"Flattened taxonomy: {len(flat_tags)} unique tags")
    return flat_tags


def get_tag_category_map(taxonomy: dict) -> dict[str, str]:
    """
    Create a reverse mapping from tag -> category.

    Useful for displaying which category a tag belongs to in results.

    Args:
        taxonomy: Dictionary of category -> list of tag strings.

    Returns:
        Dictionary mapping each tag string to its parent category.
    """
    tag_map = {}
    for category, tags in taxonomy.items():
        for tag in tags:
            tag_map[tag] = category

    return tag_map
