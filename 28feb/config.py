"""
Configuration settings for the Semantic Taxonomy Document Tagging & Retrieval System.
"""

import os
import logging

# ============================================================================
# Directory Paths
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "Data")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
TAXONOMY_PATH = os.path.join(BASE_DIR, "taxonomy.json")

# ============================================================================
# Embedding Model
# ============================================================================
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# ============================================================================
# Text Chunking Parameters
# ============================================================================
CHUNK_MIN_TOKENS = 500
CHUNK_MAX_TOKENS = 800

# ============================================================================
# Tagging Parameters
# ============================================================================
TOP_K_TAGS = 3  # Number of taxonomy tags to assign per chunk

# ============================================================================
# ChromaDB Settings
# ============================================================================
COLLECTION_NAME = "research_papers"
QUERY_TOP_K = 5  # Number of results to return per query

# ============================================================================
# Logging Configuration
# ============================================================================
LOG_LEVEL = logging.INFO
LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)-25s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def setup_logging():
    """Configure logging for the entire application."""
    logging.basicConfig(
        level=LOG_LEVEL,
        format=LOG_FORMAT,
        datefmt=LOG_DATE_FORMAT,
    )
    # Suppress overly verbose third-party loggers
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
