"""
Query interface for the Semantic Taxonomy Document Tagging & Retrieval System.

Provides a function to query the ChromaDB collection with natural language
questions and retrieve the most relevant document chunks along with their
taxonomy tags and similarity scores.

Usage:
    python query.py
"""

import logging

from config import (
    CHROMA_DIR,
    EMBEDDING_MODEL_NAME,
    COLLECTION_NAME,
    QUERY_TOP_K,
    setup_logging,
)
from utils.embeddings import EmbeddingManager
from utils.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


def query_system(
    question: str,
    embedding_manager: EmbeddingManager,
    store: ChromaStore,
    top_k: int = QUERY_TOP_K,
) -> list[dict]:
    """
    Query the document tagging system with a natural language question.

    Args:
        question: The search query / research question.
        embedding_manager: Initialized EmbeddingManager instance.
        store: Initialized ChromaStore instance.
        top_k: Number of results to return.

    Returns:
        List of result dicts containing:
            - document_id
            - filename
            - similarity_score
            - assigned_tags
            - text_preview
    """
    logger.info(f"Query: {question[:80]}...")

    # Generate query embedding
    query_embedding = embedding_manager.encode_single(question)

    # Retrieve top-K chunks
    results = store.query(
        query_embedding=query_embedding.tolist(),
        n_results=top_k,
    )

    return results


def print_results(question: str, results: list[dict], query_num: int = 1):
    """Pretty-print query results to the console."""
    print(f"\n{'=' * 80}")
    print(f"  QUERY {query_num}: {question}")
    print(f"{'=' * 80}")

    if not results:
        print("  No results found.\n")
        return

    for i, r in enumerate(results, start=1):
        print(f"\n  --- Result {i} ---")
        print(f"  Document ID:      {r['document_id']}")
        print(f"  Filename:         {r['filename']}")
        print(f"  Similarity Score: {r['similarity_score']}")
        print(f"  Assigned Tags:    {r['assigned_tags']}")
        print(f"  Text Preview:     {r['text_preview'][:200]}...")

    print()


# ============================================================================
# Example queries (NSCLC biomarker discovery research questions)
# ============================================================================
EXAMPLE_QUERIES = [
    "What artificial intelligence techniques have been applied to biomarker discovery in Non-Small Cell Lung Carcinoma?",
    "Which machine learning models have been used to identify diagnostic biomarkers in NSCLC?",
    "How has deep learning been used to discover prognostic biomarkers in NSCLC patients?",
    "What studies describe AI-driven radiomic biomarker discovery for NSCLC using CT imaging?",
    "How has AI been used to predict treatment response biomarkers in NSCLC immunotherapy?",
    "Which genomic biomarkers in NSCLC have been identified using machine learning approaches?",
    "How has multi-omics data integration with artificial intelligence contributed to biomarker discovery in NSCLC?",
    "What role do convolutional neural networks play in histopathology-based biomarker discovery for NSCLC?",
    "How are explainable AI methods applied in validating biomarker discovery models for NSCLC?",
    "What validation strategies are reported for AI-discovered biomarkers in NSCLC (e.g., external cohort validation, cross-validation)?",
]


def main():
    """Run all example queries and display results."""

    print("\n" + "=" * 80)
    print("  SEMANTIC TAXONOMY DOCUMENT RETRIEVAL SYSTEM — QUERY MODE")
    print("=" * 80)

    # Initialize components
    logger.info("Loading embedding model...")
    embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL_NAME)

    logger.info("Connecting to ChromaDB...")
    store = ChromaStore(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    stats = store.get_collection_stats()
    print(f"\n  Collection: {stats['collection_name']}")
    print(f"  Total chunks indexed: {stats['total_chunks']}")
    print(f"  Retrieving top {QUERY_TOP_K} results per query")

    if stats["total_chunks"] == 0:
        print("\n  ⚠ No chunks found in the database!")
        print("  Run 'python main.py' first to process and index documents.")
        return

    # Run all example queries
    for q_num, question in enumerate(EXAMPLE_QUERIES, start=1):
        results = query_system(
            question=question,
            embedding_manager=embedding_manager,
            store=store,
        )
        print_results(question, results, query_num=q_num)

    print("=" * 80)
    print("  All queries complete.")
    print("=" * 80)


if __name__ == "__main__":
    setup_logging()
    main()
