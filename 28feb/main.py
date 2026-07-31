"""
Main pipeline for the Semantic Taxonomy Document Tagging & Retrieval System.

Orchestrates the full workflow:
    1. Load and flatten taxonomy → generate tag embeddings
    2. Extract text from all PDFs
    3. Clean and chunk text
    4. Generate chunk embeddings → assign taxonomy tags
    5. Store everything in ChromaDB

Usage:
    python main.py
"""

import sys
import time
import logging

from config import (
    DATA_DIR,
    CHROMA_DIR,
    TAXONOMY_PATH,
    EMBEDDING_MODEL_NAME,
    CHUNK_MIN_TOKENS,
    CHUNK_MAX_TOKENS,
    TOP_K_TAGS,
    COLLECTION_NAME,
    setup_logging,
)
from utils.pdf_extractor import extract_all_pdfs
from utils.text_processor import clean_text, split_into_chunks
from utils.taxonomy_loader import load_taxonomy, flatten_tags, get_tag_category_map
from utils.embeddings import EmbeddingManager
from utils.tagger import TaxonomyTagger
from utils.chroma_store import ChromaStore

logger = logging.getLogger(__name__)


def run_pipeline():
    """Execute the full document tagging and storage pipeline."""

    start_time = time.time()
    logger.info("=" * 70)
    logger.info("SEMANTIC TAXONOMY DOCUMENT TAGGING & RETRIEVAL SYSTEM")
    logger.info("=" * 70)

    # ------------------------------------------------------------------
    # STEP 1: Load taxonomy and prepare tag embeddings
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 50)
    logger.info("STEP 1: Loading taxonomy and generating tag embeddings")
    logger.info("=" * 50)

    taxonomy = load_taxonomy(TAXONOMY_PATH)
    all_tags = flatten_tags(taxonomy)
    tag_category_map = get_tag_category_map(taxonomy)

    logger.info(f"Taxonomy categories: {list(taxonomy.keys())}")
    logger.info(f"Total tags: {len(all_tags)}")

    # Initialize embedding model
    embedding_manager = EmbeddingManager(model_name=EMBEDDING_MODEL_NAME)

    # Generate embeddings for all taxonomy tags
    logger.info("Generating embeddings for taxonomy tags...")
    tag_embeddings = embedding_manager.encode_texts(
        all_tags, show_progress=False
    )
    logger.info(f"Tag embeddings shape: {tag_embeddings.shape}")

    # Initialize tagger
    tagger = TaxonomyTagger(
        tag_labels=all_tags,
        tag_embeddings=tag_embeddings,
        tag_category_map=tag_category_map,
    )

    # ------------------------------------------------------------------
    # STEP 2: Extract text from PDFs
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 50)
    logger.info("STEP 2: Extracting text from PDFs")
    logger.info("=" * 50)

    documents = extract_all_pdfs(DATA_DIR)

    if not documents:
        logger.error("No documents were successfully extracted. Exiting.")
        sys.exit(1)

    logger.info(f"Successfully extracted {len(documents)} documents")

    # ------------------------------------------------------------------
    # STEP 3: Clean, chunk, embed, and tag
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 50)
    logger.info("STEP 3: Processing documents → chunks → tags")
    logger.info("=" * 50)

    all_chunk_ids = []
    all_chunk_texts = []
    all_chunk_embeddings = []
    all_chunk_metadatas = []

    total_chunks = 0

    for doc in documents:
        doc_id = doc["document_id"]
        filename = doc["filename"]
        raw_text = doc["text"]

        # Clean text
        cleaned = clean_text(raw_text)
        if not cleaned:
            logger.warning(f"No text after cleaning for {filename}, skipping.")
            continue

        # Split into chunks
        chunks = split_into_chunks(
            cleaned,
            min_tokens=CHUNK_MIN_TOKENS,
            max_tokens=CHUNK_MAX_TOKENS,
        )

        if not chunks:
            logger.warning(f"No chunks generated for {filename}, skipping.")
            continue

        logger.info(
            f"  {doc_id} ({filename}): {len(chunks)} chunks"
        )

        # Generate embeddings for all chunks of this document
        chunk_embeddings = embedding_manager.encode_texts(
            chunks, show_progress=False
        )

        # Tag chunks using batch processing
        chunk_tags_list = tagger.tag_chunks_batch(
            chunk_embeddings, top_k=TOP_K_TAGS
        )

        # Prepare data for ChromaDB storage
        for chunk_idx, (chunk_text, chunk_emb, chunk_tags) in enumerate(
            zip(chunks, chunk_embeddings, chunk_tags_list)
        ):
            chunk_id = f"{doc_id}_chunk_{chunk_idx:04d}"

            # Format tags as a string for ChromaDB metadata
            tag_strings = [
                f"{t['tag']} ({t['category']}, {t['similarity']:.3f})"
                for t in chunk_tags
            ]
            assigned_tags_str = " | ".join(tag_strings)
            # Also store just tag names for cleaner filtering
            tag_names = [t["tag"] for t in chunk_tags]

            all_chunk_ids.append(chunk_id)
            all_chunk_texts.append(chunk_text)
            all_chunk_embeddings.append(chunk_emb.tolist())
            all_chunk_metadatas.append({
                "document_id": doc_id,
                "filename": filename,
                "chunk_index": chunk_idx,
                "assigned_tags": assigned_tags_str,
                "tag_names": ", ".join(tag_names),
                "num_tokens": len(chunk_text.split()),
            })

            total_chunks += 1

    logger.info(f"\nTotal chunks prepared: {total_chunks}")

    # ------------------------------------------------------------------
    # STEP 4: Store in ChromaDB
    # ------------------------------------------------------------------
    logger.info("\n" + "=" * 50)
    logger.info("STEP 4: Storing chunks in ChromaDB")
    logger.info("=" * 50)

    store = ChromaStore(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
    )

    store.add_chunks(
        chunk_ids=all_chunk_ids,
        chunk_texts=all_chunk_texts,
        chunk_embeddings=all_chunk_embeddings,
        chunk_metadatas=all_chunk_metadatas,
    )

    # Print summary statistics
    stats = store.get_collection_stats()
    elapsed = time.time() - start_time

    logger.info("\n" + "=" * 70)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 70)
    logger.info(f"  Documents processed:  {len(documents)}")
    logger.info(f"  Total chunks stored:  {stats['total_chunks']}")
    logger.info(f"  Taxonomy tags used:   {len(all_tags)}")
    logger.info(f"  Tags per chunk:       {TOP_K_TAGS}")
    logger.info(f"  ChromaDB location:    {CHROMA_DIR}")
    logger.info(f"  Time elapsed:         {elapsed:.1f}s")
    logger.info("=" * 70)


if __name__ == "__main__":
    setup_logging()
    try:
        run_pipeline()
    except KeyboardInterrupt:
        logger.info("\nPipeline interrupted by user.")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=True)
        sys.exit(1)
