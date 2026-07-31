"""
Taxonomy-based tagging using cosine similarity.

Computes cosine similarity between document chunk embeddings
and pre-computed taxonomy tag embeddings to assign relevant tags.
"""

import logging
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger(__name__)


class TaxonomyTagger:
    """
    Assigns taxonomy tags to document chunks based on embedding similarity.

    Pre-computes tag embeddings once for efficient batch tagging.
    """

    def __init__(
        self,
        tag_labels: list[str],
        tag_embeddings: np.ndarray,
        tag_category_map: dict[str, str] | None = None,
    ):
        """
        Initialize the tagger with pre-computed tag embeddings.

        Args:
            tag_labels: List of taxonomy tag strings (same order as embeddings).
            tag_embeddings: NumPy array of shape (num_tags, embedding_dim).
            tag_category_map: Optional mapping from tag -> category name.
        """
        self.tag_labels = tag_labels
        self.tag_embeddings = tag_embeddings
        self.tag_category_map = tag_category_map or {}

        logger.info(
            f"TaxonomyTagger initialized with {len(tag_labels)} tags, "
            f"embedding shape: {tag_embeddings.shape}"
        )

    def tag_chunk(
        self,
        chunk_embedding: np.ndarray,
        top_k: int = 3,
    ) -> list[dict]:
        """
        Assign top-K taxonomy tags to a single chunk.

        Args:
            chunk_embedding: Embedding vector for the chunk (1D array).
            top_k: Number of top tags to assign.

        Returns:
            List of dicts with keys: 'tag', 'category', 'similarity'.
            Sorted by similarity (descending).
        """
        # Reshape to 2D for sklearn
        chunk_emb_2d = chunk_embedding.reshape(1, -1)

        # Compute cosine similarity against all tags
        similarities = cosine_similarity(chunk_emb_2d, self.tag_embeddings)[0]

        # Get top-K indices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            tag = self.tag_labels[idx]
            results.append({
                "tag": tag,
                "category": self.tag_category_map.get(tag, "Unknown"),
                "similarity": float(similarities[idx]),
            })

        return results

    def tag_chunks_batch(
        self,
        chunk_embeddings: np.ndarray,
        top_k: int = 3,
    ) -> list[list[dict]]:
        """
        Assign top-K taxonomy tags to multiple chunks at once.

        More efficient than calling tag_chunk repeatedly.

        Args:
            chunk_embeddings: NumPy array of shape (num_chunks, embedding_dim).
            top_k: Number of top tags to assign per chunk.

        Returns:
            List of lists, one per chunk, each containing top-K tag dicts.
        """
        logger.info(
            f"Batch tagging {len(chunk_embeddings)} chunks "
            f"(top_k={top_k})"
        )

        # Compute all similarities at once: (num_chunks, num_tags)
        all_similarities = cosine_similarity(
            chunk_embeddings, self.tag_embeddings
        )

        all_results = []
        for i, similarities in enumerate(all_similarities):
            top_indices = np.argsort(similarities)[::-1][:top_k]
            chunk_tags = []
            for idx in top_indices:
                tag = self.tag_labels[idx]
                chunk_tags.append({
                    "tag": tag,
                    "category": self.tag_category_map.get(tag, "Unknown"),
                    "similarity": float(similarities[idx]),
                })
            all_results.append(chunk_tags)

        logger.info(f"Batch tagging complete for {len(all_results)} chunks")
        return all_results
