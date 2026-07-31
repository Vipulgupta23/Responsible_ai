"""
Embedding generation utilities.

Wraps sentence-transformers to provide a consistent interface
for encoding text into dense vector representations.
"""

import logging
import numpy as np
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class EmbeddingManager:
    """
    Manages embedding generation using a sentence-transformer model.

    Provides batch and single-text encoding with consistent configuration.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding manager.

        Args:
            model_name: Name of the sentence-transformer model to use.
        """
        logger.info(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        logger.info(
            f"Model loaded. Embedding dimension: {self.embedding_dim}"
        )

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode a list of texts into embeddings.

        Args:
            texts: List of text strings to encode.
            batch_size: Number of texts to encode at once.
            show_progress: Whether to show a progress bar.

        Returns:
            NumPy array of shape (len(texts), embedding_dim).
        """
        logger.info(f"Encoding {len(texts)} texts (batch_size={batch_size})")

        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
            normalize_embeddings=True,  # L2 normalize for cosine similarity
        )

        logger.info(f"Encoding complete. Shape: {embeddings.shape}")
        return embeddings

    def encode_single(self, text: str) -> np.ndarray:
        """
        Encode a single text into an embedding.

        Args:
            text: Text string to encode.

        Returns:
            NumPy array of shape (embedding_dim,).
        """
        embedding = self.model.encode(
            [text],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return embedding[0]
