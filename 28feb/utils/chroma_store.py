"""
ChromaDB storage and retrieval utilities.

Handles persistent storage of document chunks with metadata
and semantic similarity-based retrieval.
"""

import logging
import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


class ChromaStore:
    """
    Manages ChromaDB storage for document chunks.

    Uses persistent storage so the database survives across sessions.
    """

    def __init__(
        self,
        persist_directory: str,
        collection_name: str = "research_papers",
    ):
        """
        Initialize the ChromaDB client and collection.

        Args:
            persist_directory: Directory for persistent ChromaDB storage.
            collection_name: Name of the collection to use.
        """
        logger.info(f"Initializing ChromaDB at: {persist_directory}")

        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        logger.info(
            f"Collection '{collection_name}' ready. "
            f"Existing items: {self.collection.count()}"
        )

    def add_chunks(
        self,
        chunk_ids: list[str],
        chunk_texts: list[str],
        chunk_embeddings: list[list[float]],
        chunk_metadatas: list[dict],
        batch_size: int = 100,
    ) -> None:
        """
        Add document chunks to the ChromaDB collection.

        Args:
            chunk_ids: Unique IDs for each chunk.
            chunk_texts: Text content of each chunk.
            chunk_embeddings: Embedding vectors for each chunk.
            chunk_metadatas: Metadata dicts for each chunk.
            batch_size: Number of chunks to upsert at a time.
        """
        total = len(chunk_ids)
        logger.info(f"Storing {total} chunks in ChromaDB")

        for i in range(0, total, batch_size):
            end = min(i + batch_size, total)
            self.collection.upsert(
                ids=chunk_ids[i:end],
                documents=chunk_texts[i:end],
                embeddings=chunk_embeddings[i:end],
                metadatas=chunk_metadatas[i:end],
            )
            logger.debug(f"  Upserted batch {i}-{end} of {total}")

        logger.info(
            f"Storage complete. Total items in collection: "
            f"{self.collection.count()}"
        )

    def query(
        self,
        query_embedding: list[float],
        n_results: int = 5,
    ) -> list[dict]:
        """
        Query the collection with an embedding vector.

        Args:
            query_embedding: Embedding vector for the query.
            n_results: Number of results to return.

        Returns:
            List of result dicts with keys:
                - chunk_id
                - document_id
                - filename
                - assigned_tags
                - similarity_score
                - text_preview (first 300 chars)
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        formatted_results = []
        if results and results["ids"] and results["ids"][0]:
            for i, chunk_id in enumerate(results["ids"][0]):
                metadata = results["metadatas"][0][i]
                distance = results["distances"][0][i]
                document = results["documents"][0][i]

                # ChromaDB returns cosine distance; convert to similarity
                similarity_score = 1.0 - distance

                formatted_results.append({
                    "chunk_id": chunk_id,
                    "document_id": metadata.get("document_id", "unknown"),
                    "filename": metadata.get("filename", "unknown"),
                    "assigned_tags": metadata.get("assigned_tags", ""),
                    "similarity_score": round(similarity_score, 4),
                    "text_preview": document[:300] + "..." if len(document) > 300 else document,
                })

        return formatted_results

    def get_collection_stats(self) -> dict:
        """
        Get statistics about the current collection.

        Returns:
            Dict with collection metadata and counts.
        """
        count = self.collection.count()
        return {
            "collection_name": self.collection.name,
            "total_chunks": count,
        }
