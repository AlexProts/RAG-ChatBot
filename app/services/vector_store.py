import chromadb
import logging
from app.models.document import ChunkContent
import uuid

logger = logging.getLogger(__name__)

class VectorStoreError(Exception):
    pass

class VectorStore:

    def __init__(self, persist_directory: str = "data/chroma_db")-> None:
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        logger.info(f"VectorStore initialized at {persist_directory}")

    def add_chunks(self, chunks: list[ChunkContent], embeddings: list[list[float]], doc_id: str, filename: str)-> None:
        if not chunks or not embeddings:
            raise VectorStoreError("chunks and/or embeddings cannot be empty")
        if len(chunks) != len(embeddings):
            raise VectorStoreError(f"chunks have length {len(chunks)}, embeddings have length {len(embeddings)}"
                                   "chunks and embeddings must have same length")
        try:
            self.collection.add(
                ids=[f"{doc_id}_chunk_{i}" for i in range(len(chunks))],
                embeddings=embeddings,
                documents=[chunk.text for chunk in chunks],
                metadatas=[
                    {
                        "source": chunk.metadata.source,
                        "page_number": chunk.metadata.page_number,
                        "doc_id": doc_id,
                        "filename":filename,
                    } for chunk in chunks]
            )
            logger.info(f"Added {len(chunks)} chunks for doc_id: {doc_id}")

        except Exception as e:
            logger.error(f"Failed to add chunks for doc_id: {doc_id}, error: {e}")
            raise VectorStoreError(f"Failed to add chunks") from e


    def search(self, query_embedding: list[float], top_k: int = 5)-> list[dict[str, str | int | float]]:
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            return [
                {
                    "text": results["documents"][0][i],
                    "source": results["metadatas"][0][i]["source"],
                    "page_number": results["metadatas"][0][i]["page_number"],
                    "score": 1 - results["distances"][0][i]  #similarity = 1 - cosine distances
                }
                for i in range(len(results["documents"][0]))
            ]
        except Exception as e:
            logger.error(f"Search failed with error: {e}")
            raise VectorStoreError(f"Search failed") from e

    def delete_document(self, filename: str)-> None:
        try:
            self.collection.delete(where={"filename": filename})
            logger.info(f"Deleted document {filename}")
        except Exception as e:
            logger.error(f"Delete document failed with error: {e}")
            raise VectorStoreError(f"Failed to delete document {filename}") from e


    def list_documents(self) -> list[str]:
        try:
            results = self.collection.get(include=["metadatas"])
            filename = list({m["filename"] for m in results["metadatas"]})
            return filename
        except Exception as e:
            logger.error(f"List documents failed with error: {e}")
            raise VectorStoreError(f"List documents failed") from e

    def document_exists(self, filename: str) -> bool:
        try:
            result = self.collection.get(where={"filename": filename})
            return len(result["ids"]) > 0
        except Exception as e:
            logger.error(f"document_exists failed: {e}")
            raise VectorStoreError("Failed to check document existence") from e

