import logging

from app.services.embedding_service import EmbeddingService
from app.services.vector_store import VectorStore
from app.models.document import ChunkContent, MetaData, VectorizedChunk

logger = logging.getLogger(__name__)


class QueryPipeline:
    def __init__(self, vectorizer: EmbeddingService, db: VectorStore) -> None:
        self.vectorizer = vectorizer
        self.db = db

    def run(self, prompt: str, top_k: int = 5) -> str:
        logger.info(f"Processing query: {prompt}")

        try:
            prompt_embedding = self.vectorizer.embed_chunk(
                ChunkContent(text=prompt, metadata=MetaData(page_number=1, source='user')))
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            raise


        try:
            relevant_chunks = self.db.search(prompt_embedding.embedding, top_k = top_k)
        except Exception as e:
            logger.error(f"Failed to query db: {e}")
            raise

        logger.info(f"Found {len(relevant_chunks)} relevant chunks")

        contents = [
            f"Text:{relevant_chunks[i]['text']} from source: {relevant_chunks[i]['source']} from page: {relevant_chunks[i]['page_number']}"
            for i in range(len(relevant_chunks))
        ]
        context = "\n\n".join(contents)

        return context