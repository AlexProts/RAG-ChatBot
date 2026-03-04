from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
import logging

from app.services.embedding_service import EmbeddingService
from app.models.document import ChunkContent, MetaData, VectorizedChunk

logger = logging.getLogger(__name__)


class QueryPipeline:
    def __init__(self, vectorizer: EmbeddingService) -> None:
        self.vectorizer = vectorizer

    def run(self, prompt: str, pdf_embeddings: list[VectorizedChunk]) -> str:
        logger.info(f"Processing query: {prompt}")

        try:
            prompt_embedding = self.vectorizer.embed_chunk(
                ChunkContent(text=prompt, metadata=MetaData(page_number=1, source='user')))
        except Exception as e:
            logger.error(f"Failed to embed query: {e}")
            raise

        if not pdf_embeddings:
            logger.warning("No embeddings provided")
            raise ValueError("pdf_embeddings is empty")

        try:
            cosine_similarities = []
            for i, chunk in enumerate(pdf_embeddings):
                score = cosine_similarity(
                    np.array(prompt_embedding.embedding).reshape(1, -1),
                    np.array(chunk.embedding).reshape(1, -1)
                )[0][0]
                cosine_similarities.append((score, i))
        except Exception as e:
            logger.error(f"Failed to compute cosine similarity: {e}")
            raise

        cosine_similarities = sorted(cosine_similarities, key=lambda s: s[0], reverse=True)
        chunks_idxes: list[int] = [i[1] for i in cosine_similarities[:5]]
        chunks = [pdf_embeddings[i].chunk for i in chunks_idxes]

        logger.info(f"Found {len(chunks)} relevant chunks")

        contents = [
            f"Text:{chunk.chunk.text} from source: {chunk.chunk.metadata.source} from page: {chunk.chunk.metadata.page_number}"
            for chunk in chunks
        ]
        context = "\n\n".join(contents)

        return context