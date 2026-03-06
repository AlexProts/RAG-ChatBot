import json
import requests
from app.models.document import ChunkContent, VectorizedChunk
from config.config import JINA_API_KEY

import logging

logger = logging.getLogger(__name__)

class EmbeddingServiceError(Exception):
    pass

class EmbeddingService:

    def __init__(self, api_key=JINA_API_KEY, model: str = "jina-embeddings-v3"):
        if not api_key:
            raise EmbeddingServiceError("Jina API key is required")

        self.api_key = api_key
        self.model = model
        self.task = 'text-matching'
        self.url = 'https://api.jina.ai/v1/embeddings'
        self.headers = {'Content-Type': 'application/json',
                        'Authorization': f'Bearer {self.api_key}'}

    def embed_chunk(self, chunk: ChunkContent) -> VectorizedChunk:
        return self.embed_chunks([chunk])[0]

    def embed_chunks(self, chunks: list[ChunkContent]) -> list[VectorizedChunk]:
        if not chunks:
            logger.warning("Received empty chunks list")
            return []
        
        texts = [chunk.text for chunk in chunks]
        logger.info(f"Embedding {len(chunks)} chunks")

        try:
            response = requests.post(
                self.url,
                json={
                    'model': self.model,
                    'task': self.task,
                    'normalized': True,
                    'input': texts
                },
                headers=self.headers,
                timeout=30
            )
            response.raise_for_status()

        except requests.exceptions.Timeout:
            logger.error("Jina API request timed out")
            raise EmbeddingServiceError("Embedding API timed out")
        except requests.exceptions.HTTPError as e:
            logger.error(f"Jina API HTTP error: {e.response.status_code} {e.response.text}")
            raise EmbeddingServiceError(f"Embedding API error: {e.response.status_code}") from e
        except requests.exceptions.RequestException as e:
            logger.error(f"Jina API request failed: {e}")
            raise EmbeddingServiceError("Embedding API request failed") from e

        response_data = response.json()
        embeddings = [item['embedding'] for item in response_data['data']]

        logger.info(f"Successfully embedded {len(embeddings)} chunks")
        return [
            VectorizedChunk(chunk=chunk, embedding=embeddings[i])
            for i, chunk in enumerate(chunks)
        ]