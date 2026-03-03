import json
import requests
from app.models.document import ChunkContent, VectorizedChunk
from config import JINA_API_KEY

class EmbeddingService:

    def __init__(self, api_key=JINA_API_KEY, model: str = "jina-embeddings-v3"):
        self.api_key = api_key
        self.model = model
        self.task = 'text-matching'
        self.url = 'https://api.jina.ai/v1/embeddings'
        self.headers = {'Content-Type': 'application/json',
                        'Authorization': f'Bearer {self.api_key}'}

    def embed_chunk(self, chunk: ChunkContent) -> VectorizedChunk:
        return self.embed_chunks([chunk])[0]

    def embed_chunks(self, chunks: list[ChunkContent]) -> list[VectorizedChunk]:
        texts  = [chunk.text for chunk in chunks]
        output = []

        data = {
            'model': self.model,
            'task': self.task,
            'normalized': True,
            'input': texts
        }
        response = requests.post(self.url, data=json.dumps(data), headers=self.headers)
        response_data = response.json()
        embeddings = [item['embedding'] for item in response_data['data']]

        for i, chunk in enumerate(chunks):
            output.append(VectorizedChunk(chunk=chunk, embedding=embeddings[i]))
        return output