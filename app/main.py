#app/main.py
from openai import OpenAI
import logging

from config.config import OPENROUTER_API_KEY, JINA_API_KEY, TEST_PDF_PATH
from config.logging_config import setup_logging
from pipelines.indexing_pipeline import IndexingPipeline
from pipelines.query_pipeline import QueryPipeline
from processors.text_splitter import TextSplitter
from processors.document_loader import DocumentLoader
from services.embedding_service import EmbeddingService

setup_logging()
logger = logging.getLogger(__name__)

MODEL = "z-ai/glm-4.5-air:free"
BASE_URL = "https://openrouter.ai/api/v1"
QUESTION = "О чем проект, который описывается в файле?"

embedder = EmbeddingService(api_key=JINA_API_KEY)

indexing_pipeline = IndexingPipeline(
    loader=DocumentLoader(),
    splitter=TextSplitter(chunk_size=1024, chunk_overlap=200),
    vectorizer=embedder
)

query_pipeline = QueryPipeline(vectorizer=embedder)

pdf_embeddings = indexing_pipeline.run(TEST_PDF_PATH)
context = query_pipeline.run(QUESTION, pdf_embeddings)

client = OpenAI(base_url=BASE_URL, api_key=OPENROUTER_API_KEY)

completion = client.chat.completions.create(
    model=MODEL,
    messages=[
        {
            "role": "system",
            "content": (
                "Ты - чат бот отвечающий на вопросы по содержимому pdf файла. "
                "Отвечай чётко, опираясь только на содержимое файла. Давай ссылку на источник\n\n"
                f"Релевантное к промпту содержимое PDF:\n\n{context}"
            )
        },
        {"role": "user", "content": QUESTION}
    ]
)

print(completion.choices[0].message.content)