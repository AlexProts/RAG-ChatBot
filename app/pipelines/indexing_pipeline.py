from app.processors.document_loader import DocumentLoader
from app.processors.text_splitter import TextSplitter
from app.services.embedding_service import EmbeddingService
from app.models.document import VectorizedChunk
import logging

logger = logging.getLogger(__name__)

class IndexingPipeline:

    def __init__(self,
                 loader: DocumentLoader,
                 splitter: TextSplitter,
                 vectorizer: EmbeddingService) -> None:

        self.loader = loader
        self.splitter = splitter
        self.vectorizer = vectorizer

    def run(self, document_path: str) -> list[VectorizedChunk]:
        logger.info(f"Starting indexing pipeline for: {document_path}")

        try:
            pages = self.loader.load_pdf(document_path)
            logger.info(f"Loaded {len(pages)} pages")

            chunks = self.splitter.split(pages)
            logger.info(f"Split into {len(chunks)} chunks")

            embeddings = self.vectorizer.embed_chunks(chunks)
            logger.info(f"Indexing complete: {len(embeddings)} vectors")

            return embeddings

        except Exception as e:
            logger.error(f"Indexing pipeline failed for {document_path}: {e}")
            raise

if __name__ == '__main__':
    from config.logging_config import setup_logging
    setup_logging()

    from config.config import TEST_PDF_PATH

    pipeline = IndexingPipeline(
        loader=DocumentLoader(),
        splitter=TextSplitter(chunk_size=512, chunk_overlap=104),
        vectorizer=EmbeddingService()
    )

    results = pipeline.run(TEST_PDF_PATH)

    print(f'Total vectorized chunks: {len(results)}')
    print('---')
    print(f'First chunk text: {results[0].chunk.text[:100]}')
    print(f'First chunk page: {results[0].chunk.metadata.page_number}')
    print(f'First chunk source: {results[0].chunk.metadata.source}')
    print(f'Embedding size: {len(results[0].embedding)}')