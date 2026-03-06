import uuid
from app.processors.document_loader import DocumentLoader
from app.processors.text_splitter import TextSplitter
from app.services.embedding_service import EmbeddingService
from app.models.document import VectorizedChunk
from app.services.vector_store import VectorStore
import logging

logger = logging.getLogger(__name__)

class IndexingPipeline:

    def __init__(self,
                 loader: DocumentLoader,
                 splitter: TextSplitter,
                 vectorizer: EmbeddingService,
                 db: VectorStore) -> None:

        self.loader = loader
        self.splitter = splitter
        self.vectorizer = vectorizer
        self.db = db

    def run(self, document_path: str, filename: str) -> str:
        logger.info(f"Starting indexing pipeline for: {document_path}")

        try:
            pages = self.loader.load_pdf(document_path)
            logger.info(f"Loaded {len(pages)} pages")

            chunks = self.splitter.split(pages)
            logger.info(f"Split into {len(chunks)} chunks")

            embeddings = self.vectorizer.embed_chunks(chunks)
            logger.info(f"Indexing complete: {len(embeddings)} vectors")

            doc_id = str(uuid.uuid4())
            self.db.add_chunks(chunks, [embedding.embedding for embedding in embeddings], doc_id=doc_id, filename=filename)
            logger.info(f"Added {len(embeddings)} vectors to {doc_id}")

            return doc_id

        except Exception as e:
            logger.error(f"Indexing pipeline failed for {document_path}: {e}")
            raise

if __name__ == '__main__':
    #doesn't work with db TODO: make new name=main test 05.03.26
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