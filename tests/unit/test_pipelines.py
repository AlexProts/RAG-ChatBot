import pytest
from unittest.mock import MagicMock, patch
from app.pipelines.indexing_pipeline import IndexingPipeline
from app.pipelines.query_pipeline import QueryPipeline
from app.models.document import PageContent, ChunkContent, MetaData, VectorizedChunk


def make_page(text: str = "hello world", page: int = 1) -> PageContent:
    return PageContent(text=text, metadata=MetaData(page_number=page, source="test.pdf"))


def make_chunk(text: str = "chunk text", page: int = 1) -> ChunkContent:
    return ChunkContent(text=text, metadata=MetaData(page_number=page, source="test.pdf"))


def make_vectorized(chunk: ChunkContent = None) -> VectorizedChunk:
    chunk = chunk or make_chunk()
    return VectorizedChunk(chunk=chunk, embedding=[0.1, 0.2, 0.3])


# ──────────────────────────────────────────────
# IndexingPipeline
# ──────────────────────────────────────────────

@pytest.fixture
def indexing_deps():
    loader = MagicMock()
    splitter = MagicMock()
    vectorizer = MagicMock()
    db = MagicMock()
    return loader, splitter, vectorizer, db


class TestIndexingPipeline:
    def test_run_returns_string_doc_id(self, indexing_deps):
        loader, splitter, vectorizer, db = indexing_deps
        loader.load_pdf.return_value = [make_page()]
        splitter.split.return_value = [make_chunk()]
        vectorizer.embed_chunks.return_value = [make_vectorized()]

        pipeline = IndexingPipeline(loader, splitter, vectorizer, db)
        result = pipeline.run("test.pdf", filename="test.pdf")

        assert isinstance(result, str)
        assert len(result) > 0

    def test_run_calls_all_steps(self, indexing_deps):
        loader, splitter, vectorizer, db = indexing_deps
        chunks = [make_chunk()]
        vectorized = [make_vectorized(chunks[0])]

        loader.load_pdf.return_value = [make_page()]
        splitter.split.return_value = chunks
        vectorizer.embed_chunks.return_value = vectorized

        pipeline = IndexingPipeline(loader, splitter, vectorizer, db)
        pipeline.run("test.pdf", filename="test.pdf")

        loader.load_pdf.assert_called_once_with("test.pdf")
        splitter.split.assert_called_once()
        vectorizer.embed_chunks.assert_called_once_with(chunks)
        db.add_chunks.assert_called_once()

    def test_run_passes_correct_embeddings_to_db(self, indexing_deps):
        loader, splitter, vectorizer, db = indexing_deps
        chunk = make_chunk()
        vectorized = make_vectorized(chunk)

        loader.load_pdf.return_value = [make_page()]
        splitter.split.return_value = [chunk]
        vectorizer.embed_chunks.return_value = [vectorized]

        pipeline = IndexingPipeline(loader, splitter, vectorizer, db)
        pipeline.run("test.pdf", filename="test.pdf")

        call_kwargs = db.add_chunks.call_args
        passed_embeddings = call_kwargs[0][1]  # второй позиционный аргумент
        assert passed_embeddings == [[0.1, 0.2, 0.3]]

    def test_loader_error_propagates(self, indexing_deps):
        loader, splitter, vectorizer, db = indexing_deps
        loader.load_pdf.side_effect = Exception("load failed")

        pipeline = IndexingPipeline(loader, splitter, vectorizer, db)
        with pytest.raises(Exception, match="load failed"):
            pipeline.run("test.pdf", filename="test.pdf")


# ──────────────────────────────────────────────
# QueryPipeline
# ──────────────────────────────────────────────

@pytest.fixture
def query_deps():
    vectorizer = MagicMock()
    db = MagicMock()
    return vectorizer, db


class TestQueryPipeline:
    def test_run_returns_string_context(self, query_deps):
        vectorizer, db = query_deps
        vectorizer.embed_chunk.return_value = make_vectorized()
        db.search.return_value = [
            {"text": "some text", "source": "test.pdf", "page_number": 1, "score": 0.9}
        ]

        pipeline = QueryPipeline(vectorizer, db)
        result = pipeline.run("what is this?")

        assert isinstance(result, str)
        assert "some text" in result

    def test_run_calls_search_with_embedding(self, query_deps):
        vectorizer, db = query_deps
        vectorizer.embed_chunk.return_value = make_vectorized()
        db.search.return_value = []

        pipeline = QueryPipeline(vectorizer, db)
        pipeline.run("test query", top_k=3)

        db.search.assert_called_once_with([0.1, 0.2, 0.3], top_k=3)

    def test_context_contains_source_and_page(self, query_deps):
        vectorizer, db = query_deps
        vectorizer.embed_chunk.return_value = make_vectorized()
        db.search.return_value = [
            {"text": "relevant info", "source": "doc.pdf", "page_number": 5, "score": 0.95}
        ]

        pipeline = QueryPipeline(vectorizer, db)
        result = pipeline.run("query")

        assert "doc.pdf" in result
        assert "5" in result

    def test_embed_error_propagates(self, query_deps):
        vectorizer, db = query_deps
        vectorizer.embed_chunk.side_effect = Exception("embed failed")

        pipeline = QueryPipeline(vectorizer, db)
        with pytest.raises(Exception, match="embed failed"):
            pipeline.run("query")