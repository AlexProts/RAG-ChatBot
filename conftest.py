import pytest
from unittest.mock import MagicMock, patch
from app.models.document import MetaData, PageContent, ChunkContent, VectorizedChunk


@pytest.fixture
def sample_metadata():
    return MetaData(page_number=1, source="test.pdf")


@pytest.fixture
def make_page():
    def _make(text: str = "hello world", page: int = 1, source: str = "test.pdf") -> PageContent:
        return PageContent(text=text, metadata=MetaData(page_number=page, source=source))
    return _make


@pytest.fixture
def make_chunk():
    def _make(text: str = "chunk text", page: int = 1, source: str = "test.pdf") -> ChunkContent:
        return ChunkContent(text=text, metadata=MetaData(page_number=page, source=source))
    return _make


@pytest.fixture
def make_vectorized(make_chunk):
    def _make(chunk: ChunkContent = None, embedding: list = None) -> VectorizedChunk:
        return VectorizedChunk(
            chunk=chunk or make_chunk(),
            embedding=embedding or [0.1, 0.2, 0.3],
        )
    return _make


@pytest.fixture
def make_embeddings():
    def _make(n: int = 3, dim: int = 4) -> list[list[float]]:
        return [[float(i)] * dim for i in range(n)]
    return _make


@pytest.fixture
def mock_vector_store():
    with patch("app.services.vector_store.chromadb.PersistentClient") as mock_client:
        mock_collection = MagicMock()
        mock_client.return_value.get_or_create_collection.return_value = mock_collection
        from app.services.vector_store import VectorStore
        vs = VectorStore(persist_directory="test_db")
        vs.collection = mock_collection
        yield vs, mock_collection
