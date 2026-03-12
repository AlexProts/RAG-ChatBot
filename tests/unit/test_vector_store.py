import pytest
from unittest.mock import MagicMock, patch
from app.services.vector_store import VectorStore, VectorStoreError
from app.models.document import ChunkContent, MetaData


def make_chunk(text: str = "test", page: int = 1) -> ChunkContent:
    return ChunkContent(text=text, metadata=MetaData(page_number=page, source="test.pdf"))


def make_embeddings(n: int = 3, dim: int = 4) -> list[list[float]]:
    return [[float(i)] * dim for i in range(n)]


@pytest.fixture
def store():
    with patch("app.services.vector_store.chromadb.PersistentClient") as mock_client:
        mock_collection = MagicMock()
        mock_client.return_value.get_or_create_collection.return_value = mock_collection
        vs = VectorStore(persist_directory="test_db")
        vs.collection = mock_collection
        yield vs, mock_collection


class TestAddChunks:
    def test_empty_chunks_raises(self, store):
        vs, _ = store
        with pytest.raises(VectorStoreError):
            vs.add_chunks([], [], doc_id="doc1", filename="test.pdf")

    def test_mismatched_lengths_raises(self, store):
        vs, _ = store
        chunks = [make_chunk(), make_chunk()]
        embeddings = make_embeddings(n=3)
        with pytest.raises(VectorStoreError):
            vs.add_chunks(chunks, embeddings, doc_id="doc1", filename="test.pdf")

    def test_calls_collection_add(self, store):
        vs, mock_collection = store
        chunks = [make_chunk("hello", page=1), make_chunk("world", page=2)]
        embeddings = make_embeddings(n=2)

        vs.add_chunks(chunks, embeddings, doc_id="doc1", filename="test.pdf")

        mock_collection.add.assert_called_once()
        call_kwargs = mock_collection.add.call_args.kwargs
        assert call_kwargs["ids"] == ["doc1_chunk_0", "doc1_chunk_1"]
        assert call_kwargs["embeddings"] == embeddings
        assert call_kwargs["documents"] == ["hello", "world"]

    def test_collection_error_raises_vector_store_error(self, store):
        vs, mock_collection = store
        mock_collection.add.side_effect = Exception("chroma error")

        with pytest.raises(VectorStoreError):
            vs.add_chunks([make_chunk()], make_embeddings(n=1), doc_id="doc1", filename="test.pdf")


class TestSearch:
    def test_returns_formatted_results(self, store):
        vs, mock_collection = store
        mock_collection.query.return_value = {
            "documents": [["chunk text"]],
            "metadatas": [[{"source": "test.pdf", "page_number": 1, "doc_id": "doc1"}]],
            "distances": [[0.2]]
        }

        results = vs.search(query_embedding=[0.1, 0.2], top_k=1)

        assert len(results) == 1
        assert results[0]["text"] == "chunk text"
        assert results[0]["score"] == pytest.approx(0.8)
        assert results[0]["page_number"] == 1

    def test_collection_error_raises_vector_store_error(self, store):
        vs, mock_collection = store
        mock_collection.query.side_effect = Exception("search failed")

        with pytest.raises(VectorStoreError):
            vs.search([0.1, 0.2])


class TestDeleteDocument:
    def test_calls_collection_delete_with_correct_filter(self, store):
        vs, mock_collection = store
        vs.delete_document("report.pdf")
        mock_collection.delete.assert_called_once_with(where={"filename": "report.pdf"})

    def test_collection_error_raises_vector_store_error(self, store):
        vs, mock_collection = store
        mock_collection.delete.side_effect = Exception("delete failed")

        with pytest.raises(VectorStoreError):
            vs.delete_document("report.pdf")


class TestListDocuments:
    def test_returns_unique_filenames(self, store):
        vs, mock_collection = store
        mock_collection.get.return_value = {
            "metadatas": [
                {"filename": "report.pdf"},
                {"filename": "notes.pdf"},
                {"filename": "report.pdf"},  # дубликат
            ]
        }

        result = vs.list_documents()
        assert set(result) == {"report.pdf", "notes.pdf"}

    def test_empty_collection_returns_empty_list(self, store):
        vs, mock_collection = store
        mock_collection.get.return_value = {"metadatas": []}

        result = vs.list_documents()
        assert result == []