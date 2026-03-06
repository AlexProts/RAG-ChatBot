import pytest
from unittest.mock import patch, MagicMock
from app.services.embedding_service import EmbeddingService, EmbeddingServiceError
from app.models.document import ChunkContent, MetaData


def make_chunk(text: str = "test text") -> ChunkContent:
    return ChunkContent(text=text, metadata=MetaData(page_number=1, source="test.pdf"))


def make_mock_response(embeddings: list[list[float]]) -> MagicMock:
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "data": [{"embedding": emb} for emb in embeddings]
    }
    mock_response.raise_for_status = MagicMock()
    return mock_response


class TestEmbeddingServiceInit:
    def test_no_api_key_raises(self):
        with pytest.raises(EmbeddingServiceError):
            EmbeddingService(api_key=None)

    def test_empty_api_key_raises(self):
        with pytest.raises(EmbeddingServiceError):
            EmbeddingService(api_key="")

    def test_valid_init(self):
        service = EmbeddingService(api_key="test-key")
        assert service.model == "jina-embeddings-v3"


class TestEmbedChunks:
    def setup_method(self):
        self.service = EmbeddingService(api_key="test-key")

    def test_empty_input_returns_empty(self):
        result = self.service.embed_chunks([])
        assert result == []

    @patch("app.services.embedding_service.requests.post")
    def test_returns_vectorized_chunks(self, mock_post):
        fake_embedding = [0.1, 0.2, 0.3]
        mock_post.return_value = make_mock_response([fake_embedding])

        chunk = make_chunk("hello world")
        result = self.service.embed_chunks([chunk])

        assert len(result) == 1
        assert result[0].embedding == fake_embedding
        assert result[0].chunk == chunk

    @patch("app.services.embedding_service.requests.post")
    def test_multiple_chunks(self, mock_post):
        embeddings = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        mock_post.return_value = make_mock_response(embeddings)

        chunks = [make_chunk(f"text {i}") for i in range(3)]
        result = self.service.embed_chunks(chunks)

        assert len(result) == 3
        for i, r in enumerate(result):
            assert r.embedding == embeddings[i]

    @patch("app.services.embedding_service.requests.post")
    def test_timeout_raises_embedding_error(self, mock_post):
        import requests
        mock_post.side_effect = requests.exceptions.Timeout

        with pytest.raises(EmbeddingServiceError, match="timed out"):
            self.service.embed_chunks([make_chunk()])

    @patch("app.services.embedding_service.requests.post")
    def test_http_error_raises_embedding_error(self, mock_post):
        import requests
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_post.side_effect = requests.exceptions.HTTPError(response=mock_response)

        with pytest.raises(EmbeddingServiceError):
            self.service.embed_chunks([make_chunk()])


class TestEmbedChunk:
    def setup_method(self):
        self.service = EmbeddingService(api_key="test-key")

    @patch("app.services.embedding_service.requests.post")
    def test_single_chunk_delegates_to_embed_chunks(self, mock_post):
        fake_embedding = [0.1, 0.2, 0.3]
        mock_post.return_value = make_mock_response([fake_embedding])

        chunk = make_chunk()
        result = self.service.embed_chunk(chunk)

        assert result.embedding == fake_embedding
        assert result.chunk == chunk
