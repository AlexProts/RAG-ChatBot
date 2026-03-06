import pytest
from unittest.mock import MagicMock
from app.processors.text_splitter import TextSplitter, TextSplitterError
from app.models.document import PageContent, MetaData


def make_page(text: str, page_number: int = 1) -> PageContent:
    return PageContent(text=text, metadata=MetaData(page_number=page_number, source="test.pdf"))


class TestTextSplitterInit:
    def test_valid_params(self):
        splitter = TextSplitter(chunk_size=512, chunk_overlap=100)
        assert splitter is not None

    def test_overlap_greater_than_size_raises(self):
        with pytest.raises(ValueError):
            TextSplitter(chunk_size=100, chunk_overlap=200)

    def test_overlap_equal_to_size_raises(self):
        with pytest.raises(ValueError):
            TextSplitter(chunk_size=100, chunk_overlap=100)

    def test_zero_chunk_size_raises(self):
        with pytest.raises(ValueError):
            TextSplitter(chunk_size=0, chunk_overlap=0)

    def test_negative_overlap_raises(self):
        with pytest.raises(ValueError):
            TextSplitter(chunk_size=100, chunk_overlap=-1)


class TestTextSplitterSplit:
    def setup_method(self):
        self.splitter = TextSplitter(chunk_size=100, chunk_overlap=10)

    def test_empty_pages_returns_empty_list(self):
        result = self.splitter.split([])
        assert result == []

    def test_single_page_produces_chunks(self):
        page = make_page("word " * 100)  # достаточно текста для нескольких чанков
        result = self.splitter.split([page])
        assert len(result) > 0

    def test_chunks_inherit_metadata(self):
        page = make_page("word " * 100, page_number=3)
        result = self.splitter.split([page])
        for chunk in result:
            assert chunk.metadata.page_number == 3
            assert chunk.metadata.source == "test.pdf"

    def test_short_text_produces_one_chunk(self):
        page = make_page("Hello world.")
        result = self.splitter.split([page])
        assert len(result) == 1
        assert result[0].text == "Hello world."

    def test_multiple_pages(self):
        pages = [make_page("word " * 50, page_number=i) for i in range(1, 4)]
        result = self.splitter.split(pages)
        assert len(result) >= 3

    def test_all_empty_pages_raises(self):
        # split_text на пустой строке вернёт [] — значит chunks будет пуст → TextSplitterError
        pages = [make_page("   ")]
        with pytest.raises(TextSplitterError):
            self.splitter.split(pages)
