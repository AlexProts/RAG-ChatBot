from typing import Type
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.models.document import PageContent, ChunkContent, MetaData

import logging

logger = logging.getLogger(__name__)

class TextSplitterError(Exception):
    """Base class for exceptions in this module."""
    pass

class TextSplitter:

    def __init__(self, splitter: Type[RecursiveCharacterTextSplitter] = RecursiveCharacterTextSplitter, chunk_size: int = 512, chunk_overlap: int = 104):
        if chunk_overlap >= chunk_size:
            raise ValueError(f"chunk_overlap {chunk_overlap} must be less than chunk_size {chunk_size}")

        if chunk_size < 1 or chunk_overlap < 0:
            raise ValueError("chunk_size must be > 0, chunk_overlap must be >= 0")

        self.splitter = splitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


    def split(self, pages: list[PageContent]) -> list[ChunkContent]:
        """
        Split text into chunks using RecursiveCharacterTextSplitter
        :param pages:
        :return:
        """
        if not pages:
            logger.warning("Received empty pages list")
            return []

        chunks: list[ChunkContent] = []
        failed_pages: list[int] = []


        for i, page in enumerate(pages):
            try:
                page_chunks: list[str] = self.splitter.split_text(page.text)

                for page_chunk in page_chunks:
                    chunks.append(ChunkContent(text=page_chunk, metadata=page.metadata))
            except Exception as e:
                logger.error(f'Failed to split page {i}: {e}')
                failed_pages.append(i)

        if failed_pages:
            logger.warning(f"Splitting completed with failed pages: {failed_pages}")

        if not chunks:
            raise TextSplitterError(
                f"No chunks produced from {len(pages)} pages."
                f"Failed pages: {failed_pages}")

        logger.info(f"Splitted {len(pages)} pages into {len(chunks)} chunks")
        return chunks



if __name__ == '__main__':

    test_txt = 'Python is a high-level programming language. It was created by Guido van Rossum and first released in 1991. Python emphasizes code readability and simplicity. It supports multiple programming paradigms including procedural, object-oriented, and functional programming. Python has a large standard library and active community. It is widely used in web development, data science, artificial intelligence, and automation. Many companies use Python for their backend systems. The language uses indentation to define code blocks instead of curly braces. Python is dynamically typed which means variable types are checked at runtime. It also supports garbage collection for automatic memory management.'
    test_page = PageContent(text=test_txt, metadata=MetaData(page_number=1, source='test'))

    splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
    splitted = splitter.split([test_page])
    for chunk in splitted:
        print(chunk)
        print('---')