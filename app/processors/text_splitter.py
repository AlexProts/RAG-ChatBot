from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.models.document import PageContent, ChunkContent, MetaData



class TextSplitter(RecursiveCharacterTextSplitter):

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 104):
        super().__init__(chunk_size=chunk_size,
                         chunk_overlap=chunk_overlap)


    def split(self, pages: list[PageContent]) -> list[ChunkContent]:
        """
        Split text into chunks using RecursiveCharacterTextSplitter
        :param pages:
        :return:
        """
        chunks: list[ChunkContent] = []

        for page in pages:
            page_chunks: list[str] = self.split_text(page.text)
            for page_chunk in page_chunks:
                chunks.append(ChunkContent(text=page_chunk, metadata=page.metadata))

        return chunks


if __name__ == '__main__':

    test_txt = 'Python is a high-level programming language. It was created by Guido van Rossum and first released in 1991. Python emphasizes code readability and simplicity. It supports multiple programming paradigms including procedural, object-oriented, and functional programming. Python has a large standard library and active community. It is widely used in web development, data science, artificial intelligence, and automation. Many companies use Python for their backend systems. The language uses indentation to define code blocks instead of curly braces. Python is dynamically typed which means variable types are checked at runtime. It also supports garbage collection for automatic memory management.'
    test_page = PageContent(text=test_txt, metadata=MetaData(page_number=1, source='test'))

    splitter = TextSplitter(chunk_size=100, chunk_overlap=10)
    splitted = splitter.split([test_page])
    for chunk in splitted:
        print(chunk)
        print('---')