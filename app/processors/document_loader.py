# app/processors/document_loader.py
import PyPDF2
from app.models.document import PageContent, MetaData


class DocumentLoader:

    @staticmethod
    def load_pdf(path: str) -> list[PageContent]:
        """
        loads the PDF file given by path

        :return:
        :param path:
        :return:
        """
        pages = []

        try:

            with open(path, 'rb') as file:
                reader = PyPDF2.PdfReader(file)

                for i, page in enumerate(reader.pages):
                    text = page.extract_text()

                    if text and text.strip():
                        pages.append(PageContent(text=text.strip(),
                                                 metadata=MetaData(page_number=i+1,
                                                                   source=path)
                                                 ))
        except FileNotFoundError:
            raise FileNotFoundError(f'File not found: {path}')
        except PyPDF2.errors.PdfREADError as e:
            raise ValueError(f'Invalid PDF file: {e}')

        return pages

if __name__ == '__main__':

    from config import TEST_PDF_PATH

    loader = PageContent
    pages = loader.load_pdf(TEST_PDF_PATH)
    print(pages[0].text)