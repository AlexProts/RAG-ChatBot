# app/processors/document_loader.py
import docx
from pypdf import PdfReader, errors
from app.models.document import PageContent, MetaData
import logging

logger = logging.getLogger(__name__)

class DocumentLoaderError(Exception):
    pass

class DocumentLoader:

    @staticmethod
    def load_pdf(path: str) -> list[PageContent]:
        """
        loads the PDF file given by path

        returns a list where each element is one page

        :return:
        :param path:
        :return:
        """
        pages = []
        logger.info(f"Loading PDF: {path}")
        try:

            with open(path, 'rb') as file:
                reader = PdfReader(file)
                total_pages = len(reader.pages)
                logger.info(f"Total pages: {total_pages}")


                for i, page in enumerate(reader.pages):
                    try:
                        text = page.extract_text()
                    except Exception as e:
                        logger.error(f"Failed to extract text from page {i+1}: {e}")
                        continue

                    if text and text.strip():
                        pages.append(PageContent(text=text.strip(),
                                                 metadata=MetaData(page_number=i+1,
                                                                   source=path)
                                                 ))
                    else:
                        logger.warning(f"Skipping empty page at index {i+1}")

        except FileNotFoundError:
            logger.error(f"File not found: {path}")
            raise
        except errors.PdfReadError as e:
            logger.error(f"Failed to load PDF {path}: {e}")
            raise DocumentLoaderError(f'Invalid PDF file {path}') from e

        if not pages:
            raise DocumentLoaderError(f'No text extracted from {path}')

        logger.info(f"Loaded {len(pages)} / {total_pages} pages from {path}")
        return pages


    def load_docx(path: str) -> list[PageContent]:
        pass

if __name__ == '__main__':
    from config.config import TEST_PDF_PATH

    loader = DocumentLoader()
    pages = loader.load_pdf(TEST_PDF_PATH)
    print(pages[0].text)