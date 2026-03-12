# app/processors/document_loader.py
import os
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


    @staticmethod
    def load_docx(path: str) -> list[PageContent]:
        """
        Loads a DOCX file and returns a list of PageContent.

        Each paragraph is grouped into pages by page breaks.
        If no page breaks exist, all content is returned as a single page.
        """
        logger.info(f"Loading DOCX: {path}")
        try:
            doc = docx.Document(path)
        except FileNotFoundError:
            logger.error(f"File not found: {path}")
            raise
        except Exception as e:
            logger.error(f"Failed to load DOCX {path}: {e}")
            raise DocumentLoaderError(f'Invalid DOCX file {path}') from e

        pages = []
        current_paragraphs = []
        page_number = 1

        for paragraph in doc.paragraphs:
            # Check for page break in paragraph's runs
            has_page_break = False
            for run in paragraph.runs:
                if run._element.xml.find('<w:br w:type="page"') != -1:
                    has_page_break = True
                    break

            if has_page_break and current_paragraphs:
                text = '\n'.join(current_paragraphs).strip()
                if text:
                    pages.append(PageContent(
                        text=text,
                        metadata=MetaData(page_number=page_number, source=path)
                    ))
                page_number += 1
                current_paragraphs = []

            if paragraph.text.strip():
                current_paragraphs.append(paragraph.text.strip())

        # Add remaining content
        if current_paragraphs:
            text = '\n'.join(current_paragraphs).strip()
            if text:
                pages.append(PageContent(
                    text=text,
                    metadata=MetaData(page_number=page_number, source=path)
                ))

        if not pages:
            raise DocumentLoaderError(f'No text extracted from {path}')

        logger.info(f"Loaded {len(pages)} pages from {path}")
        return pages

    @staticmethod
    def load(path: str) -> list[PageContent]:
        """Dispatch to the appropriate loader based on file extension."""
        ext = os.path.splitext(path)[1].lower()
        if ext == '.pdf':
            return DocumentLoader.load_pdf(path)
        elif ext == '.docx':
            return DocumentLoader.load_docx(path)
        else:
            raise DocumentLoaderError(f'Unsupported file type: {ext}')

if __name__ == '__main__':
    from config.config import TEST_PDF_PATH

    loader = DocumentLoader()
    pages = loader.load_pdf(TEST_PDF_PATH)
    print(pages[0].text)