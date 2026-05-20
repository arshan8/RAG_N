from abc import ABC, abstractmethod
import fitz


class ITextExtractor(ABC):
    """Abstract interface for extracting raw text from documents."""

    @abstractmethod
    def extract_text_from_bytes(self, data: bytes) -> str:
        """Extract text from raw document bytes."""
        pass

    @abstractmethod
    def extract_text_from_file(self, file_path: str) -> str:
        """Extract text from a file on disk."""
        pass


class PyMuPDFExtractor(ITextExtractor):
    """PyMuPDF (fitz) implementation of ITextExtractor."""

    def extract_text_from_bytes(self, data: bytes) -> str:
        """Extract plain text from PDF bytes using PyMuPDF (fitz)."""
        doc = fitz.open(stream=data, filetype="pdf")
        out = []
        for page in doc:
            out.append(page.get_text())
        return "\n".join(out)

    def extract_text_from_file(self, file_path: str) -> str:
        """Extract plain text from PDF file using PyMuPDF (fitz)."""
        doc = fitz.open(file_path)
        out = []
        for page in doc:
            out.append(page.get_text())
        return "\n".join(out)
