from pathlib import Path
from typing import List

from langchain_core.documents import Document

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    JSONLoader,
    Docx2txtLoader,
)
from langchain_community.document_loaders.excel import UnstructuredExcelLoader


class DataLoader:
    """Handles document validation and loading for supported file types."""

    MAX_FILE_SIZE_MB = 50  # 50MB limit

    def load_file(self, file_path: str) -> List[Document]:
        """Detect file type, validate size, and load document."""
        path = Path(file_path)

        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        file_size_mb = path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.MAX_FILE_SIZE_MB:
            raise ValueError(
                f"File size {file_size_mb:.2f}MB exceeds 50MB limit."
            )

        suffix = path.suffix.lower()

        if suffix == ".pdf":
            loader = PyPDFLoader(str(path))
        elif suffix == ".txt":
            loader = TextLoader(str(path))
        elif suffix == ".csv":
            loader = CSVLoader(str(path))
        elif suffix == ".xlsx":
            loader = UnstructuredExcelLoader(str(path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(path))
        elif suffix == ".json":
            loader = JSONLoader(
                file_path=str(path),
                jq_schema=".",
                text_content=False
            )
        else:
            raise ValueError(f"Unsupported file type: {suffix}")

        documents = loader.load()

        for doc in documents:
            doc.metadata["source_file"] = path.name
            doc.metadata["file_size_mb"] = round(file_size_mb, 2)

        return documents