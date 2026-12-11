from typing import List, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
import numpy as np
import time


class EmbeddingPipeline:
    """CPU-only document chunking and embedding pipeline."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        chunk_size: int = 1000,
        chunk_overlap: int = 400,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.device = "cpu"
        try:
            self.model = SentenceTransformer(
                model_name, device=self.device, local_files_only=True
            )
            print(f"[INFO] Loaded embedding model from local C: cache: {model_name} on {self.device}")
        except Exception:
            print(f"[INFO] Model not in local cache; downloading once: {model_name}...")
            self.model = SentenceTransformer(model_name, device=self.device)
            print(f"[INFO] Downloaded and cached embedding model: {model_name} on {self.device}")

    def chunk_documents(self, documents: List[Any]) -> List[Any]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        return splitter.split_documents(documents)

    # -------------------------------
    # Generate Embeddings + Timing
    # -------------------------------
    def embed_chunks(self, chunks: List[Any]) -> np.ndarray:
        texts = [chunk.page_content for chunk in chunks]

        print(f"[INFO] Generating embeddings for {len(texts)} chunks on {self.device}...")

        start_time = time.perf_counter()

        embeddings = self.model.encode(
    texts,
    batch_size=32,
    show_progress_bar=True,
    convert_to_numpy=True,
    normalize_embeddings=True
)
        end_time = time.perf_counter()
        total_time = end_time - start_time

        print(f"[INFO] Embeddings shape: {embeddings.shape}")
        print(f"[⏱] Total Embedding Time: {total_time:.4f} seconds")
        print(f"[⚡] Avg Time per Chunk: {total_time / len(texts):.6f} sec")

        return embeddings
