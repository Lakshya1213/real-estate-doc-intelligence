from collections import Counter
from contextlib import asynccontextmanager
import os
from pathlib import Path
import shutil
from typing import Optional
from fastapi import FastAPI, Request, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder

# ENV & APP SETUP
load_dotenv(override=True)

UPLOAD_DIR = "data"
FAISS_DIR = "faiss_store"
GENERATED_DIR = "generated_pdfs"


def clear_session_storage():
    """Remove all uploaded documents, FAISS index files, and generated PDFs for a clean session."""
    for folder in (UPLOAD_DIR, FAISS_DIR, GENERATED_DIR):
        if os.path.exists(folder):
            for entry in os.listdir(folder):
                path = os.path.join(folder, entry)
                if os.path.isdir(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.remove(path)
        os.makedirs(folder, exist_ok=True)


# LOAD RAG COMPONENTS
from src.data_loaders import DataLoader
from src.embeddings import EmbeddingPipeline
from src.vectorstore import FaissVectorStore
from src.self_rag import build_self_rag_graph, run_self_rag
from src.docmind_tools import (
    detect_document_tool_intent,
    generate_notes_tool,
    generate_quiz_tool,
    generate_summary_tool,
    get_pdf_page_count,
)

embedding_pipeline = EmbeddingPipeline()
vector_store = FaissVectorStore(FAISS_DIR, embedding_model=embedding_pipeline.model)


def reset_runtime_store():
    clear_session_storage()
    vector_store.index = None
    vector_store.metadata = []


@asynccontextmanager
async def lifespan(_app: FastAPI):
    reset_runtime_store()
    print("[INFO] Started fresh session: cleared uploaded files and FAISS index.")
    try:
        yield
    finally:
        reset_runtime_store()
        print("[INFO] Server stopped: deleted uploaded files and FAISS index.")


app = FastAPI(lifespan=lifespan)

app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

# MODELS

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
reranker = CrossEncoder(RERANK_MODEL_NAME, device="cpu")

RETRIEVAL_K = 6
RERANK_TOP_K = 3

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# HOME ROUTE

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


# LIST UPLOADED & INDEXED DOCUMENTS

@app.get("/documents")
def list_documents():
    chunk_counts = Counter(
        m.get("source", "Unknown") for m in (vector_store.metadata or [])
    )

    disk_files = {}
    if os.path.exists(UPLOAD_DIR):
        for fname in sorted(os.listdir(UPLOAD_DIR)):
            fpath = os.path.join(UPLOAD_DIR, fname)
            if os.path.isfile(fpath):
                disk_files[fname] = {
                    "size_kb": round(os.path.getsize(fpath) / 1024, 1),
                    "pages": get_pdf_page_count(fpath),
                    "file_type": Path(fname).suffix.lstrip(".").upper() or "FILE",
                }

    all_names = sorted(set(disk_files.keys()) | set(chunk_counts.keys()))
    documents = []
    for name in all_names:
        chunks = chunk_counts.get(name, 0)
        info = disk_files.get(name, {})
        documents.append(
            {
                "name": name,
                "size_kb": info.get("size_kb"),
                "pages": info.get("pages"),
                "file_type": info.get("file_type", "FILE"),
                "chunks": chunks,
                "indexed": chunks > 0 and vector_store.index is not None,
            }
        )

    return {
        "total_files": len(documents),
        "indexed_files": sum(1 for d in documents if d["indexed"]),
        "total_chunks": vector_store.index.ntotal if vector_store.index else 0,
        "faiss_ready": vector_store.index is not None,
        "documents": documents,
    }


# FILE UPLOAD

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    print("[INFO] File uploaded:", file.filename)

    loader = DataLoader()
    documents = loader.load_file(file_path)

    chunks = embedding_pipeline.chunk_documents(documents)
    embeddings = embedding_pipeline.embed_chunks(chunks)

    vector_store.store(
        embeddings.astype("float32"),
        [
            {
                "text": c.page_content,
                "page": c.metadata.get("page", "Unknown"),
                "source": c.metadata.get("source_file", file.filename)
            }
            for c in chunks
        ]
    )

    vector_store.load()

    print("[INFO] FAISS index created and loaded")

    return {
        "message": "File uploaded, embeddings created, FAISS index ready.",
        "chunks": len(chunks)
    }


# PREVIEW & DOWNLOAD ROUTES

def _resolve_uploaded_file(filename: Optional[str] = None) -> str:
    """Resolve an uploaded file path safely inside UPLOAD_DIR."""
    if not os.path.exists(UPLOAD_DIR):
        raise HTTPException(status_code=404, detail="No documents uploaded yet.")

    if filename:
        safe_name = os.path.basename(filename)
        fpath = os.path.join(UPLOAD_DIR, safe_name)
        if not os.path.isfile(fpath):
            raise HTTPException(status_code=404, detail=f"File not found: {safe_name}")
        return fpath

    files = sorted(
        f for f in os.listdir(UPLOAD_DIR)
        if os.path.isfile(os.path.join(UPLOAD_DIR, f))
    )
    if not files:
        raise HTTPException(status_code=404, detail="No documents uploaded yet.")
    return os.path.join(UPLOAD_DIR, files[-1])


@app.get("/files/{filename}")
def view_uploaded_file(filename: str):
    fpath = _resolve_uploaded_file(filename)
    media = "application/pdf" if fpath.lower().endswith(".pdf") else "application/octet-stream"
    return FileResponse(fpath, media_type=media)


@app.get("/download/{filename}")
def download_generated_pdf(filename: str):
    safe_name = os.path.basename(filename)
    fpath = os.path.join(GENERATED_DIR, safe_name)
    if not os.path.isfile(fpath):
        raise HTTPException(status_code=404, detail="Generated PDF not found.")
    return FileResponse(fpath, media_type="application/pdf", filename=safe_name)


# AI DOCUMENT TOOL MODELS & ROUTES (GEMINI 4 CARBON)

class ToolDocumentRequest(BaseModel):
    filename: str


class QuizToolRequest(BaseModel):
    filename: str
    num_questions: int = 20
    difficulty: str = "medium"


@app.post("/tools/summarize")
def run_summary_tool(request: ToolDocumentRequest):
    fpath = _resolve_uploaded_file(request.filename)
    try:
        return generate_summary_tool(fpath, GENERATED_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/tools/notes")
def run_notes_tool(request: ToolDocumentRequest):
    fpath = _resolve_uploaded_file(request.filename)
    try:
        return generate_notes_tool(fpath, GENERATED_DIR)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/tools/quiz")
def run_quiz_tool(request: QuizToolRequest):
    fpath = _resolve_uploaded_file(request.filename)
    try:
        return generate_quiz_tool(
            fpath,
            GENERATED_DIR,
            num_questions=request.num_questions,
            difficulty=request.difficulty,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# QUERY MODEL

class QueryRequest(BaseModel):
    query: str
    selected_file: Optional[str] = None


# RETRIEVE + RERANK

def retrieve_and_rerank(query: str, top_k: int = RERANK_TOP_K):

    if not vector_store.index:
        return []

    results = vector_store.search(query, top_k=RETRIEVAL_K)
    if not results:
        return []

    pairs = [[query, doc["text"]] for doc in results]
    scores = reranker.predict(pairs, batch_size=16)

    for doc, score in zip(results, scores):
        doc["rerank_score"] = float(score)

    results = sorted(
        results,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return results[:top_k]


self_rag_graph = build_self_rag_graph(
    groq_client=groq_client,
    retriever_fn=lambda q: retrieve_and_rerank(q, RERANK_TOP_K),
    has_documents_fn=lambda: vector_store.index is not None,
)


# SEARCH ROUTE

@app.post("/search")
async def search_documents(request: QueryRequest):

    query = request.query.strip()
    if not query:
        return {"answer": "Please enter a valid question.", "citations": [], "sources": []}

    # Check if user asked in chat to generate a downloadable Summary / Notes / Quiz PDF
    tool_intent = detect_document_tool_intent(query)
    if tool_intent:
        try:
            fpath = _resolve_uploaded_file(request.selected_file)
        except HTTPException:
            return {
                "question": query,
                "answer": "Please upload a document first before generating a summary, notes, or quiz.",
                "citations": [],
                "sources": [],
            }

        tool_name = tool_intent["tool"]
        if tool_name == "summary":
            res = generate_summary_tool(fpath, GENERATED_DIR)
            data = res["data"]
            msg = (
                f"Generated chapter/section-wise summary for {res['source']}.\n\n"
                f"{data.get('overall_summary', '')}"
            )
        elif tool_name == "notes":
            res = generate_notes_tool(fpath, GENERATED_DIR)
            data = res["data"]
            msg = (
                f"Generated structured study notes ({len(data.get('topics', []))} topics, "
                f"{len(data.get('definitions', []))} definitions, "
                f"{len(data.get('important_formulas', []))} formulas) for {res['source']}."
            )
        else:
            res = generate_quiz_tool(
                fpath,
                GENERATED_DIR,
                num_questions=tool_intent.get("num_questions", 20),
            )
            data = res["data"]
            msg = (
                f"Generated {len(data.get('questions', []))} MCQ questions with answers "
                f"and explanations for {res['source']}."
            )

        return {
            "question": query,
            "answer": msg,
            "sources": [],
            "citations": [{"source": res["source"], "page": "Full Document"}],
            "download_url": res["download_url"],
            "download_filename": res["download_filename"],
            "tool_result": res,
        }

    final_state, latency_ms = run_self_rag(self_rag_graph, query)

    print("\n----- SELF-RAG SUMMARY -----")
    print(f"Trace              → {' -> '.join(final_state.get('trace', []))}")
    print(f"Retrieval Attempts → {final_state.get('retrieval_attempts', 0)}")
    print(f"Revision Attempts  → {final_state.get('revision_attempts', 0)}")
    print(f"Supported          → {final_state.get('is_supported')}")
    print(f"Useful             → {final_state.get('is_useful')}")
    print(f"Tokens             → {final_state.get('token_usage', {}).get('total_tokens', 0)}")
    print(f"Total Latency      → {latency_ms.get('total_ms', 0):.2f} ms")
    print("----------------------------\n")

    return {
        "question": final_state.get("original_question", query),
        "rewritten_questions": final_state.get("rewritten_questions", []),
        "answer": final_state.get("answer", ""),
        "sources": final_state.get("relevant_docs", []),
        "citations": final_state.get("verified_citations", []),
        "evaluation": {
            "need_retrieval": final_state.get("need_retrieval"),
            "is_supported": final_state.get("is_supported"),
            "is_useful": final_state.get("is_useful"),
            "retrieval_attempts": final_state.get("retrieval_attempts", 0),
            "revision_attempts": final_state.get("revision_attempts", 0),
            "abstained": final_state.get("abstained", False),
            "used_web_scraping": final_state.get("used_web_scraping", False),
            "trace": final_state.get("trace", []),
            "token_usage": final_state.get("token_usage", {}),
        },
        "latency": latency_ms,
    }