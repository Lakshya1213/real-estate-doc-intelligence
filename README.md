# DocMind AI — Adaptive Corrective Self-RAG & Document Intelligence Studio

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic%20RAG-6366F1)](https://www.langchain.com/langgraph)
[![FAISS](https://img.shields.io/badge/FAISS-CPU%20Vector%20Search-0EA5E9)](https://github.com/facebookresearch/faiss)
[![Groq](https://img.shields.io/badge/Groq-openai%2Fgpt--oss--120b-F97316)](https://groq.com/)
[![Gemini](https://img.shields.io/badge/Gemini-4%20Carbon%20%2B%20Fallback-8B5CF6)](https://ai.google.dev/)

**DocMind AI** is a full-stack **Agentic Document Intelligence & Student Study Studio** that combines **Adaptive RAG**, **Corrective RAG**, **Self-RAG**, **Live Web Scraping Fallback**, and **Automated PDF Generation** into a unified, CPU-only web application.

Upload PDFs or documents (`.pdf`, `.txt`, `.csv`, `.xlsx`, `.docx`, `.json`), inspect them inline, ask grounded questions with verified page citations, or generate downloadable **Chapter-Wise Summaries**, **Smart Study Notes & Flashcards**, and **Practice MCQ Quizzes**.

---

## Core Capabilities

### 1. Adaptive Corrective Self-RAG Q&A (`src/self_rag.py`)
Instead of a naive single-pass retrieve-and-answer pipeline, every question runs through a **12-node LangGraph state machine**:
- **Adaptive Routing (`decide_retrieval`)**: Distinguishes greetings/app-help (`generate_direct`) from factual or document-specific questions (`retrieve`).
- **Two-Stage CPU Retrieval (`retrieve`)**: Fetches top-6 candidates from `faiss.IndexFlatIP` (`BAAI/bge-small-en-v1.5`) and re-scores `(query, chunk)` pairs using `cross-encoder/ms-marco-MiniLM-L-6-v2` to keep the top-3.
- **Retrieval Quality Gate (`is_relevant`)**: Grades each retrieved chunk individually and drops noise before generation.
- **Strict Grounding & Revision Loop (`is_sup` ↔ `revise_answer`)**: Audits every factual claim and citation against retrieved context; rewrites unsupported claims up to `MAX_ANSWER_REVISIONS = 2`.
- **Usefulness & Query Rewrite Loop (`is_use` → `rewrite_question`)**: Verifies the grounded answer resolves the original question; rewrites weak queries and re-retrieves up to `MAX_RETRIEVAL_ATTEMPTS = 2`.
- **Web Scraping Fallback (`no_answer_found` → `web_scraping`)**: When uploaded documents lack the answer after retries, searches DuckDuckGo HTML/Lite and Wikipedia (`requests` + `BeautifulSoup`) and clearly discloses that web scraping was used alongside source URLs.

### 2. Document Automation Studio (`src/docmind_tools.py`)
Powered by **Gemini** (`gemini-4-carbon` primary → `gemini-2.5-flash` / `gemini-3.8-flash` / `gemini-3.5-flash-lite` → `groq/openai/gpt-oss-120b` fallback) with **ReportLab** PDF export:
- **Chapter-Wise PDF Summarizer**: Executive overview, section-wise summaries, key concepts, takeaways, copy-to-clipboard, and downloadable PDF.
- **Smart Study Notes & Active Recall**: Topic-wise bullet notes, **3D flip flashcards** for definitions, highlighted formula blocks, revealable revision question hints, and downloadable PDF.
- **Practice Quiz Arena**: Generates 5–50 MCQs (`easy` / `medium` / `hard`) with live score tracking, progress bar, instant answer explanations, and a 2-part downloadable Quiz + Answer Key PDF.
- **Chat-Triggered Automation**: Typing *"Summarize this PDF"*, *"Make short notes"*, or *"Generate 20 questions"* in chat runs the corresponding tool and renders an inline **Download PDF** button.

### 3. Ephemeral Per-Session Workspace & Interactive Study UI
- **Clean Session Lifecycle**: FastAPI `lifespan` clears `data/`, `faiss_store/`, and `generated_pdfs/` on both server startup and shutdown so every session starts fresh without stale files.
- **Student Study Workspace**:
  - Synchronized active PDF selector across all tools + live PDF reader preview (`<iframe>`).
  - Document library showing file count, page count, size, and `FAISS Indexed (N chunks)` badges.
  - Built-in **25-minute Pomodoro Focus Timer**.
  - Threaded **AI Study Buddy** chat with vertical thread connectors, route badges, verified citations, and progressive typing reveal.

---

## LangGraph Architecture

```mermaid
flowchart TD
    __start__([__start__]) --> decide_retrieval
    decide_retrieval -.-> generate_direct
    decide_retrieval -.-> retrieve
    generate_direct --> __end__([__end__])

    retrieve --> is_relevant
    is_relevant -.-> generate_from_context
    is_relevant -.-> rewrite_question
    is_relevant -.-> no_answer_found

    generate_from_context --> is_sup
    is_sup -. accept_answer .-> is_use
    is_sup -.-> revise_answer
    is_sup -.-> no_answer_found
    revise_answer --> is_sup

    is_use -. END .-> __end__
    is_use -.-> rewrite_question
    is_use -.-> no_answer_found
    rewrite_question --> retrieve

    no_answer_found -. END .-> __end__
    no_answer_found -.-> web_scraping
    web_scraping --> __end__
```

> Regenerate the standalone HTML/Mermaid/PNG graph anytime with:
> ```powershell
> python visualize_graph.py
> ```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **API & Server** | FastAPI, Uvicorn, Pydantic, Jinja2, `python-dotenv` |
| **Agent Orchestration** | LangGraph (`StateGraph`) |
| **Embeddings & Reranking** | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`), PyTorch (CPU) |
| **Vector Store** | FAISS (`faiss-cpu`, `IndexFlatIP` cosine similarity) + `pickle` metadata |
| **Document Parsing** | PyMuPDF (`fitz`), LangChain Loaders (`pypdf`, `docx2txt`, CSV, Excel, JSON), `RecursiveCharacterTextSplitter` |
| **LLMs** | Groq (`openai/gpt-oss-120b`) for Self-RAG; Gemini (`gemini-4-carbon` + automatic fallback chain) for Document Tools |
| **PDF Generation** | ReportLab (`SimpleDocTemplate`, `Table`, styled `Paragraph`s) |
| **Web Fallback** | `requests` + `BeautifulSoup` (`beautifulsoup4`) |
| **Frontend** | HTML5, CSS3 (3D flashcards & threaded chat UI), Vanilla JavaScript |

---

## Project Structure

```text
real-estate-doc-intelligence/
├── app/
│   ├── static/
│   │   ├── script_v1.js         # UI state, PDF tools, interactive quiz, threaded chat
│   │   └── style.css            # Midnight violet theme, 3D flashcards, thread rails
│   └── templates/
│       └── index.html           # Multi-panel Study Studio dashboard
├── src/
│   ├── data_loaders.py          # Multi-format file loader & 50 MB size validation
│   ├── embeddings.py            # CPU-only chunking (1000/400) & BGE batch embedding
│   ├── vectorstore.py           # Persistent FAISS IndexFlatIP & metadata store
│   ├── self_rag.py              # 12-node Adaptive Corrective Self-RAG + web scraping + logging
│   └── docmind_tools.py         # Gemini Summarizer, Notes, Quiz tools & ReportLab PDF export
├── main.py                      # FastAPI server, ephemeral lifespan, REST routes
├── visualize_graph.py           # Exports self_rag_graph.html / .mmd / .png
├── evaluate_self_rag.py         # Compares Baseline Linear RAG vs. Self-RAG
└── requirements.txt             # Python dependencies
```

---

## Quick Start

### 1. Clone & Install Dependencies
```powershell
git clone https://github.com/Lakshya1213/real-estate-doc-intelligence.git
cd real-estate-doc-intelligence
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Create a `.env` file in the project root:
```env
GROQ_API_KEY=your_groq_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-4-carbon
```

### 3. Run the Application
```powershell
uvicorn main:app
```
Open **`http://127.0.0.1:8000`** in your browser.
*(On first startup, `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` download automatically to your local Hugging Face cache.)*

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the DocMind AI Study Studio web interface |
| `GET` | `/documents` | Lists current session files, page counts, sizes, and FAISS chunk counts |
| `POST` | `/upload` | Uploads, chunks, embeds, and indexes a document into FAISS |
| `POST` | `/search` | Runs Self-RAG Q&A (or triggers Summary/Notes/Quiz PDF tools from chat intent) |
| `POST` | `/tools/summarize` | Generates a structured chapter-wise summary JSON + downloadable PDF |
| `POST` | `/tools/notes` | Generates topic notes, definitions, formulas, and revision questions PDF |
| `POST` | `/tools/quiz` | Generates 1–50 MCQs (`easy`/`medium`/`hard`) + Answer Key PDF |
| `GET` | `/files/{filename}` | Streams an uploaded document for inline PDF preview |
| `GET` | `/download/{filename}` | Downloads a generated Summary, Notes, or Quiz PDF |

---

## Observability & Evaluation

- **Per-Query JSONL Logs (`logs/self_rag_logs.jsonl`)**: Every Self-RAG execution appends `original_question`, `rewritten_questions`, `need_retrieval`, `relevance_scores`, `is_supported`, `is_useful`, `retrieval_attempts`, `revision_attempts`, `abstained`, `used_web_scraping`, `verified_citations`, `trace`, `latency_ms`, and `token_usage`.
- **Benchmarking (`evaluate_self_rag.py`)**: After uploading documents matching your test Q&A set in `evaluation_data`, compare Baseline Linear RAG vs. Adaptive Corrective Self-RAG on `Recall@3`, `MRR@3`, `Answer Correctness`, `Faithfulness Rate`, `Abstention Rate`, latency, and token usage:
  ```powershell
  python evaluate_self_rag.py
  ```
