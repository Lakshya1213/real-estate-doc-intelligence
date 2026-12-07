"""Adaptive Corrective Self-RAG workflow built with LangGraph."""

import json
import os
import re
import time
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, TypedDict
from urllib.parse import parse_qs, quote, unquote, urlparse

import requests
from bs4 import BeautifulSoup
from groq import Groq
from langgraph.graph import END, START, StateGraph


MODEL_NAME = "openai/gpt-oss-120b"
MAX_RETRIEVAL_ATTEMPTS = 2
MAX_ANSWER_REVISIONS = 2
MAX_CONTEXT_CHARS_PER_CHUNK = 800
LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "self_rag_logs.jsonl")


class SelfRAGState(TypedDict):
    """Shared state passed across all LangGraph nodes."""

    original_question: str
    question: str
    need_retrieval: bool
    retrieval_attempts: int
    revision_attempts: int
    docs: List[Dict[str, Any]]
    relevant_docs: List[Dict[str, Any]]
    relevance_scores: List[Dict[str, Any]]
    answer: str
    is_supported: bool
    grounding_reason: str
    is_useful: bool
    usefulness_reason: str
    rewritten_questions: List[str]
    verified_citations: List[Dict[str, Any]]
    token_usage: Dict[str, int]
    trace: List[str]
    abstained: bool
    used_web_scraping: bool


def _empty_usage() -> Dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _merge_usage(current: Dict[str, int], added: Dict[str, int]) -> Dict[str, int]:
    return {
        "prompt_tokens": current.get("prompt_tokens", 0) + added.get("prompt_tokens", 0),
        "completion_tokens": current.get("completion_tokens", 0) + added.get("completion_tokens", 0),
        "total_tokens": current.get("total_tokens", 0) + added.get("total_tokens", 0),
    }


def _extract_json(text: str) -> Dict[str, Any]:
    """Parse JSON from an LLM response, tolerating markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _format_context(docs: List[Dict[str, Any]]) -> str:
    """Build context text with strict source and page headers from stored metadata."""
    blocks = []
    for idx, doc in enumerate(docs, start=1):
        source = doc.get("source", "Unknown")
        page = doc.get("page", "Unknown")
        snippet = (doc.get("text") or "")[:MAX_CONTEXT_CHARS_PER_CHUNK]
        blocks.append(
            f"[Chunk {idx} | Source: {source} | Page: {page}]\n{snippet}"
        )
    return "\n\n".join(blocks)


def _dedupe_citations(docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract unique verified citations strictly from retrieved metadata."""
    seen = set()
    citations = []
    for doc in docs:
        source = doc.get("source", "Unknown")
        page = doc.get("page", "Unknown")
        key = (source, page)
        if key not in seen:
            seen.add(key)
            citations.append(
                {
                    "source": source,
                    "page": page,
                    "rerank_score": doc.get("rerank_score"),
                    "score": doc.get("score"),
                }
            )
    return citations


def _scrape_page_text(url: str, headers: Dict[str, str], max_chars: int = 1200) -> str:
    """Fetch a webpage and extract clean paragraph text using BeautifulSoup."""
    try:
        resp = requests.get(url, headers=headers, timeout=5)
        if resp.status_code != 200 or "text/html" not in resp.headers.get("content-type", ""):
            return ""
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "header", "footer", "nav"]):
            tag.decompose()
        paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        joined = " ".join(p for p in paragraphs if len(p) > 30)
        return joined[:max_chars]
    except Exception:
        return ""


def _unwrap_ddg_url(raw_url: str) -> str:
    """Extract target URL from DuckDuckGo redirect links if needed."""
    if raw_url.startswith("//"):
        raw_url = "https:" + raw_url
    parsed = urlparse(raw_url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return raw_url


_SEARCH_STOPWORDS = {
    "explain", "me", "in", "deep", "detail", "detailed", "please", "tell",
    "about", "give", "what", "who", "where", "when", "which", "how", "why",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "the",
    "a", "an", "of", "for", "to", "on", "right", "now", "current", "currently",
}


def _extract_search_query(query: str) -> str:
    """Strip conversational filler so search engines and Wikipedia find matches."""
    words = re.findall(r"[A-Za-z0-9'-]+", query)
    keywords = [w for w in words if w.lower() not in _SEARCH_STOPWORDS]
    return " ".join(keywords) if keywords else query.strip()


def _scrape_web(query: str, max_results: int = 3) -> List[Dict[str, str]]:
    """Search and scrape web pages via DuckDuckGo HTML/Lite with Wikipedia full-text fallback."""
    browser_headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    wiki_headers = {
        "User-Agent": "RealEstateIntelligenceRAG/1.0 (https://localhost; Python/requests)"
    }
    search_query = _extract_search_query(query)
    results: List[Dict[str, str]] = []

    # 1. DuckDuckGo HTML
    try:
        resp = requests.get(
            "https://html.duckduckgo.com/html/",
            params={"q": search_query},
            headers=browser_headers,
            timeout=6,
        )
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "html.parser")
            for item in soup.select(".result")[:max_results]:
                link_el = item.select_one("a.result__a")
                snippet_el = item.select_one(".result__snippet")
                if not link_el:
                    continue
                url = _unwrap_ddg_url(link_el.get("href", ""))
                title = link_el.get_text(" ", strip=True)
                snippet = snippet_el.get_text(" ", strip=True) if snippet_el else ""
                page_text = _scrape_page_text(url, browser_headers) if url.startswith("http") else ""
                content = page_text or snippet
                if content:
                    results.append({"title": title, "url": url, "content": content})
        else:
            print(f"[WEB SCRAPE] DuckDuckGo HTML status: {resp.status_code}")
    except Exception as exc:
        print(f"[WEB SCRAPE] DuckDuckGo HTML error: {exc}")

    # 2. DuckDuckGo Lite fallback
    if not results:
        try:
            resp = requests.post(
                "https://lite.duckduckgo.com/lite/",
                data={"q": search_query},
                headers=browser_headers,
                timeout=6,
            )
            if resp.status_code == 200:
                soup = BeautifulSoup(resp.text, "html.parser")
                links = soup.select("a.result-link")[:max_results]
                snippets = soup.select("td.result-snippet")
                for idx, link_el in enumerate(links):
                    url = _unwrap_ddg_url(link_el.get("href", ""))
                    title = link_el.get_text(" ", strip=True)
                    snippet = snippets[idx].get_text(" ", strip=True) if idx < len(snippets) else ""
                    page_text = _scrape_page_text(url, browser_headers) if url.startswith("http") else ""
                    content = page_text or snippet
                    if content:
                        results.append({"title": title, "url": url, "content": content})
            else:
                print(f"[WEB SCRAPE] DuckDuckGo Lite status: {resp.status_code}")
        except Exception as exc:
            print(f"[WEB SCRAPE] DuckDuckGo Lite error: {exc}")

    # 3. Wikipedia full-text search + page scraping fallback
    if not results:
        for candidate_q in dict.fromkeys([search_query, query.strip()]):
            try:
                wiki_resp = requests.get(
                    "https://en.wikipedia.org/w/api.php",
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": candidate_q,
                        "srlimit": max_results,
                        "format": "json",
                    },
                    headers=wiki_headers,
                    timeout=6,
                )
                if wiki_resp.status_code == 200:
                    hits = wiki_resp.json().get("query", {}).get("search", [])
                    for hit in hits:
                        title = hit.get("title", "")
                        if not title:
                            continue
                        url = f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
                        page_text = _scrape_page_text(url, wiki_headers)
                        snippet_html = hit.get("snippet", "")
                        snippet = BeautifulSoup(snippet_html, "html.parser").get_text(" ", strip=True)
                        content = page_text or snippet
                        if content:
                            results.append({"title": title, "url": url, "content": content})
                    if results:
                        break
                else:
                    print(f"[WEB SCRAPE] Wikipedia status: {wiki_resp.status_code}")
            except Exception as exc:
                print(f"[WEB SCRAPE] Wikipedia error: {exc}")

    return results


def log_query_run(state: SelfRAGState, latency_ms: Dict[str, float]) -> None:
    """Append structured execution metrics for a completed Self-RAG run."""
    os.makedirs(LOG_DIR, exist_ok=True)
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "original_question": state.get("original_question"),
        "rewritten_questions": state.get("rewritten_questions", []),
        "need_retrieval": state.get("need_retrieval"),
        "retrieved_chunks_count": len(state.get("docs", [])),
        "relevant_chunks_count": len(state.get("relevant_docs", [])),
        "relevance_scores": state.get("relevance_scores", []),
        "answer": state.get("answer"),
        "is_supported": state.get("is_supported"),
        "grounding_reason": state.get("grounding_reason"),
        "is_useful": state.get("is_useful"),
        "usefulness_reason": state.get("usefulness_reason"),
        "retrieval_attempts": state.get("retrieval_attempts", 0),
        "revision_attempts": state.get("revision_attempts", 0),
        "abstained": state.get("abstained", False),
        "used_web_scraping": state.get("used_web_scraping", False),
        "verified_citations": state.get("verified_citations", []),
        "trace": state.get("trace", []),
        "latency_ms": latency_ms,
        "token_usage": state.get("token_usage", _empty_usage()),
    }
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_self_rag_graph(
    groq_client: Groq,
    retriever_fn: Callable[[str], List[Dict[str, Any]]],
    has_documents_fn: Callable[[], bool],
):
    """Build and compile the Adaptive Corrective Self-RAG LangGraph."""

    def call_json(prompt: str) -> tuple[Dict[str, Any], Dict[str, int]]:
        completion = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_completion_tokens=512,
            top_p=1,
            reasoning_effort="low",
            stream=False,
        )
        content = completion.choices[0].message.content or "{}"
        usage_obj = getattr(completion, "usage", None)
        usage = {
            "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
            "total_tokens": getattr(usage_obj, "total_tokens", 0) or 0,
        }
        try:
            return _extract_json(content), usage
        except Exception:
            return {}, usage

    def call_stream_text(prompt: str) -> tuple[str, Dict[str, int]]:
        completion = groq_client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_completion_tokens=2048,
            top_p=1,
            reasoning_effort="medium",
            stream=True,
            stop=None,
        )
        parts: List[str] = []
        usage = _empty_usage()
        for chunk in completion:
            if chunk.choices and chunk.choices[0].delta.content:
                parts.append(chunk.choices[0].delta.content)
            x_groq = getattr(chunk, "x_groq", None)
            chunk_usage = getattr(x_groq, "usage", None) if x_groq else None
            if chunk_usage:
                usage = {
                    "prompt_tokens": getattr(chunk_usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(chunk_usage, "completion_tokens", 0) or 0,
                    "total_tokens": getattr(chunk_usage, "total_tokens", 0) or 0,
                }
        return "".join(parts).strip(), usage

    # ------------------------------------------------------------------
    # Step 2: decide_retrieval & generate_direct
    # ------------------------------------------------------------------
    def decide_retrieval(state: SelfRAGState) -> Dict[str, Any]:
        prompt = f"""You are a routing classifier for a document intelligence assistant (Real Estate Intelligence).
Decide whether the user's message requires retrieving uploaded documents or can be answered directly.

Return "generate_direct" ONLY for:
- Greetings or small talk (e.g., "hi", "hello", "thanks")
- Questions about how this application works or what file formats are supported (.pdf, .txt, .csv, .xlsx, .docx, .json)

Return "retrieve" for ALL other questions, including any factual, legal, financial, real-estate, clause, penalty, date, or document-content question.

User message: "{state['original_question']}"

Respond ONLY with valid JSON:
{{"route": "retrieve" | "generate_direct", "reason": "short explanation"}}"""

        parsed, usage = call_json(prompt)
        need_retrieval = parsed.get("route", "retrieve") != "generate_direct"
        return {
            "need_retrieval": need_retrieval,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["decide_retrieval"],
        }

    def route_after_decide(state: SelfRAGState) -> str:
        return "retrieve" if state["need_retrieval"] else "generate_direct"

    def generate_direct(state: SelfRAGState) -> Dict[str, Any]:
        prompt = f"""You are the assistant for Real Estate Intelligence, a document-based RAG web app.
Users can upload .pdf, .txt, .csv, .xlsx, .docx, and .json documents (up to 50 MB) and ask grounded questions about them.
Respond helpfully and concisely to this greeting or app-help question. Do NOT invent document facts.

User message: {state['original_question']}"""

        answer, usage = call_stream_text(prompt)
        return {
            "answer": answer,
            "verified_citations": [],
            "is_supported": True,
            "is_useful": True,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["generate_direct"],
        }

    # ------------------------------------------------------------------
    # Step 3: retrieve (FAISS + Cross-Encoder Reranking)
    # ------------------------------------------------------------------
    def retrieve(state: SelfRAGState) -> Dict[str, Any]:
        attempts = state.get("retrieval_attempts", 0) + 1
        if not has_documents_fn():
            docs = []
        else:
            docs = retriever_fn(state["question"])

        return {
            "docs": docs,
            "retrieval_attempts": attempts,
            "trace": state.get("trace", []) + ["retrieve"],
        }

    # ------------------------------------------------------------------
    # Step 4: is_relevant (Relevance Evaluator)
    # ------------------------------------------------------------------
    def is_relevant(state: SelfRAGState) -> Dict[str, Any]:
        docs = state.get("docs", [])
        if not docs:
            return {
                "relevant_docs": [],
                "relevance_scores": [],
                "trace": state.get("trace", []) + ["is_relevant"],
            }

        chunks_preview = "\n\n".join(
            f"Chunk {i} (Source: {d.get('source')}, Page: {d.get('page')}):\n{(d.get('text') or '')[:600]}"
            for i, d in enumerate(docs)
        )

        prompt = f"""You are a strict Retrieval Relevance Evaluator.
Evaluate each retrieved chunk against the user's question and determine whether it contains useful evidence to answer the question.

Question: {state['original_question']}
Search Query Used: {state['question']}

Retrieved Chunks:
{chunks_preview}

Respond ONLY with valid JSON:
{{
  "evaluations": [
    {{"index": 0, "relevant": true, "reason": "short reason"}}
  ]
}}"""

        parsed, usage = call_json(prompt)
        evals = parsed.get("evaluations", [])

        relevant_docs: List[Dict[str, Any]] = []
        relevance_scores: List[Dict[str, Any]] = []
        eval_by_idx = {
            item.get("index"): item for item in evals if isinstance(item, dict)
        }

        for idx, doc in enumerate(docs):
            item = eval_by_idx.get(idx)
            # Fail open on malformed evaluator JSON so valid FAISS hits aren't dropped silently
            is_rel = bool(item.get("relevant", True)) if item is not None else True
            reason = item.get("reason", "evaluator fallback") if item is not None else "evaluator fallback"
            relevance_scores.append(
                {
                    "index": idx,
                    "source": doc.get("source"),
                    "page": doc.get("page"),
                    "relevant": is_rel,
                    "reason": reason,
                }
            )
            if is_rel:
                relevant_docs.append(doc)

        return {
            "relevant_docs": relevant_docs,
            "relevance_scores": relevance_scores,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["is_relevant"],
        }

    def route_after_relevance(state: SelfRAGState) -> str:
        if state.get("relevant_docs"):
            return "generate_from_context"
        if state.get("retrieval_attempts", 0) < MAX_RETRIEVAL_ATTEMPTS and has_documents_fn():
            return "rewrite_question"
        return "no_answer_found"

    # ------------------------------------------------------------------
    # Step 5: generate_from_context (with verified citations)
    # ------------------------------------------------------------------
    def generate_from_context(state: SelfRAGState) -> Dict[str, Any]:
        relevant_docs = state.get("relevant_docs", [])
        context = _format_context(relevant_docs)
        citations = _dedupe_citations(relevant_docs)

        prompt = f"""You are a precise document-based AI assistant.
Use ONLY the provided context. Do NOT use external knowledge.
Cite evidence strictly using the exact Source filename and Page number shown in each context header (e.g., Source: Agreement.pdf, Page: 12). Never invent or guess page numbers or filenames.

Context:
{context}

Question:
{state['original_question']}

Answer:"""

        answer, usage = call_stream_text(prompt)
        return {
            "answer": answer,
            "verified_citations": citations,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["generate_from_context"],
        }

    # ------------------------------------------------------------------
    # Step 6: is_sup & revise_answer (Grounding Evaluator + Revision Loop)
    # ------------------------------------------------------------------
    def is_sup(state: SelfRAGState) -> Dict[str, Any]:
        context = _format_context(state.get("relevant_docs", []))
        prompt = f"""You are a strict Grounding Evaluator.
Check whether EVERY factual claim and citation (filename and page number) in the Answer is directly supported by the Context.

Context:
{context}

Answer:
{state['answer']}

Respond ONLY with valid JSON:
{{"supported": true | false, "reason": "short explanation"}}"""

        parsed, usage = call_json(prompt)
        supported = bool(parsed.get("supported", False))
        reason = parsed.get("reason", "")
        return {
            "is_supported": supported,
            "grounding_reason": reason,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["is_sup"],
        }

    def route_after_support(state: SelfRAGState) -> str:
        if state.get("is_supported"):
            return "accept_answer"
        if state.get("revision_attempts", 0) < MAX_ANSWER_REVISIONS:
            return "revise_answer"
        return "no_answer_found"

    def revise_answer(state: SelfRAGState) -> Dict[str, Any]:
        context = _format_context(state.get("relevant_docs", []))
        prompt = f"""Your previous answer contained claims or citations not strictly supported by the Context.
Grounding feedback: {state.get('grounding_reason', 'Remove unsupported statements.')}

Rewrite the answer using ONLY facts explicitly present in the Context below.
Use ONLY exact Source filenames and Page numbers from the Context headers.

Context:
{context}

Question:
{state['original_question']}

Previous Answer:
{state['answer']}

Revised Grounded Answer:"""

        revised, usage = call_stream_text(prompt)
        return {
            "answer": revised,
            "revision_attempts": state.get("revision_attempts", 0) + 1,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["revise_answer"],
        }

    # ------------------------------------------------------------------
    # Step 7: is_use & rewrite_question (Usefulness Evaluator + Rewrite Loop)
    # ------------------------------------------------------------------
    def is_use(state: SelfRAGState) -> Dict[str, Any]:
        prompt = f"""You are an Answer Usefulness Evaluator.
Determine whether the Answer directly and satisfactorily addresses the user's Question.

Question: {state['original_question']}

Answer:
{state['answer']}

Respond ONLY with valid JSON:
{{"useful": true | false, "reason": "short explanation"}}"""

        parsed, usage = call_json(prompt)
        useful = bool(parsed.get("useful", False))
        reason = parsed.get("reason", "")
        return {
            "is_useful": useful,
            "usefulness_reason": reason,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["is_use"],
        }

    def route_after_useful(state: SelfRAGState) -> str:
        if state.get("is_useful"):
            return "END"
        if state.get("retrieval_attempts", 0) < MAX_RETRIEVAL_ATTEMPTS:
            return "rewrite_question"
        return "no_answer_found"

    def rewrite_question(state: SelfRAGState) -> Dict[str, Any]:
        prompt = f"""Rewrite the user's question into a clearer, more specific semantic search query to retrieve better evidence from uploaded documents.
Do not answer the question; only return a better search query.

Original Question: {state['original_question']}
Previous Search Query: {state['question']}
Reason Previous Answer Was Not Useful: {state.get('usefulness_reason', '')}

Respond ONLY with valid JSON:
{{"rewritten_question": "improved search query"}}"""

        parsed, usage = call_json(prompt)
        rewritten = (parsed.get("rewritten_question") or state["question"]).strip()
        history = state.get("rewritten_questions", []) + [rewritten]
        return {
            "question": rewritten,
            "rewritten_questions": history,
            "revision_attempts": 0,  # reset revisions for the newly retrieved context
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["rewrite_question"],
        }

    # ------------------------------------------------------------------
    # Step 8: Abstention Node (no_answer_found) + Web Scraping Fallback
    # ------------------------------------------------------------------
    def no_answer_found(state: SelfRAGState) -> Dict[str, Any]:
        if not has_documents_fn():
            message = "Please upload a document first."
        else:
            message = (
                "The uploaded documents do not contain the answer to this question."
            )
        return {
            "answer": message,
            "verified_citations": [],
            "abstained": True,
            "trace": state.get("trace", []) + ["no_answer_found"],
        }

    def route_after_no_answer(state: SelfRAGState) -> str:
        # Only run web scraping when documents exist but lacked the answer
        if has_documents_fn():
            return "web_scraping"
        return "END"

    def web_scraping(state: SelfRAGState) -> Dict[str, Any]:
        scraped = _scrape_web(state["original_question"], max_results=3)
        current_time_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        q_lower = state["original_question"].lower()
        is_time_query = any(w in q_lower for w in ("time", "date", "today", "day is it"))

        if not scraped and is_time_query:
            return {
                "answer": (
                    "The uploaded documents do not contain the answer to this question, "
                    f"so I checked the current local date and time: {current_time_str}"
                ),
                "verified_citations": [],
                "used_web_scraping": True,
                "trace": state.get("trace", []) + ["web_scraping"],
            }

        if not scraped:
            fallback_msg = (
                "The uploaded documents do not contain the answer to this question, "
                "so I tried web scraping, but could not fetch any web results right now."
            )
            return {
                "answer": fallback_msg,
                "verified_citations": [],
                "used_web_scraping": True,
                "trace": state.get("trace", []) + ["web_scraping"],
            }

        web_context = "\n\n".join(
            f"[Web {i} | Title: {item['title']} | URL: {item['url']}]\n{item['content']}"
            for i, item in enumerate(scraped, start=1)
        )

        prompt = f"""The uploaded documents do not contain the answer to the user's question, so web scraping was used.
Answer the user's question concisely using the scraped web content below (and current local date/time if the user asks for the current time/date).
Start your response with the exact sentence:
"The uploaded documents do not contain the answer to this question, so I used web scraping to answer it:"

Current Local Date/Time: {current_time_str}

Scraped Web Content:
{web_context}

Question:
{state['original_question']}

Answer:"""

        answer, usage = call_stream_text(prompt)
        prefix = "The uploaded documents do not contain the answer to this question, so I used web scraping to answer it:"
        if not answer.lower().startswith("the uploaded documents do not contain"):
            answer = f"{prefix}\n\n{answer}"

        web_citations = [
            {"source": item["url"], "page": "Web"}
            for item in scraped
            if item.get("url")
        ]

        return {
            "answer": answer,
            "verified_citations": web_citations,
            "used_web_scraping": True,
            "token_usage": _merge_usage(state.get("token_usage", _empty_usage()), usage),
            "trace": state.get("trace", []) + ["web_scraping"],
        }

    # ------------------------------------------------------------------
    # Compile Graph
    # ------------------------------------------------------------------
    builder = StateGraph(SelfRAGState)

    builder.add_node("decide_retrieval", decide_retrieval)
    builder.add_node("generate_direct", generate_direct)
    builder.add_node("retrieve", retrieve)
    builder.add_node("is_relevant", is_relevant)
    builder.add_node("generate_from_context", generate_from_context)
    builder.add_node("is_sup", is_sup)
    builder.add_node("revise_answer", revise_answer)
    builder.add_node("is_use", is_use)
    builder.add_node("rewrite_question", rewrite_question)
    builder.add_node("no_answer_found", no_answer_found)
    builder.add_node("web_scraping", web_scraping)

    builder.add_edge(START, "decide_retrieval")
    builder.add_edge("generate_direct", END)
    builder.add_edge("retrieve", "is_relevant")
    builder.add_edge("generate_from_context", "is_sup")
    builder.add_edge("revise_answer", "is_sup")
    builder.add_edge("rewrite_question", "retrieve")
    builder.add_edge("web_scraping", END)

    builder.add_conditional_edges(
        "no_answer_found",
        route_after_no_answer,
        {
            "web_scraping": "web_scraping",
            "END": END,
        },
    )

    builder.add_conditional_edges(
        "decide_retrieval",
        route_after_decide,
        {
            "retrieve": "retrieve",
            "generate_direct": "generate_direct",
        },
    )
    builder.add_conditional_edges(
        "is_relevant",
        route_after_relevance,
        {
            "generate_from_context": "generate_from_context",
            "rewrite_question": "rewrite_question",
            "no_answer_found": "no_answer_found",
        },
    )
    builder.add_conditional_edges(
        "is_sup",
        route_after_support,
        {
            "accept_answer": "is_use",
            "revise_answer": "revise_answer",
            "no_answer_found": "no_answer_found",
        },
    )
    builder.add_conditional_edges(
        "is_use",
        route_after_useful,
        {
            "END": END,
            "rewrite_question": "rewrite_question",
            "no_answer_found": "no_answer_found",
        },
    )

    return builder.compile()


def run_self_rag(graph_app, query: str) -> tuple[SelfRAGState, Dict[str, float]]:
    """Execute the Self-RAG graph for a query, measure latency, and log the run."""
    start = time.perf_counter()
    initial_state: SelfRAGState = {
        "original_question": query,
        "question": query,
        "need_retrieval": True,
        "retrieval_attempts": 0,
        "revision_attempts": 0,
        "docs": [],
        "relevant_docs": [],
        "relevance_scores": [],
        "answer": "",
        "is_supported": False,
        "grounding_reason": "",
        "is_useful": False,
        "usefulness_reason": "",
        "rewritten_questions": [],
        "verified_citations": [],
        "token_usage": _empty_usage(),
        "trace": [],
        "abstained": False,
        "used_web_scraping": False,
    }

    final_state: SelfRAGState = graph_app.invoke(initial_state)
    total_ms = round((time.perf_counter() - start) * 1000, 2)
    latency_ms = {"total_ms": total_ms}

    log_query_run(final_state, latency_ms)
    return final_state, latency_ms
