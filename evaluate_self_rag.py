"""Step 10: Compare Baseline Linear RAG vs. Adaptive Corrective Self-RAG on CPU."""

import os
import time
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.self_rag import build_self_rag_graph, run_self_rag
from src.vectorstore import FaissVectorStore

load_dotenv(override=True)

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RETRIEVAL_K = 6
TOP_K = 3
SIMILARITY_THRESHOLD = 0.68

embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
reranker = CrossEncoder(RERANK_MODEL_NAME, device="cpu")
vector_store = FaissVectorStore("faiss_store")
vector_store.load()

groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))


def retrieve_and_rerank(query: str, top_k: int = TOP_K):
    results = vector_store.search(query, top_k=RETRIEVAL_K)
    if not results:
        return []
    pairs = [[query, doc["text"]] for doc in results]
    scores = reranker.predict(pairs, batch_size=16)
    for doc, score in zip(results, scores):
        doc["rerank_score"] = float(score)
    results.sort(key=lambda x: x["rerank_score"], reverse=True)
    return results[:top_k]


def semantic_similarity(text_a: str, text_b: str) -> float:
    emb_a = embedding_model.encode(text_a, normalize_embeddings=True)
    emb_b = embedding_model.encode(text_b, normalize_embeddings=True)
    return float(np.dot(emb_a, emb_b))


def check_recall_and_mrr(expected_answer: str, docs: list, k: int = TOP_K):
    recall_hit = 0
    mrr = 0.0
    for i, doc in enumerate(docs[:k]):
        if semantic_similarity(expected_answer, doc.get("text", "")) > SIMILARITY_THRESHOLD:
            recall_hit = 1
            mrr = 1.0 / (i + 1)
            break
    return recall_hit, mrr


def baseline_rag(query: str):
    start = time.perf_counter()
    docs = retrieve_and_rerank(query, top_k=TOP_K)
    context = "\n\n".join(
        f"Source: {d.get('source')} | Page: {d.get('page')}\n{d.get('text', '')[:500]}"
        for d in docs
    )
    prompt = f"Use ONLY the provided context.\n\nContext:\n{context}\n\nQuestion:\n{query}\n\nAnswer:"
    completion = groq_client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_completion_tokens=1024,
        stream=False,
    )
    answer = (completion.choices[0].message.content or "").strip()
    latency_ms = (time.perf_counter() - start) * 1000
    return answer, docs, latency_ms


# Replace with domain-specific Q&A pairs matching your uploaded PDFs
evaluation_data = [
    {
        "query": "Why is agriculture important for India's economy?",
        "expected_answer": "Agriculture is important because it ensures food security, provides employment, and supports rural livelihoods.",
    },
    {
        "query": "What is the purpose of e-NAM?",
        "expected_answer": "e-NAM is a digital agricultural market platform for transparent price discovery and trading.",
    },
    {
        "query": "What does MSP aim to provide to farmers?",
        "expected_answer": "Minimum Support Price provides price support and income stability to farmers.",
    },
]


def main():
    self_rag_graph = build_self_rag_graph(
        groq_client=groq_client,
        retriever_fn=lambda q: retrieve_and_rerank(q, TOP_K),
        has_documents_fn=lambda: vector_store.index is not None,
    )

    base_recalls, base_mrrs, base_correct, base_latencies = [], [], [], []
    sr_recalls, sr_mrrs, sr_correct, sr_support, sr_abstain, sr_latencies, sr_tokens = (
        [], [], [], [], [], [], []
    )

    for item in evaluation_data:
        query = item["query"]
        expected = item["expected_answer"]

        b_ans, b_docs, b_ms = baseline_rag(query)
        b_rec, b_mrr = check_recall_and_mrr(expected, b_docs)
        b_sim = semantic_similarity(expected, b_ans)
        base_recalls.append(b_rec)
        base_mrrs.append(b_mrr)
        base_correct.append(1 if b_sim >= 0.60 else 0)
        base_latencies.append(b_ms)

        state, lat = run_self_rag(self_rag_graph, query)
        s_docs = state.get("relevant_docs") or state.get("docs", [])
        s_rec, s_mrr = check_recall_and_mrr(expected, s_docs)
        s_sim = semantic_similarity(expected, state.get("answer", ""))
        sr_recalls.append(s_rec)
        sr_mrrs.append(s_mrr)
        sr_correct.append(1 if s_sim >= 0.60 else 0)
        sr_support.append(1 if state.get("is_supported") else 0)
        sr_abstain.append(1 if state.get("abstained") else 0)
        sr_latencies.append(lat["total_ms"])
        sr_tokens.append(state.get("token_usage", {}).get("total_tokens", 0))

    print("\n=== BASELINE LINEAR RAG ===")
    print(f"Recall@{TOP_K}:        {np.mean(base_recalls):.3f}")
    print(f"MRR@{TOP_K}:           {np.mean(base_mrrs):.3f}")
    print(f"Answer Correctness: {np.mean(base_correct):.3f}")
    print(f"Avg Latency (ms):  {np.mean(base_latencies):.2f}")

    print("\n=== ADAPTIVE CORRECTIVE SELF-RAG ===")
    print(f"Recall@{TOP_K}:        {np.mean(sr_recalls):.3f}")
    print(f"MRR@{TOP_K}:           {np.mean(sr_mrrs):.3f}")
    print(f"Answer Correctness: {np.mean(sr_correct):.3f}")
    print(f"Faithfulness Rate: {np.mean(sr_support):.3f}")
    print(f"Abstention Rate:   {np.mean(sr_abstain):.3f}")
    print(f"Avg Latency (ms):  {np.mean(sr_latencies):.2f}")
    print(f"Avg Total Tokens:  {np.mean(sr_tokens):.1f}")


if __name__ == "__main__":
    main()
