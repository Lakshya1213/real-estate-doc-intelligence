"""Visualize the compiled Adaptive Corrective Self-RAG LangGraph."""

import os
from src.self_rag import build_self_rag_graph


class _DummyGroq:
    """Placeholder client so the graph can be built and inspected offline."""


def main():
    graph = build_self_rag_graph(
        groq_client=_DummyGroq(),
        retriever_fn=lambda _q: [],
        has_documents_fn=lambda: False,
    )
    drawable = graph.get_graph()

    mermaid_code = drawable.draw_mermaid()

    # 1. Save raw Mermaid definition
    mmd_path = "self_rag_graph.mmd"
    with open(mmd_path, "w", encoding="utf-8") as f:
        f.write(mermaid_code)
    print(f"[INFO] Saved Mermaid definition to {os.path.abspath(mmd_path)}")

    # 2. Save standalone HTML viewer (open in any browser)
    html_path = "self_rag_graph.html"
    html_content = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>Adaptive Corrective Self-RAG Graph</title>
  <style>
    body {{
      margin: 0;
      padding: 32px;
      font-family: 'Segoe UI', sans-serif;
      background: #0f172a;
      color: #e2e8f0;
      display: flex;
      flex-direction: column;
      align-items: center;
    }}
    h1 {{
      margin-bottom: 8px;
      font-size: 24px;
    }}
    p {{
      color: #94a3b8;
      margin-bottom: 24px;
    }}
    .graph-card {{
      background: #ffffff;
      border-radius: 16px;
      padding: 24px;
      box-shadow: 0 12px 30px rgba(0, 0, 0, 0.4);
      max-width: 95vw;
      overflow: auto;
    }}
  </style>
</head>
<body>
  <h1>Adaptive Corrective Self-RAG Graph</h1>
  <p>Generated directly from <code>src/self_rag.py</code></p>
  <div class="graph-card">
    <pre class="mermaid">
{mermaid_code}
    </pre>
  </div>
  <script type="module">
    import mermaid from 'https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs';
    mermaid.initialize({{ startOnLoad: true }});
  </script>
</body>
</html>
"""
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    print(f"[INFO] Saved HTML graph viewer to {os.path.abspath(html_path)}")

    # 3. Try saving PNG via mermaid.ink (requires internet access)
    png_path = "self_rag_graph.png"
    try:
        drawable.draw_mermaid_png(output_file_path=png_path)
        print(f"[INFO] Saved PNG diagram to {os.path.abspath(png_path)}")
    except Exception as exc:
        print(f"[INFO] Skipped PNG export ({exc}). Open {html_path} in a browser to view the graph.")

    # 4. Print ASCII diagram if grandalf is available
    try:
        print("\n--- ASCII GRAPH ---")
        drawable.print_ascii()
    except Exception:
        print("\n--- MERMAID SOURCE ---")
        print(mermaid_code)


if __name__ == "__main__":
    main()
