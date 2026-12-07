"""DocMind AI Document Tools powered by Gemini 4 Carbon & ReportLab PDF Export."""

import base64
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape

import fitz  # PyMuPDF
import requests
from groq import Groq
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.data_loaders import DataLoader


DEFAULT_GEMINI_MODEL = "gemini-4-carbon"
GEMINI_FALLBACK_MODELS = ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]
GROQ_FALLBACK_MODEL = "openai/gpt-oss-120b"
MAX_TEXT_CHARS_FOR_PROMPT = 350_000  # Fits comfortably within Gemini 4 Carbon's 1M context
MAX_GROQ_CHARS = 14_000


def _repair_json_text(text: str) -> str:
    """Fix common LLM JSON glitches like trailing commas or truncated closing brackets."""
    fixed = re.sub(r",\s*([}\]])", r"\1", text.strip())
    # Close any unclosed string or brackets if output was truncated mid-stream
    in_str = False
    escaped = False
    stack: List[str] = []
    for ch in fixed:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack and stack[-1] == ch:
                stack.pop()
    if in_str:
        fixed += '"'
    if stack:
        fixed = re.sub(r",\s*$", "", fixed)
        fixed += "".join(reversed(stack))
    return re.sub(r",\s*([}\]])", r"\1", fixed)


def _extract_json(text: str) -> Dict[str, Any]:
    """Parse JSON robustly from an LLM response, tolerating fences, trailing commas, and control chars."""
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    elif not cleaned.startswith("{"):
        brace = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace:
            cleaned = brace.group(0)

    decoder = json.JSONDecoder(strict=False)
    for candidate in (
        cleaned,
        re.sub(r",\s*([}\]])", r"\1", cleaned),
        _repair_json_text(cleaned),
    ):
        try:
            obj, _ = decoder.raw_decode(candidate)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return json.loads(cleaned)


def get_pdf_page_count(file_path: str) -> Optional[int]:
    """Return page count for PDF files, or None for non-PDF files."""
    if Path(file_path).suffix.lower() != ".pdf":
        return None
    try:
        with fitz.open(file_path) as doc:
            return len(doc)
    except Exception:
        return None


def extract_document_text(file_path: str) -> Tuple[str, Optional[int]]:
    """Extract page-tagged text from PDF via PyMuPDF, or fallback to DataLoader."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {file_path}")

    if path.suffix.lower() == ".pdf":
        pages_text: List[str] = []
        with fitz.open(str(path)) as pdf_doc:
            page_count = len(pdf_doc)
            for idx, page in enumerate(pdf_doc, start=1):
                txt = page.get_text("text").strip()
                if txt:
                    pages_text.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(pages_text), page_count

    loader = DataLoader()
    docs = loader.load_file(str(path))
    combined = "\n\n".join(
        f"[Section {i + 1}]\n{d.page_content.strip()}"
        for i, d in enumerate(docs)
        if d.page_content.strip()
    )
    return combined, None


def _sample_text_for_groq(text: str, max_chars: int = MAX_GROQ_CHARS) -> str:
    """Keep evenly distributed slices across start/middle/end when falling back to Groq."""
    if len(text) <= max_chars:
        return text
    chunk = max_chars // 3
    mid_start = max(0, (len(text) // 2) - (chunk // 2))
    return (
        text[:chunk]
        + "\n\n...[middle section]...\n\n"
        + text[mid_start : mid_start + chunk]
        + "\n\n...[ending section]...\n\n"
        + text[-chunk:]
    )


def _call_single_gemini_model(
    model: str,
    api_key: str,
    prompt: str,
    pdf_path: Optional[str] = None,
    attach_raw_pdf: bool = False,
) -> Dict[str, Any]:
    """Call a specific Gemini model via REST endpoints and return parsed JSON."""
    parts: List[Dict[str, Any]] = [{"text": prompt}]
    if attach_raw_pdf and pdf_path and Path(pdf_path).suffix.lower() == ".pdf":
        file_bytes = Path(pdf_path).read_bytes()
        if len(file_bytes) <= 15 * 1024 * 1024:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": "application/pdf",
                        "data": base64.b64encode(file_bytes).decode("ascii"),
                    }
                }
            )

    payload = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 32768,
            "responseMimeType": "application/json",
        },
    }

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    resp = requests.post(
        url,
        params={"key": api_key},
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=120,
    )
    if resp.status_code == 200:
        body = resp.json()
        candidates = body.get("candidates", [])
        if candidates:
            cand_parts = candidates[0].get("content", {}).get("parts", [])
            text_out = "".join(p.get("text", "") for p in cand_parts)
            if text_out.strip():
                return _extract_json(text_out)
        raise RuntimeError(f"{model}: empty candidates")

    raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text[:250]}")


def call_llm_for_tool(
    build_prompt_fn,
    doc_text: str,
    pdf_path: Optional[str] = None,
    attach_raw_pdf: bool = False,
) -> Tuple[Dict[str, Any], str]:
    """Try Gemini 4 Carbon first, fall back to free-tier Gemini models, then Groq."""
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    primary_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    errors: List[str] = []

    if gemini_key:
        candidate_models = list(dict.fromkeys([primary_model] + GEMINI_FALLBACK_MODELS))
        full_prompt = build_prompt_fn(doc_text)
        for model in candidate_models:
            try:
                data = _call_single_gemini_model(
                    model=model,
                    api_key=gemini_key,
                    prompt=full_prompt,
                    pdf_path=pdf_path,
                    attach_raw_pdf=attach_raw_pdf,
                )
                return data, model
            except Exception as exc:
                print(f"[DOCMIND] {model} unavailable, trying next fallback: {exc}")
                errors.append(str(exc))

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            groq_client = Groq(api_key=groq_key)
            compact_prompt = build_prompt_fn(_sample_text_for_groq(doc_text))
            completion = groq_client.chat.completions.create(
                model=GROQ_FALLBACK_MODEL,
                messages=[{"role": "user", "content": compact_prompt}],
                temperature=0.3,
                max_completion_tokens=4096,
                top_p=1,
                reasoning_effort="medium",
                stream=False,
            )
            content = completion.choices[0].message.content or "{}"
            return _extract_json(content), f"groq/{GROQ_FALLBACK_MODEL}"
        except Exception as exc:
            print(f"[DOCMIND] Groq fallback failed: {exc}")
            errors.append(f"Groq fallback failed: {exc}")

    raise RuntimeError("All configured models failed: " + " | ".join(errors))


# ---------------------------------------------------------------------------
# ReportLab PDF Generator
# ---------------------------------------------------------------------------

def _safe(text: Any) -> str:
    """Escape XML special characters for ReportLab Paragraph."""
    return escape(str(text or "")).replace("\n", "<br/>")


def _build_pdf_styles():
    styles = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "DocTitle",
            parent=styles["Title"],
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=6,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontSize=9.5,
            leading=13,
            textColor=colors.HexColor("#475569"),
            spaceAfter=12,
        ),
        "h1": ParagraphStyle(
            "SectionH1",
            parent=styles["Heading1"],
            fontSize=14,
            leading=18,
            textColor=colors.HexColor("#1d4ed8"),
            spaceBefore=12,
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "SectionH2",
            parent=styles["Heading2"],
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor("#1e293b"),
            spaceBefore=8,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "BodyTextClean",
            parent=styles["Normal"],
            fontSize=10,
            leading=14.5,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=6,
        ),
        "bullet": ParagraphStyle(
            "BulletClean",
            parent=styles["Normal"],
            fontSize=10,
            leading=14,
            leftIndent=14,
            textColor=colors.HexColor("#1e293b"),
            spaceAfter=4,
        ),
        "formula": ParagraphStyle(
            "FormulaClean",
            parent=styles["Code"],
            fontSize=9.5,
            leading=13,
            leftIndent=12,
            backColor=colors.HexColor("#f1f5f9"),
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=6,
        ),
    }


def _add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8.5)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawRightString(A4[0] - 0.65 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.drawString(0.65 * inch, 0.45 * inch, "Generated by DocMind AI (Gemini 4 Carbon)")
    canvas.restoreState()


def export_summary_pdf(source_name: str, data: Dict[str, Any], output_path: str) -> None:
    st = _build_pdf_styles()
    story = [
        Paragraph(_safe(data.get("title") or f"Document Summary: {source_name}"), st["title"]),
        Paragraph(
            _safe(f"Source: {source_name}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
            st["subtitle"],
        ),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")),
        Spacer(1, 10),
        Paragraph("Overall Summary", st["h1"]),
        Paragraph(_safe(data.get("overall_summary", "")), st["body"]),
    ]

    sections = data.get("sections", [])
    if sections:
        story.append(Paragraph("Chapter & Section-Wise Summary", st["h1"]))
        for sec in sections:
            story.append(Paragraph(_safe(sec.get("heading", "Section")), st["h2"]))
            if sec.get("summary"):
                story.append(Paragraph(_safe(sec["summary"]), st["body"]))
            for pt in sec.get("key_points", []):
                story.append(Paragraph(f"• {_safe(pt)}", st["bullet"]))

    concepts = data.get("important_concepts", [])
    if concepts:
        story.append(Paragraph("Important Concepts", st["h1"]))
        for c in concepts:
            if isinstance(c, dict):
                story.append(Paragraph(f"<b>{_safe(c.get('concept', ''))}:</b> {_safe(c.get('explanation', ''))}", st["bullet"]))
            else:
                story.append(Paragraph(f"• {_safe(c)}", st["bullet"]))

    takeaways = data.get("key_takeaways", [])
    if takeaways:
        story.append(Paragraph("Key Takeaways", st["h1"]))
        for t in takeaways:
            story.append(Paragraph(f"• {_safe(t)}", st["bullet"]))

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)


def export_notes_pdf(source_name: str, data: Dict[str, Any], output_path: str) -> None:
    st = _build_pdf_styles()
    story = [
        Paragraph(_safe(data.get("title") or f"Study Notes: {source_name}"), st["title"]),
        Paragraph(
            _safe(f"Source: {source_name}  |  Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"),
            st["subtitle"],
        ),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")),
        Spacer(1, 10),
    ]

    topics = data.get("topics", [])
    if topics:
        story.append(Paragraph("Topic-Wise Notes", st["h1"]))
        for topic in topics:
            story.append(Paragraph(_safe(topic.get("topic", "Topic")), st["h2"]))
            if topic.get("summary"):
                story.append(Paragraph(_safe(topic["summary"]), st["body"]))
            for bp in topic.get("bullet_points", []):
                story.append(Paragraph(f"• {_safe(bp)}", st["bullet"]))

    definitions = data.get("definitions", [])
    if definitions:
        story.append(Paragraph("Key Definitions", st["h1"]))
        for item in definitions:
            term = item.get("term", "") if isinstance(item, dict) else ""
            defn = item.get("definition", str(item)) if isinstance(item, dict) else str(item)
            story.append(Paragraph(f"<b>{_safe(term)}:</b> {_safe(defn)}", st["bullet"]))

    formulas = data.get("important_formulas", [])
    if formulas:
        story.append(Paragraph("Important Formulas & Equations", st["h1"]))
        for f_item in formulas:
            if isinstance(f_item, dict):
                story.append(Paragraph(f"<b>{_safe(f_item.get('name', 'Formula'))}</b>", st["h2"]))
                if f_item.get("formula"):
                    story.append(Paragraph(_safe(f_item["formula"]), st["formula"]))
                if f_item.get("explanation"):
                    story.append(Paragraph(_safe(f_item["explanation"]), st["body"]))
            else:
                story.append(Paragraph(f"• {_safe(f_item)}", st["bullet"]))

    questions = data.get("important_questions", [])
    if questions:
        story.append(Paragraph("Important Questions for Revision", st["h1"]))
        for idx, q in enumerate(questions, start=1):
            if isinstance(q, dict):
                story.append(Paragraph(f"<b>Q{idx}.</b> {_safe(q.get('question', ''))}", st["body"]))
                if q.get("hint"):
                    story.append(Paragraph(f"<i>Key Answer Point:</i> {_safe(q['hint'])}", st["bullet"]))
            else:
                story.append(Paragraph(f"<b>Q{idx}.</b> {_safe(q)}", st["body"]))

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)


def export_quiz_pdf(source_name: str, data: Dict[str, Any], output_path: str) -> None:
    st = _build_pdf_styles()
    questions = data.get("questions", [])
    story = [
        Paragraph(_safe(data.get("title") or f"Practice Quiz: {source_name}"), st["title"]),
        Paragraph(
            _safe(
                f"Source: {source_name}  |  Questions: {len(questions)}  |  "
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}"
            ),
            st["subtitle"],
        ),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#cbd5e1")),
        Spacer(1, 10),
        Paragraph("Questions", st["h1"]),
    ]

    for idx, q in enumerate(questions, start=1):
        story.append(Paragraph(f"<b>Q{idx}.</b> {_safe(q.get('question', ''))}", st["h2"]))
        options = q.get("options", {})
        for key in ("A", "B", "C", "D"):
            if key in options:
                story.append(Paragraph(f"<b>{key}.</b> {_safe(options[key])}", st["bullet"]))
        story.append(Spacer(1, 4))

    if questions:
        story.append(PageBreak())
        story.append(Paragraph("Answer Key & Explanations", st["h1"]))
        table_rows = [["#", "Correct", "Explanation"]]
        for idx, q in enumerate(questions, start=1):
            table_rows.append(
                [
                    Paragraph(f"<b>{idx}</b>", st["body"]),
                    Paragraph(f"<b>{_safe(q.get('correct_answer', ''))}</b>", st["body"]),
                    Paragraph(_safe(q.get("explanation", "")), st["body"]),
                ]
            )
        tbl = Table(table_rows, colWidths=[0.45 * inch, 0.75 * inch, 5.7 * inch], repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e293b")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
                    ("PADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(tbl)

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    doc.build(story, onFirstPage=_add_page_number, onLaterPages=_add_page_number)


# ---------------------------------------------------------------------------
# High-level Tool Entrypoints
# ---------------------------------------------------------------------------

def _prepare_doc_input(file_path: str) -> Tuple[str, bool, Optional[int]]:
    text, page_count = extract_document_text(file_path)
    attach_raw = len(text.strip()) < 150
    return text[:MAX_TEXT_CHARS_FOR_PROMPT], attach_raw, page_count


def _safe_pdf_filename(source_name: str, suffix: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(source_name).stem).strip("_") or "document"
    stamp = int(time.time())
    return f"{stem}_{suffix}_{stamp}.pdf"


def generate_summary_tool(file_path: str, output_dir: str) -> Dict[str, Any]:
    """Generate a structured chapter/section-wise summary + downloadable PDF."""
    source_name = Path(file_path).name
    doc_text, attach_raw, page_count = _prepare_doc_input(file_path)

    def build_prompt(text_slice: str) -> str:
        return f"""You are DocMind AI, an expert document analyst.
Read the entire document below and produce a comprehensive, well-organized summary.

Document Name: {source_name}
Document Content:
{text_slice}

Respond ONLY with valid JSON matching this exact schema:
{{
  "title": "Concise document summary title",
  "overall_summary": "Detailed 2-3 paragraph executive overview of the entire document",
  "sections": [
    {{
      "heading": "Chapter or Section Title (include page range if visible)",
      "summary": "Clear summary of this section",
      "key_points": ["Important point 1", "Important point 2"]
    }}
  ],
  "important_concepts": [
    {{"concept": "Concept Name", "explanation": "Clear explanation based on the document"}}
  ],
  "key_takeaways": ["Takeaway 1", "Takeaway 2", "Takeaway 3"]
}}"""

    data, model_used = call_llm_for_tool(build_prompt, doc_text, pdf_path=file_path, attach_raw_pdf=attach_raw)
    os.makedirs(output_dir, exist_ok=True)
    out_name = _safe_pdf_filename(source_name, "summary")
    out_path = os.path.join(output_dir, out_name)
    export_summary_pdf(source_name, data, out_path)

    return {
        "tool": "summary",
        "model_used": model_used,
        "source": source_name,
        "pages": page_count,
        "data": data,
        "download_filename": out_name,
        "download_url": f"/download/{out_name}",
    }


def generate_notes_tool(file_path: str, output_dir: str) -> Dict[str, Any]:
    """Generate topic-wise short notes, definitions, formulas, and questions + PDF."""
    source_name = Path(file_path).name
    doc_text, attach_raw, page_count = _prepare_doc_input(file_path)

    def build_prompt(text_slice: str) -> str:
        return f"""You are DocMind AI, an expert academic & technical note-maker.
Read the document below and generate crisp, high-yield study/revision notes strictly grounded in the document.

Document Name: {source_name}
Document Content:
{text_slice}

Respond ONLY with valid JSON matching this exact schema:
{{
  "title": "Study Notes Title",
  "topics": [
    {{
      "topic": "Topic Heading",
      "summary": "Short 2-3 line overview",
      "bullet_points": ["Crisp bullet 1", "Crisp bullet 2"]
    }}
  ],
  "definitions": [
    {{"term": "Key Term", "definition": "Precise definition from the document"}}
  ],
  "important_formulas": [
    {{"name": "Formula / Rule / Reaction Name", "formula": "Exact formula or equation (or 'N/A' if none)", "explanation": "When/how it applies"}}
  ],
  "important_questions": [
    {{"question": "Important exam or review question from this document", "hint": "Short key answer points"}}
  ]
}}"""

    data, model_used = call_llm_for_tool(build_prompt, doc_text, pdf_path=file_path, attach_raw_pdf=attach_raw)
    os.makedirs(output_dir, exist_ok=True)
    out_name = _safe_pdf_filename(source_name, "notes")
    out_path = os.path.join(output_dir, out_name)
    export_notes_pdf(source_name, data, out_path)

    return {
        "tool": "notes",
        "model_used": model_used,
        "source": source_name,
        "pages": page_count,
        "data": data,
        "download_filename": out_name,
        "download_url": f"/download/{out_name}",
    }


def generate_quiz_tool(
    file_path: str,
    output_dir: str,
    num_questions: int = 20,
    difficulty: str = "medium",
) -> Dict[str, Any]:
    """Generate MCQs with answers and explanations + downloadable PDF."""
    num_questions = max(1, min(int(num_questions), 50))
    source_name = Path(file_path).name
    doc_text, attach_raw, page_count = _prepare_doc_input(file_path)

    def build_prompt(text_slice: str) -> str:
        return f"""You are DocMind AI, an expert assessment designer.
Create exactly {num_questions} high-quality {difficulty}-difficulty multiple-choice questions strictly based on the document below.
Cover different sections/pages evenly so the quiz tests thorough understanding.

Document Name: {source_name}
Document Content:
{text_slice}

Respond ONLY with valid JSON matching this exact schema:
{{
  "title": "Quiz Title",
  "questions": [
    {{
      "number": 1,
      "question": "Clear question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "correct_answer": "A",
      "explanation": "Concise explanation referencing why this option is correct based on the document"
    }}
  ]
}}"""

    data, model_used = call_llm_for_tool(build_prompt, doc_text, pdf_path=file_path, attach_raw_pdf=attach_raw)
    os.makedirs(output_dir, exist_ok=True)
    out_name = _safe_pdf_filename(source_name, "quiz")
    out_path = os.path.join(output_dir, out_name)
    export_quiz_pdf(source_name, data, out_path)

    return {
        "tool": "quiz",
        "model_used": model_used,
        "source": source_name,
        "pages": page_count,
        "data": data,
        "download_filename": out_name,
        "download_url": f"/download/{out_name}",
    }


def detect_document_tool_intent(query: str) -> Optional[Dict[str, Any]]:
    """Detect whether a chat prompt explicitly asks to generate a summary, notes, or quiz PDF."""
    q = query.lower()
    if any(k in q for k in ("quiz", "mcq", "multiple choice", "questions from this pdf", "generate questions", "test me")):
        match = re.search(r"\b(\d{1,2})\b", q)
        count = int(match.group(1)) if match else 20
        return {"tool": "quiz", "num_questions": max(1, min(count, 50))}
    if any(k in q for k in ("short notes", "make notes", "study notes", "notes from this pdf", "generate notes", "chapter-wise notes")):
        return {"tool": "notes"}
    if any(k in q for k in ("summarize", "summary of this pdf", "detailed summary", "summarize this")):
        return {"tool": "summary"}
    return None
