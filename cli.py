"""docllama — Local PDF analysis CLI powered by Ollama."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Optional, cast

import numpy as np
import ollama
from rich.console import Console
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.theme import Theme

try:
    import pymupdf
except ImportError:
    try:
        import fitz as pymupdf  # type: ignore
    except ImportError:
        print("Error: pymupdf not installed. Run: pip install pymupdf")
        sys.exit(1)

# ── Theme ─────────────────────────────────────────────────────────────────────

_theme = Theme(
    {
        "info": "bold cyan",
        "ok": "bold green",
        "warn": "bold yellow",
        "err": "bold red",
        "model": "bold magenta",
        "user": "bold cyan",
    }
)
console = Console(theme=_theme, highlight=False)

# ── Constants ─────────────────────────────────────────────────────────────────

VERSION = "0.1.0"
EMBED_MODEL = "nomic-embed-text"
OCR_MODEL = "glm-ocr"

# Pages with fewer than this many characters are treated as scanned images
MIN_TEXT_CHARS = 50

# Text chunking
CHUNK_WORDS = 400  # target words per chunk
OVERLAP_WORDS = 60  # word overlap between consecutive chunks

# RAG retrieval
TOP_K = 5  # chunks retrieved per query
EMBED_BATCH = 20  # chunks per embedding API call

# Conversation history
# Each "exchange" = 1 user turn + 1 assistant turn (2 messages).
# 10 exchanges × ~290 tokens avg ≈ 2900 tokens of history.
# Combined with 5 retrieved chunks (~2650 tokens) this sits well
# within the 8k context window set for all models.
DEFAULT_HISTORY_EXCHANGES = 10

CACHE_DIR = ".docllama_cache"

MODEL_INFO: dict[str, str] = {
    "docs": "mistral-nemo   — document reasoning",
    "think": "phi4           — deep step-by-step reasoning",
    "coder": "qwen2.5-coder  — code & programming",
    "chat": "gemma3:4b      — general conversation",
    "translator": "qwen2.5        — multilingual translation",
}

# ── PDF utilities ─────────────────────────────────────────────────────────────


def _open(path: Path) -> pymupdf.Document:
    try:
        return pymupdf.open(str(path))
    except Exception as exc:
        console.print(f"[err]✗ Cannot open PDF:[/err] {exc}")
        sys.exit(1)


def pdf_page_count(path: Path) -> int:
    with _open(path) as doc:
        return doc.page_count


def detect_pdf(path: Path) -> tuple[str, list[int]]:
    """
    Inspect each page and decide whether it has selectable text.

    Returns
    -------
    kind : 'text' | 'scanned' | 'mixed'
    scanned_pages : list of 0-based page indices that need OCR
    """
    with _open(path) as doc:
        total = doc.page_count
        scanned = [
            i
            for i, page in enumerate(doc)
            if len(page.get_text().strip()) < MIN_TEXT_CHARS
        ]

    if not scanned:
        return "text", []
    if len(scanned) == total:
        return "scanned", scanned
    return "mixed", scanned


def extract_text(path: Path, skip: set[int]) -> dict[int, str]:
    """Direct text extraction for non-scanned pages."""
    result: dict[int, str] = {}
    with _open(path) as doc:
        for i, page in enumerate(doc):
            if i not in skip:
                text = page.get_text().strip()
                if text:
                    result[i] = text
    return result


def render_page_b64(path: Path, page_num: int, dpi: int) -> str:
    """Render a single page to a base64-encoded PNG for OCR."""
    with _open(path) as doc:
        pix = doc[page_num].get_pixmap(dpi=dpi)
        return base64.b64encode(pix.tobytes("png")).decode()


# ── OCR ───────────────────────────────────────────────────────────────────────


def ocr_page(path: Path, page_num: int, dpi: int) -> str:
    """Run glm-ocr on a single rendered page and return the extracted text."""
    img = render_page_b64(path, page_num, dpi)
    resp = ollama.chat(
        model=OCR_MODEL,
        messages=[{"role": "user", "content": "Text Recognition:", "images": [img]}],
    )
    if isinstance(resp, dict):
        return cast(str, resp["message"].get("content") or "")
    return cast(str, resp.message.content or "")


# ── Chunking ──────────────────────────────────────────────────────────────────


def chunk_text(text: str) -> list[str]:
    """Split text into overlapping word-count chunks."""
    words = text.split()
    chunks: list[str] = []
    i = 0
    while i < len(words):
        end = min(i + CHUNK_WORDS, len(words))
        chunk = " ".join(words[i:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end == len(words):
            break
        i += CHUNK_WORDS - OVERLAP_WORDS
    return chunks


# ── Embeddings ────────────────────────────────────────────────────────────────


def embed_texts(texts: list[str]) -> list[list[float]]:
    resp = ollama.embed(model=EMBED_MODEL, input=texts)
    raw = resp["embeddings"] if isinstance(resp, dict) else resp.embeddings
    return [cast(list[float], list(vec)) for vec in raw]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / (denom + 1e-10))


def retrieve(
    query: str,
    chunks: list[str],
    embeddings: list[list[float]],
) -> list[str]:
    """Embed query and return the TOP_K most semantically similar chunks."""
    q_emb = embed_texts([query])[0]
    ranked = sorted(
        range(len(embeddings)),
        key=lambda i: cosine_similarity(q_emb, embeddings[i]),
        reverse=True,
    )
    return [chunks[i] for i in ranked[:TOP_K]]


# ── Cache ─────────────────────────────────────────────────────────────────────


def get_cache_path(pdf: Path) -> Path:
    """Return a path to the JSON cache file, keyed by the PDF's MD5 hash."""
    file_hash = hashlib.md5(pdf.read_bytes()).hexdigest()[:10]
    cache_dir = pdf.parent / CACHE_DIR
    cache_dir.mkdir(exist_ok=True)
    return cache_dir / f"{pdf.stem}_{file_hash}.json"


def load_cache(path: Path) -> Optional[dict[str, Any]]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def save_cache(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


# ── Model checks ──────────────────────────────────────────────────────────────


def get_installed_models() -> set[str]:
    try:
        resp = ollama.list()
        models = resp.get("models", []) if isinstance(resp, dict) else resp.models
        names: set[str] = set()
        for m in models:
            if isinstance(m, dict):
                name = m.get("model") or m.get("name", "")
            else:
                name = getattr(m, "model", "") or getattr(m, "name", "")
            if name:
                names.add(name)
                names.add(name.split(":")[0])  # bare name without tag
        return names
    except Exception:
        return set()


def ensure_model(name: str, role: str) -> None:
    installed = get_installed_models()
    if name not in installed and f"{name}:latest" not in installed:
        console.print(
            f"[err]✗ {role} model '[bold]{name}[/bold]' is not installed.[/err]"
        )
        console.print(f"  Pull it with: [bold]ollama pull {name}[/bold]")
        sys.exit(1)


# ── Pipeline ──────────────────────────────────────────────────────────────────


def process_pdf(
    pdf: Path,
    dpi: int,
    no_cache: bool,
) -> tuple[list[str], list[list[float]]]:
    """
    Full pipeline:
      detect → extract / OCR → chunk → embed → cache

    Returns (chunks, embeddings) ready for RAG retrieval.
    """
    cache_path = get_cache_path(pdf)

    # ── Cache hit ──────────────────────────────────────────────────────────────
    if not no_cache:
        cached = load_cache(cache_path)
        if cached:
            n = len(cached["chunks"])
            console.print(f"[ok]✓ Loaded from cache[/ok] ({n} chunks)\n")
            return cached["chunks"], cached["embeddings"]

    total = pdf_page_count(pdf)

    # ── 1. Detect ──────────────────────────────────────────────────────────────
    console.print("[info]→[/info] Analysing PDF...")
    kind, scanned_idx = detect_pdf(pdf)
    scanned_set = set(scanned_idx)

    labels = {
        "text": f"[ok]text-based[/ok] ({total} pages — direct extraction)",
        "scanned": f"[warn]scanned[/warn] ({total} pages — OCR required)",
        "mixed": f"[warn]mixed[/warn] ({len(scanned_idx)}/{total} pages need OCR, rest are text)",
    }
    console.print(f"  Type: {labels[kind]}")

    pages: dict[int, str] = {}

    # ── 2a. Direct text extraction ────────────────────────────────────────────
    if kind != "scanned":
        pages.update(extract_text(pdf, scanned_set))

    # ── 2b. OCR for scanned pages ─────────────────────────────────────────────
    if kind in ("scanned", "mixed"):
        to_ocr = list(range(total)) if kind == "scanned" else scanned_idx
        ensure_model(OCR_MODEL, "OCR")
        console.print(
            f"[info]→[/info] Running OCR with [bold]{OCR_MODEL}[/bold] at {dpi} DPI..."
        )

        with Progress(
            SpinnerColumn(),
            TextColumn("  [warn]{task.description}[/warn]"),
            BarColumn(bar_width=32),
            TextColumn("[dim]{task.completed}/{task.total} pages[/dim]"),
            console=console,
        ) as prog:
            task = prog.add_task("starting...", total=len(to_ocr))
            for page_num in to_ocr:
                prog.update(task, description=f"page {page_num + 1} / {total}")
                pages[page_num] = ocr_page(pdf, page_num, dpi)
                prog.advance(task)

    # ── 3. Assemble and chunk ─────────────────────────────────────────────────
    console.print("[info]→[/info] Chunking text...")
    full_text = "\n\n".join(f"[Page {i + 1}]\n{pages[i]}" for i in sorted(pages))
    chunks = chunk_text(full_text)
    console.print(
        f"  [ok]{len(chunks)} chunks[/ok] ({CHUNK_WORDS} words each, {OVERLAP_WORDS} overlap)"
    )

    # ── 4. Embed ──────────────────────────────────────────────────────────────
    ensure_model(EMBED_MODEL, "Embedding")
    console.print(f"[info]→[/info] Embedding with [bold]{EMBED_MODEL}[/bold]...")

    all_embeddings: list[list[float]] = []
    with Progress(
        SpinnerColumn(),
        TextColumn("  [info]{task.description}[/info]"),
        BarColumn(bar_width=32),
        TextColumn("[dim]{task.completed}/{task.total} chunks[/dim]"),
        console=console,
    ) as prog:
        task = prog.add_task("starting...", total=len(chunks))
        for i in range(0, len(chunks), EMBED_BATCH):
            batch = chunks[i : i + EMBED_BATCH]
            prog.update(task, description=f"batch {i // EMBED_BATCH + 1}")
            all_embeddings.extend(embed_texts(batch))
            prog.advance(task, len(batch))

    # ── 5. Cache ──────────────────────────────────────────────────────────────
    save_cache(cache_path, {"chunks": chunks, "embeddings": all_embeddings})
    console.print(f"[ok]✓ Embeddings cached[/ok] → {cache_path}\n")

    return chunks, all_embeddings


# ── Interactive chat loop ─────────────────────────────────────────────────────


def chat_loop(
    model: str,
    pdf: Path,
    chunks: list[str],
    embeddings: list[list[float]],
    history_exchanges: int = DEFAULT_HISTORY_EXCHANGES,
) -> None:
    """RAG-powered interactive Q&A session over the processed document."""
    info = MODEL_INFO.get(model, model)
    console.print(
        Panel(
            f"[ok]Document :[/ok] {pdf.name}\n"
            f"[model]Model    :[/model] {model}  [dim]({info})[/dim]\n"
            f"[info]Chunks   :[/info] {len(chunks)}\n\n"
            "[dim]Ask anything about the document.\n"
            "Type [bold]exit[/bold] or press Ctrl+C to quit.[/dim]",
            title="[bold]● docllama[/bold]",
            border_style="blue",
        )
    )

    # Maintain a rolling window of the last N clean exchanges.
    # Stored messages are clean (no injected context) so they stay compact.
    history: list[dict[str, Any]] = []
    max_messages = history_exchanges * 2  # user + assistant per exchange

    while True:
        try:
            query = Prompt.ask("\n[bold cyan]You[/bold cyan]")
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        q = query.strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q", ":q"}:
            console.print("[dim]Goodbye.[/dim]")
            break

        # Retrieve relevant context
        relevant = retrieve(q, chunks, embeddings)
        context = "\n\n---\n\n".join(relevant)

        # Inject retrieved context into the user message.
        # History stores clean messages so the window stays compact.
        user_msg_with_context = (
            f'The following are relevant excerpts from "{pdf.name}".\n'
            f"Use them to answer the question. "
            f"If the answer is not present in the excerpts, say so clearly.\n\n"
            f"=== Document excerpts ===\n{context}\n=== End of excerpts ===\n\n"
            f"Question: {q}"
        )

        messages = history[-max_messages:] + [
            {"role": "user", "content": user_msg_with_context}
        ]

        console.print("\n[bold magenta]Assistant[/bold magenta]")

        response_text = ""
        try:
            stream = ollama.chat(model=model, messages=messages, stream=True)
            for event in stream:
                if isinstance(event, dict):
                    raw_token = event.get("message", {}).get("content")
                    token = raw_token if raw_token is not None else ""
                else:
                    raw_token = event.message.content
                    token = raw_token if raw_token is not None else ""
                response_text += token
                if token:
                    console.print(token, end="", markup=False)
            console.print()  # newline after streamed response
        except ollama.ResponseError as exc:
            console.print(f"\n[err]Model error:[/err] {exc}")
            continue
        except Exception as exc:
            console.print(f"\n[err]Unexpected error:[/err] {exc}")
            continue

        # Store the clean exchange (without injected context)
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": response_text})


# ── Argument parser & entry point ────────────────────────────────────────────

_USAGE = f"""\
[bold]docllama[/bold] v{VERSION} — Local PDF analysis powered by Ollama

[bold]Usage:[/bold]
  docllama [cyan]<model>[/cyan] [yellow]<pdf>[/yellow] [[dim]--no-cache[/dim]] [[dim]--dpi N[/dim]]

[bold]Built-in models:[/bold]
  [cyan]docs[/cyan]         mistral-nemo   — document Q&A and reasoning
  [cyan]think[/cyan]        phi4           — deep step-by-step reasoning
  [cyan]coder[/cyan]        qwen2.5-coder  — code-heavy documents
  [cyan]chat[/cyan]         gemma3:4b      — general conversation
  [cyan]translator[/cyan]   qwen2.5        — multilingual documents
  (any raw Ollama model name also works)

[bold]Options:[/bold]
  [dim]--no-cache[/dim]      Force full re-processing, ignoring any cached embeddings
  [dim]--dpi N[/dim]         OCR render resolution (default: 200 — raise to 300 for dense text)
  [dim]--history N[/dim]     Conversation exchanges to keep in context (default: 10)

[bold]Examples:[/bold]
  docllama docs     annual_report.pdf
  docllama think    research_paper.pdf
  docllama think    blurry_scan.pdf --dpi 300
  docllama translator french_contract.pdf --no-cache

[bold]Cache:[/bold]
  Embeddings are stored in [yellow].docllama_cache/[/yellow] next to the PDF.
  Re-opening the same file is instant — no re-processing needed.
"""


def main() -> None:
    parser = argparse.ArgumentParser(prog="docllama", add_help=False)
    parser.add_argument("model", nargs="?", default=None)
    parser.add_argument("pdf", nargs="?", default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument(
        "--history",
        type=int,
        default=DEFAULT_HISTORY_EXCHANGES,
        help=f"Number of exchanges to keep in context (default: {DEFAULT_HISTORY_EXCHANGES})",
    )
    parser.add_argument("-h", "--help", action="store_true")
    parser.add_argument("-v", "--version", action="store_true")
    args = parser.parse_args()

    if args.version:
        console.print(f"docllama {VERSION}")
        sys.exit(0)

    if args.help or not args.model or not args.pdf:
        console.print(Panel(_USAGE, border_style="blue", expand=False))
        sys.exit(0 if args.help else 1)

    # ── Validate PDF path ──────────────────────────────────────────────────────
    pdf = Path(args.pdf).expanduser().resolve()
    if not pdf.exists():
        console.print(f"[err]✗ File not found:[/err] {pdf}")
        sys.exit(1)
    if pdf.suffix.lower() != ".pdf":
        console.print(f"[err]✗ Expected a .pdf file:[/err] {pdf}")
        sys.exit(1)

    # ── Check Ollama is reachable ──────────────────────────────────────────────
    try:
        ollama.list()
    except Exception:
        console.print("[err]✗ Cannot connect to Ollama. Is the service running?[/err]")
        console.print("  Start it with: [bold]sudo systemctl start ollama[/bold]")
        sys.exit(1)

    # ── Validate chat model ────────────────────────────────────────────────────
    model = args.model
    ensure_model(model, "Chat")

    console.print(
        f"\n[bold]docllama[/bold] — "
        f"[yellow]{pdf.name}[/yellow] → [model]{model}[/model]\n"
    )

    # ── Run pipeline then chat ────────────────────────────────────────────────
    chunks, embeddings = process_pdf(pdf, dpi=args.dpi, no_cache=args.no_cache)
    chat_loop(model, pdf, chunks, embeddings, history_exchanges=args.history)


if __name__ == "__main__":
    main()
