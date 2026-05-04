# docllama

A local CLI tool for analysing PDF documents using [Ollama](https://ollama.com) models.
It automatically detects whether a PDF has selectable text or is a scanned image, runs
OCR only when needed, embeds the content with a dedicated embedding model, and opens an
interactive RAG-powered Q&A session — all fully offline, no cloud involved.

---

## Requirements

### System
- Linux (tested on Arch with systemd)
- [Ollama](https://ollama.com) installed and running (`sudo systemctl start ollama`)
- Python ≥ 3.10

### Ollama models
The following models must be pulled before use:

| Purpose | Model | Pull command |
|---|---|---|
| Embeddings | `nomic-embed-text` | `ollama pull nomic-embed-text` |
| OCR (scanned PDFs only) | `glm-ocr` | `ollama pull glm-ocr` |
| Document Q&A | `docs` (mistral-nemo) | pre-configured |
| Deep reasoning | `think` (phi4) | pre-configured |
| Code documents | `coder` (qwen2.5-coder:7b) | pre-configured |
| General chat | `chat` (gemma3:4b) | pre-configured |
| Translation | `translator` (qwen2.5:7b-instruct) | pre-configured |

`nomic-embed-text` and `glm-ocr` are always required regardless of which chat model
you choose. The five named chat models (`docs`, `think`, etc.) are custom Modelfiles
configured with tuned system prompts and parameters — see the Ollama setup notes.

---

## Installation

The package lives at `~/.local/share/docllama/` and is installed as an editable pip
package, meaning the source and the installed command stay in sync.

```
pip install -e ~/.local/share/docllama
```

The `docllama` command is placed in `~/.local/bin/`. Make sure that is on your PATH:

```
# Add to ~/.bashrc or ~/.zshrc
export PATH="$HOME/.local/bin:$PATH"

# Apply immediately in current session
source ~/.bashrc
```

---

## Usage

```
docllama <model> <pdf> [--no-cache] [--dpi N] [--history N]
```

### Arguments

| Argument | Description |
|---|---|
| `model` | Which Ollama model to use for Q&A (see table below) |
| `pdf` | Path to the PDF file to analyse |

### Options

| Flag | Default | Description |
|---|---|---|
| `--no-cache` | off | Force full re-processing even if embeddings are already cached |
| `--dpi N` | `200` | Resolution used to render scanned pages before OCR. Raise to `300` for dense or blurry text |
| `--history N` | `10` | Number of conversation exchanges to keep in the context window |

### Examples

```
# Analyse a report with the document-reasoning model
docllama docs annual_report.pdf

# Deep reasoning over a research paper
docllama think research_paper.pdf

# Blurry scan — use higher DPI for better OCR quality
docllama think bad_scan.pdf --dpi 300

# Force re-embedding after the PDF has changed
docllama docs updated_report.pdf --no-cache

# Long session with phi4 (16k context — can handle more history)
docllama think paper.pdf --history 20

# Multilingual document
docllama translator french_contract.pdf
```

---

## Models

Each model is a custom Ollama Modelfile with a tuned system prompt, temperature, and
context length. Use the short name shown below.

| Name | Base model | Best for | Temperature | Context |
|---|---|---|---|---|
| `docs` | mistral-nemo | Long documents, Q&A, summarisation, contracts | 0.3 | 16 384 |
| `think` | phi4 | Multi-step reasoning, math, argument analysis | 0.4 | 16 384 |
| `coder` | qwen2.5-coder:7b | Source code, technical docs, config files | 0.2 | 8 192 |
| `chat` | gemma3:4b | General conversation, quick questions | 0.7 | 4 096 |
| `translator` | qwen2.5:7b-instruct | Documents in foreign languages (100+ languages) | 0.1 | 8 192 |

You can also pass any raw model name installed in Ollama (e.g. `docllama phi4 file.pdf`),
though it will use that model's default system prompt rather than a tuned one.

---

## How it works

Every PDF goes through up to five steps on first run:

```
1. DETECT
   Each page is checked for selectable text (< 50 chars → treated as a scanned image).
   Result: "text" | "scanned" | "mixed"

2. EXTRACT
   Text pages  → pymupdf direct extraction (instant, no model needed)
   Scanned pages → rendered to PNG at the given DPI → passed to glm-ocr

3. CHUNK
   The full extracted text is split into overlapping 400-word chunks
   with a 60-word overlap so no information is lost at boundaries.
   Each chunk is prefixed with its page number: "[Page N]"

4. EMBED
   Every chunk is embedded with nomic-embed-text in batches of 20.
   This produces a 768-dimensional vector for each chunk.

5. CACHE
   All chunks and their embedding vectors are saved to
   .docllama_cache/<filename>_<md5>.json next to the PDF.
   The MD5 is computed from the file's content, so if the PDF changes
   the old cache is ignored and a fresh one is created.
```

On every subsequent run the cache is loaded directly and steps 1–5 are skipped entirely.

### Q&A session (RAG loop)

Once the document is processed, the interactive session works as follows for each query:

```
1. Embed the query with nomic-embed-text
2. Rank all chunks by cosine similarity to the query vector
3. Take the top 5 most relevant chunks
4. Inject those chunks as context into the user message sent to the model
5. Prepend the last N clean exchanges as conversation history
6. Stream the model's response token by token
7. Store the clean exchange (without injected context) in history
```

The history window is rolling: only the last `--history` exchanges (default 10) are kept,
so the context window never overflows regardless of session length.

---

## Cache

Embedding files are stored at:
```
<directory containing the PDF>/.docllama_cache/<pdf_stem>_<md5[:10]>.json
```

Each cache file contains:
- `chunks`: list of text strings
- `embeddings`: list of 768-float vectors (one per chunk)

The cache key is the first 10 characters of the PDF's MD5 hash. If you modify the PDF
and run docllama again, a new cache file is created automatically (the old one is
left behind and can be safely deleted).

To force a rebuild without deleting the cache file, use `--no-cache`.

---

## Context window budgeting

Understanding how tokens are spent helps tune `--history` and `--dpi`:

| Component | Approximate tokens |
|---|---|
| 5 retrieved chunks × 400 words | ~2 650 |
| System prompt (from Modelfile) | ~150–300 |
| Context injection overhead | ~80 |
| 10 history exchanges × ~290 tokens avg | ~2 900 |
| Current query | ~30–100 |
| **Total (typical)** | **~5 900 / 8 192** |

`docs` and `think` have 16 384 token contexts, so `--history 20` is comfortable.
`chat` has 4 096 tokens — keep history at 3–5 for that model.

---

## Troubleshooting

**`docllama: command not found`**
`~/.local/bin` is not on PATH. Add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc`
and run `source ~/.bashrc`.

**`✗ Cannot connect to Ollama`**
The Ollama service is not running. Start it with `sudo systemctl start ollama`.

**`✗ OCR model 'glm-ocr' is not installed`**
Run `ollama pull glm-ocr`. Only needed for scanned PDFs.

**OCR output is garbled or incomplete**
Try raising the render resolution: `--dpi 300`. Very low-quality scans may still produce
poor results — glm-ocr works best on clean 200–300 DPI images.

**Model gives answers not grounded in the document**
This usually means the relevant information is in a part of the document that was not
retrieved. The retrieval picks the top 5 chunks by semantic similarity — if the question
is phrased very differently from the document's language, relevant chunks may be missed.
Try rephrasing the question using words that appear in the document.

**Responses are very slow**
This machine uses CPU-only inference (Intel Iris Xe, no dedicated GPU). Large models
like `phi4` (9 GB) and `mistral-nemo` (7 GB) are slow on CPU. `chat` (gemma3:4b, 3.3 GB)
is the fastest option.

---

## File structure

```
~/.local/share/docllama/
├── pyproject.toml          # package metadata and entry point
├── README.md               # this file
├── ARCHITECTURE.md         # technical internals and LLM reference
└── docllama/
    ├── __init__.py         # package version
    └── cli.py              # entire application (single-file)
```
