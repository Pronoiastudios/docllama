# docllama — Architecture & Technical Reference

This document is intended for technical readers and future LLM-assisted development.
It covers every design decision, all tunable constants, every function's purpose and
contract, known limitations, and guidance on how to extend the codebase.

---

## Project layout

```
~/.local/share/docllama/
├── pyproject.toml          # PEP 517 build config; defines the `docllama` entry point
├── README.md               # user-facing documentation
├── ARCHITECTURE.md         # this file
└── docllama/
    ├── __init__.py         # exposes __version__ = "0.1.0"
    └── cli.py              # entire application — all logic lives here
```

The project is installed as an editable package (`pip install -e .`). The `docllama`
command is a thin wrapper that calls `docllama.cli:main`. There is intentionally no
further module split: the application is small enough that a single well-sectioned file
is easier to navigate than a package of five small modules.

---

## Runtime environment

- **OS**: Linux (Arch), systemd-managed Ollama service
- **Hardware**: Intel i7-1260P, 16 GB RAM, Intel Iris Xe (integrated GPU — no VRAM)
- **Inference**: CPU-only. All models run on system RAM, no CUDA/ROCm.
- **Ollama version**: 0.22.1
- **Python**: ≥ 3.10 (uses `match`-free but uses `tuple[...]` type hints which need 3.10+)

The Ollama service is configured via a systemd drop-in at
`/etc/systemd/system/ollama.service.d/override.conf` with:
- `OLLAMA_MAX_LOADED_MODELS=1` — only one model in RAM at a time (essential for 16 GB)
- `OLLAMA_KEEP_ALIVE=10m` — model stays warm for 10 minutes after last use
- `OLLAMA_NUM_THREAD=12` — leaves 4 threads for the OS
- `OLLAMA_CONTEXT_LENGTH=8192` — global default (individual Modelfiles override this)

---

## Dependencies

| Package | Version | Role |
|---|---|---|
| `pymupdf` | ≥ 1.24 | PDF parsing, text extraction, page rendering. Import alias: `pymupdf` (older versions used `fitz`) |
| `ollama` | ≥ 0.4 | Python client for the Ollama HTTP API. Used for chat, embed, and list. |
| `numpy` | ≥ 1.26 | Cosine similarity computation over embedding vectors |
| `rich` | ≥ 13.0 | Terminal output: themed console, progress bars, panels, prompt |

The code defensively handles both the old `fitz` import name and the new `pymupdf` name,
and both dict-style and object-style responses from the `ollama` library (the API changed
between minor versions).

---

## Constants reference

All constants are defined at the top of `cli.py`. Changing them does not require
reinstallation (editable install reads the source directly).

| Constant | Default | Effect |
|---|---|---|
| `VERSION` | `"0.1.0"` | Shown by `--version` and in the help panel |
| `EMBED_MODEL` | `"nomic-embed-text"` | The embedding model used for both document chunks and query vectors. Must be an Ollama model that accepts `ollama.embed()` calls. Changing this invalidates all existing caches (different model = different vector space). |
| `OCR_MODEL` | `"glm-ocr"` | Vision model used for scanned pages. Must accept `images` in a chat message. |
| `MIN_TEXT_CHARS` | `50` | Threshold for deciding a page is scanned. Pages with fewer than this many characters after `get_text().strip()` are sent to OCR. Raise if text PDFs with sparse pages (e.g. mostly diagrams) are being incorrectly OCR'd. |
| `CHUNK_WORDS` | `400` | Target words per chunk. Smaller = more precise retrieval but more chunks to embed and store. Larger = less embedding cost but retrieval is coarser. |
| `OVERLAP_WORDS` | `60` | Word overlap between adjacent chunks. Prevents information loss at chunk boundaries. Should be roughly 10–20% of `CHUNK_WORDS`. |
| `TOP_K` | `5` | Number of chunks retrieved per query. More chunks = more context for the model but higher token cost. With 400-word chunks, 5 chunks ≈ 2000 words ≈ 2650 tokens. |
| `EMBED_BATCH` | `20` | Chunks sent to `nomic-embed-text` in a single API call. Larger batches are faster but use more RAM. 20 is a safe default for 16 GB. |
| `DEFAULT_HISTORY_EXCHANGES` | `10` | Default value for `--history`. Each exchange = 1 user message + 1 assistant message. Overridable per-session. |
| `CACHE_DIR` | `".docllama_cache"` | Name of the cache subdirectory created next to each PDF. |

---

## Function reference

### PDF utilities

**`_open(path) → pymupdf.Document`**
Thin wrapper around `pymupdf.open()` that prints a friendly error and exits on failure
(e.g. corrupt or password-protected PDF). Used as a context manager throughout.

**`pdf_page_count(path) → int`**
Opens and immediately closes the document just to read `.page_count`.

**`detect_pdf(path) → tuple[str, list[int]]`**
Core detection logic. Iterates all pages and counts characters from `page.get_text()`.
Pages below `MIN_TEXT_CHARS` are flagged as scanned.
Returns `(kind, scanned_page_indices)` where `kind` ∈ `{"text", "scanned", "mixed"}`.
"mixed" occurs when a PDF has both embedded text pages and scanned image pages — common
in documents where a cover page is a scan but the body is digital text.

**`extract_text(path, skip: set[int]) → dict[int, str]`**
Extracts text from all pages not in `skip`. Returns a `{page_index: text}` mapping.
Empty pages are omitted.

**`render_page_b64(path, page_num, dpi) → str`**
Renders a single page as a PNG at the given DPI using pymupdf's pixmap API, then
base64-encodes it. This is the format the `ollama.chat` API expects for image inputs.
Higher DPI = larger image = slower OCR but better recognition of small text.

### OCR

**`ocr_page(path, page_num, dpi) → str`**
Calls `render_page_b64` then sends the image to `OCR_MODEL` via `ollama.chat` with the
prompt `"Text Recognition:"`. This is the specific command format that `glm-ocr` expects.
Returns the raw text string from the model's response.

Note: OCR is called sequentially, one page at a time. Parallelising this would require
multiple Ollama requests in flight simultaneously, which conflicts with
`OLLAMA_MAX_LOADED_MODELS=1` and would thrash RAM on this hardware.

### Chunking

**`chunk_text(text) → list[str]`**
Word-based sliding window chunker. Splits on whitespace, then steps forward by
`CHUNK_WORDS - OVERLAP_WORDS` words each iteration. Each chunk is prefixed with the
page marker it was assembled from (e.g. `[Page 3]`) because `process_pdf` prepends these
before calling `chunk_text`. This means the model sees page provenance in the context.

### Embeddings

**`embed_texts(texts: list[str]) → list[list[float]]`**
Calls `ollama.embed(model=EMBED_MODEL, input=texts)` and returns a list of 768-float
vectors (nomic-embed-text's output dimension). Handles both dict and object response
formats from different ollama library versions.

**`cosine_similarity(a, b) → float`**
Standard cosine similarity using numpy. The `+ 1e-10` denominator guard prevents
division by zero on zero vectors (can occur if a chunk is all whitespace).

**`retrieve(query, chunks, embeddings) → list[str]`**
The RAG retrieval step. Embeds the query with a single `embed_texts` call, then ranks
all chunk embeddings by cosine similarity and returns the `TOP_K` highest-scoring chunks
as strings (not indices). These are passed directly into the context injection string.

### Cache

**`get_cache_path(pdf) → Path`**
Computes the cache file path as:
`<pdf.parent>/.docllama_cache/<pdf.stem>_<md5[:10]>.json`
The MD5 is computed over the entire file content (`pdf.read_bytes()`), not just the
filename. This means:
- Renaming a PDF hits the same cache (if content is unchanged).
- Modifying a PDF byte (e.g. re-saving, adding a page) produces a new cache key.
- Old cache files from previous versions of the same PDF accumulate and must be
  manually deleted. This is intentional (safety over cleanup).

**`load_cache(path) → dict | None`**
Reads and JSON-parses the cache file. Returns `None` on any error (missing, corrupt,
truncated). The caller falls through to full re-processing if `None` is returned.

**`save_cache(path, data)`**
Writes the cache as JSON with `ensure_ascii=False` to handle any Unicode in the
extracted text. The cache is written atomically from Python's perspective (single
`write_text` call), but is not protected against concurrent writes from multiple
docllama instances running on the same file.

### Model checks

**`get_installed_models() → set[str]`**
Calls `ollama.list()` and returns a flat set of all known model name strings. Each model
appears twice: once with its tag (e.g. `"docs:latest"`) and once without (e.g. `"docs"`).
This makes `ensure_model` robust to both ways of specifying a model name. Returns an
empty set on any error (e.g. Ollama not running) — the connection check in `main` catches
this earlier.

**`ensure_model(name, role)`**
Checks `get_installed_models()` and exits with a helpful message if the model is absent.
`role` is a human-readable label used in the error message (e.g. `"OCR"`, `"Chat"`).

### Pipeline

**`process_pdf(pdf, dpi, no_cache) → tuple[list[str], list[list[float]]]`**
Orchestrates the full five-step pipeline (detect → extract → OCR → chunk → embed →
cache). Returns `(chunks, embeddings)` which are the only two things the chat loop needs.

The function has a single cache-hit fast path at the top: if a valid cache exists and
`no_cache` is False, it returns immediately without touching any model.

### Chat loop

**`chat_loop(model, pdf, chunks, embeddings, history_exchanges)`**
The interactive session. Key behaviours:

- **History**: A list of `{"role": ..., "content": ...}` dicts. Only clean messages
  (no injected context) are stored. The last `history_exchanges * 2` messages are
  sliced and prepended to every new request. This means the model always sees prior
  Q&A turns for follow-up questions, but the stored history never grows unboundedly.

- **Context injection**: For each query, the top-K retrieved chunks are formatted as:
  ```
  The following are relevant excerpts from "<filename>".
  Use them to answer the question. If the answer is not present, say so.

  === Document excerpts ===
  <chunk 1>
  ---
  <chunk 2>  ...
  === End of excerpts ===

  Question: <query>
  ```
  This injected message is sent to the model but **not stored in history** — only the
  raw query text is stored. This is the critical distinction that keeps the history
  window compact and the context window from bloating across turns.

- **Streaming**: Uses `ollama.chat(..., stream=True)`. Tokens are printed immediately
  as they arrive using `console.print(token, end="", markup=False)`. The `markup=False`
  flag prevents Rich from trying to interpret angle brackets or square brackets in model
  output as markup.

- **Exit conditions**: `"exit"`, `"quit"`, `"q"`, `":q"`, Ctrl+C, or EOF (Ctrl+D).

### Entry point

**`main()`**
Argument parsing and validation only. Responsibilities:
1. Parse and validate CLI arguments
2. Resolve and validate the PDF path
3. Check Ollama connectivity via `ollama.list()`
4. Check the chat model is installed via `ensure_model`
5. Call `process_pdf` then `chat_loop`

`main` does not contain any business logic. It is the only function that calls `sys.exit`.

---

## Data flow diagram

```
CLI args
  │
  ▼
main()
  ├─ validate pdf path
  ├─ check ollama connection
  ├─ ensure_model(chat model)
  │
  ▼
process_pdf()
  ├─ cache hit? ──yes──► return (chunks, embeddings)
  │
  ├─ detect_pdf()
  │    └─ pymupdf: count chars per page
  │         ├─ "text"    ──► extract_text() via pymupdf
  │         ├─ "scanned" ──► render_page_b64() + ocr_page() via glm-ocr
  │         └─ "mixed"   ──► both paths above
  │
  ├─ chunk_text()
  │    └─ sliding window over words
  │
  ├─ embed_texts() [batched]
  │    └─ nomic-embed-text → 768-dim vectors
  │
  └─ save_cache() → .docllama_cache/<name>_<md5>.json
        │
        ▼
chat_loop()
  └─ for each query:
       ├─ embed_texts([query]) → query vector
       ├─ cosine_similarity() over all chunk vectors → top 5 chunks
       ├─ build message: history[-N:] + injected context + query
       ├─ ollama.chat(stream=True) → stream tokens to terminal
       └─ store clean (query, response) in history
```

---

## Design decisions

**Single-file implementation**
The entire application fits in ~530 lines. Splitting into modules (`ocr.py`, `embed.py`,
`chat.py`, etc.) would add import overhead and navigation cost for no meaningful benefit
at this size. If the codebase grows beyond ~800 lines, splitting becomes worthwhile.

**Word-based chunking instead of token-based**
Token counting requires loading a tokenizer, which adds a dependency and makes the code
model-specific. Word counting is a good-enough approximation (1 word ≈ 1.3 tokens for
English prose) and works identically across all models.

**Clean history (no context in stored messages)**
If the full context-injected message were stored in history, each turn would add ~2000
words of document excerpts to the history window. After 3 turns the context window would
be exhausted. Storing only the clean query and response keeps each exchange at ~50–300
words regardless of how large the document is.

**MD5 cache key on file content, not filename**
Keying on content rather than filename means:
- Moving or renaming a PDF reuses the cache correctly
- Any change to the PDF (even metadata) triggers a fresh cache

**JSON cache format (not a vector database)**
For documents up to a few hundred pages (a few thousand chunks), a flat JSON array of
vectors is perfectly adequate. Numpy's dot product over a few thousand 768-dim vectors
takes under a millisecond. A proper vector database (ChromaDB, Qdrant, etc.) would only
be justified at tens of thousands of chunks or when needing persistent cross-document
search.

**Sequential OCR (no parallelism)**
The Ollama server is configured with `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_NUM_PARALLEL=1`
because the machine has no GPU and only 16 GB RAM. Parallel OCR requests would queue
behind each other anyway and would not improve throughput on this hardware.

---

## Known limitations

1. **No cross-document search.** Each `docllama` session is scoped to a single PDF.
   To search across multiple documents, the tool would need a persistent vector store
   and a mechanism to tag chunks by source document.

2. **Cache files accumulate.** Old `.docllama_cache/*.json` files from previous versions
   of a PDF are not cleaned up automatically. They must be deleted manually.

3. **Chunking is language-agnostic.** The word-based chunker splits on whitespace, which
   works well for Latin-script languages. CJK text (Chinese, Japanese, Korean) has no
   spaces between words, so `CHUNK_WORDS` effectively becomes a character count for those
   languages. This produces shorter chunks — not incorrect, but worth knowing.

4. **OCR is page-level, not region-level.** glm-ocr receives the full page image. For
   documents with mixed text and large image regions (diagrams, photos), the model may
   attempt to describe the images rather than ignore them.

5. **No re-ranking.** Retrieval uses raw cosine similarity with no cross-encoder
   re-ranking step. This is accurate enough for most use cases but may miss relevant
   chunks for highly abstract or indirect questions.

6. **Context injection is not cited.** The model is shown document excerpts but not told
   which page each chunk came from (the `[Page N]` marker is in the chunk text, but the
   model does not always reproduce it). Future improvement: parse the page marker from
   the returned chunks and append a citation footer.

---

## How to extend

### Add a new built-in model alias
1. Create a Modelfile in `~/.ollama/modelfiles/<name>` based on the base model.
2. Run `ollama create <name> -f ~/.ollama/modelfiles/<name>`.
3. Add an entry to `MODEL_INFO` in `cli.py`:
   ```python
   "mymodel": "base-model — description of purpose",
   ```
   No other changes are needed — any installed Ollama model name is accepted by `main`.

### Change the embedding model
1. Pull the new model: `ollama pull <new-embed-model>`
2. Update `EMBED_MODEL` in `cli.py`.
3. Delete all existing `.docllama_cache/` directories — the vector space is incompatible
   with the old model and cached embeddings will produce meaningless similarity scores.

### Increase retrieval quality
- **More chunks retrieved**: Raise `TOP_K` (5 → 8). Uses more tokens per query.
- **Smaller chunks**: Lower `CHUNK_WORDS` (400 → 200). More precise retrieval but
  2× as many embeddings to compute and store.
- **Re-ranking**: After retrieving `TOP_K * 2` chunks by cosine similarity, use a
  cross-encoder model to re-rank and keep the top `TOP_K`. Significantly improves
  precision on indirect questions but requires an additional model call per query.

### Add support for image files (not just PDFs)
`render_page_b64` already handles any format pymupdf can open (PNG, JPEG, TIFF).
The only change needed is to relax the `.pdf` suffix check in `main` and handle
multi-image inputs (e.g. a folder of TIFFs as separate "pages").

### Persist cache to a central location
Currently the cache lives next to the PDF. To centralise it (e.g. `~/.cache/docllama/`),
change `get_cache_path` to use `Path.home() / ".cache" / "docllama"` as the base
directory and use the PDF's absolute path hash as part of the filename to avoid collisions.
