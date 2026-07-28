# AI Research & Knowledge Assistant

A production-oriented backend that ingests PDF documents, indexes them for
semantic retrieval, and answers questions using Retrieval-Augmented
Generation (RAG) with citations, alongside document summarization,
multi-document comparison, TensorFlow-based category classification, and
usage analytics.

## 1. Project Overview

Organizations accumulate large volumes of technical documents that are
hard to search with keywords and unsafe to hand to a generic LLM (risk of
hallucination). This project builds a RAG pipeline that:

- Ingests PDFs, extracting text with page-level metadata
- Chunks and embeds text into a vector database
- Answers questions strictly grounded in retrieved context, with document
  + page citations
- Summarizes and compares documents
- Automatically classifies each document into a technical category using a
  custom-trained TensorFlow model
- Tracks usage analytics (documents, chunks, top-queried documents)

## 2. Architecture

```
        PDF Upload
             |
             v
   PDF Parser & Metadata ------> TensorFlow Domain Classifier (.h5)
             |
             v
   Intelligent Chunking (sliding window + overlap)
             |
             v
   Sentence-Transformer Embeddings ------> ChromaDB Vector Index
                                                    |
                                                    v
   Query + Conversation Memory ------> RAG Prompt + Citations ------> Answer
```

Layered structure:

- `config/` - environment-driven settings (Pydantic)
- `src/database/` - SQLAlchemy models & session management (metadata, chat
  history, query logs)
- `src/document_processing/` - PDF parsing (PyMuPDF) and chunking
- `src/vector_store/` - ChromaDB + sentence-transformers embedding manager
- `src/rag/` - Q&A chain, summarizer, comparator (all call the LLM directly)
- `src/ml/` - TensorFlow classifier: dataset prep, training, inference
- `src/analytics/` - usage metrics aggregation
- `routes/` - FastAPI route modules, one per capability area
- `tests/` - unit tests for chunking, RAG fallback behavior, and dataset prep

## 3. Technology Stack

| Layer | Choice | Why |
|---|---|---|
| API framework | FastAPI | async support, auto Swagger docs |
| PDF parsing | PyMuPDF (fitz) | fast, preserves per-page text |
| Chunking | Custom sliding-window splitter | full control over overlap logic; no framework needed for this |
| Embeddings | sentence-transformers (all-MiniLM-L6-v2) | local, no API key required, fast enough for chunk-scale corpora |
| Vector DB | ChromaDB (persistent) | simple local persistence, native metadata filtering by doc_id |
| LLM | OpenAI API (swappable via `LLM_MODEL` env var) | direct client calls, no framework overhead for a single-chain use case |
| Classification | TensorFlow / Keras | required by the assignment; TextVectorization + embedding-average architecture |
| Metadata DB | SQLite via SQLAlchemy | zero-setup locally; swap `DATABASE_URL` for Postgres in production |

## 4. Setup Instructions

```bash
git clone <your-repo-url>
cd ai-research-assistant
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then fill in OPENAI_API_KEY

# Train the classifier once (uses a small built-in seed dataset)
python -m src.ml.train_classifier

# Run the API
uvicorn main:app --reload
```

Swagger UI: `http://localhost:8000/docs`

## 5. Environment Variables

See `.env.example` for the full list. Key ones:

- `OPENAI_API_KEY` - required for Q&A, summarization, comparison
- `LLM_MODEL` - defaults to `gpt-4o-mini`
- `CHUNK_SIZE` / `CHUNK_OVERLAP` - chunking tuning (defaults 1000 / 150)
- `TOP_K` - number of chunks retrieved per query (default 4)
- `DATABASE_URL` - SQLite by default, point at Postgres for production

## 6. API Overview

| Endpoint | Method | Purpose |
|---|---|---|
| `/documents/upload` | POST | Upload a PDF, kicks off background processing |
| `/documents` | GET | List all documents and their status |
| `/documents/{doc_id}` | GET | Get one document's metadata |
| `/documents/{doc_id}` | DELETE | Delete a document and its vectors |
| `/documents/{doc_id}/reprocess` | POST | Re-run the ingestion pipeline |
| `/search/semantic` | POST | Raw ranked chunk retrieval (no LLM) |
| `/search/ask` | POST | RAG Q&A with citations + conversation memory |
| `/analysis/summarize/{doc_id}` | GET | Four-tier document summary |
| `/analysis/compare` | POST | Compare 2+ documents |
| `/analysis/classify/{doc_id}` | GET | Stored TensorFlow category prediction |
| `/analytics/stats` | GET | Usage analytics |

Full request/response schemas are available in Swagger at `/docs`.

## 7. Design Decisions

- **Chunking (800-1000 chars, 100-150 overlap):** large enough to capture a
  full idea, small enough to keep embeddings focused; overlap ensures a
  sentence spanning a chunk boundary is never truncated in every chunk that
  contains it.
- **Local embeddings, API-based generation:** ingestion (embedding every
  chunk of every document) happens far more often than answer generation,
  so keeping embeddings local removes both cost and an availability
  dependency from the hot path of uploading documents.
- **Direct OpenAI calls instead of LangChain:** the RAG chain here is a
  single retrieve-then-generate step; a direct API call is more transparent
  and easier to justify in an interview than a framework abstraction layer.
  LangChain/LlamaIndex would pay off if the pipeline grew multi-step
  (agents, tool use, complex chains).
- **Background processing for uploads:** PDF parsing + classification +
  chunking + embedding can take several seconds per document; doing this
  as a `BackgroundTask` keeps the upload endpoint responsive and lets the
  client poll status instead of blocking.
- **Seed dataset for the classifier:** hand-labelling a large research
  corpus isn't practical for this assignment's scope; a small representative
  seed dataset (35 snippets across 7 categories) demonstrates a fully working
  train -> evaluate -> persist -> predict pipeline. Swapping in a larger
  public dataset (e.g. arXiv abstracts) requires no code changes.
- **Conversation memory via SQLite, not in-memory:** session history
  survives API restarts and scales to multiple worker processes, unlike an
  in-process dictionary.

## 8. Assumptions

- A single OpenAI-compatible LLM provider is used; swapping providers means
  changing `src/rag/*.py` client instantiation.
- Documents are assumed to be primarily text-based PDFs (no OCR for scanned
  images - listed under Future Improvements).
- No authentication layer - single-tenant usage is assumed for this
  assignment's scope (see Bonus Features / Future Improvements).

## 9. Limitations

- No OCR support for scanned/image-only PDFs.
- Summarization truncates very long documents to a fixed character budget
  rather than doing full map-reduce summarization.
- The classifier's seed dataset is small; real-world accuracy would need a
  larger labelled corpus.
- No authentication/authorization or multi-user isolation.
- No hybrid (BM25 + vector) search - semantic search only.

## 10. Future Improvements

- Add authentication (JWT) and per-user document isolation.
- Hybrid retrieval (BM25 + vector) with a reranking model.
- OCR pipeline (e.g. Tesseract) for scanned documents.
- Map-reduce summarization for documents exceeding the context window.
- Docker Compose setup + CI pipeline (pytest on push).
- Streaming LLM responses over Server-Sent Events.

## 11. Testing

```bash
pytest tests/ -v
```

Covers chunking behavior and RAG fallback logic without requiring a live
LLM or embedding model call. Extend `tests/test_parser.py` with a PDF
fixture to test extraction directly, and `tests/test_ml.py` manually with
`python -m src.ml.train_classifier` to validate the full training loop.
