# Local Hybrid RAG Eval — CSE(AIML) NEP Sem V–VI

A local, reproducible hybrid Retrieval-Augmented Generation (RAG) service and evaluation harness grounded on **`CSE(AIML)_NEP_SEM V-VI.pdf`** (467 indexed chunks), combining lexical **BM25**, dense vector search (**ChromaDB** + `BAAI/bge-small-en-v1.5`), and **Reciprocal Rank Fusion (RRF)** with page-level citations.

**Live Demo (Render — Fallback Mode):** https://local-hybrid-rag-eval.onrender.com

## Architecture

- **Ingestion (`src/ingest.py`):** Parses `CSE(AIML)_NEP_SEM V-VI.pdf` into 467 chunks persisted in `.chroma/` and `data/bm25_chunks.jsonl`.
- **Hybrid Retriever (`src/retriever.py`):** Runs BM25 + ChromaDB retrieval with optional `source_filter` and merges rankings via RRF (`rrf_k=60`). When `chromadb` or `sentence-transformers` is absent (such as on Render free tier), it gracefully falls back to BM25-only retrieval.
- **Safe Local LLM Wrapper (`src/llm.py`):** Attempts to load a GGUF model from `models/*.gguf` via `llama-cpp-python`; automatically falls back to an extractive context-grounded response when `llama_cpp` or a GGUF binary is unavailable.
- **RAG Pipeline & API (`src/rag.py`, `src/api.py`):** Exposes `GET /health` and `POST /ask` with citations, backend tag, and `llm_status`.
- **Evaluation Harness (`eval/run_eval.py`):** Computes retrieval and citation metrics and writes `eval/report.json`.
- **Web UI (`ui/index.html`):** Lightweight browser client for health checks, queries, and citation inspection.

## Deployment Notes (Render)

- Uses `requirements-render.txt` (`fastapi`, `uvicorn`, `pydantic`, `rank-bm25`) to avoid Out-of-Memory (OOM) builds caused by heavy local packages (`torch`, `llama-cpp-python`, `chromadb`).
- Runs in extractive fallback mode over the 467 indexed chunks (`GET /health` returns `"status":"ok"` and `"indexed_chunks":467`).
- Free-tier instances can spin down after inactivity, so the first request after idle time may take ~50s to wake up.

## Latest Evaluation (`eval/report.json`)

| Metric | Value |
| --- | --- |
| Source | `CSE(AIML)_NEP_SEM V-VI.pdf` |
| Indexed Chunks | `467` |
| Queries (`top_k`) | `4` (`top_k = 4`) |
| Recall@4 | `1.0` |
| MRR@4 | `0.625` |
| Citation Rate | `1.0` |
| Keyword Pass Rate | `1.0` |
| Avg Latency | `49.2 ms` (fallback mode) |

## Local Setup (Windows PowerShell)

```powershell
cd C:\Users\HP\Desktop\local-hybrid-rag-eval
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn src.api:app --reload