# DocuMind AI — Advanced RAG with Retrieval Optimization & Evaluation

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.20-DC244C)](https://qdrant.tech/)
[![Gemini 3.5 Flash-Lite](https://img.shields.io/badge/LLM-Gemini%203.5%20Flash--Lite-4285F4)](https://ai.google.dev/)

**DocuMind AI** is a modular, production-structured Advanced Retrieval-Augmented Generation (RAG) workbench built over a curated 10-document AI/NLP technical corpus (`224` physical pages, `3,675` indexed vectors). It isolates four chunking strategies in persistent local Qdrant collections, combines dense semantic search and Snowball-stemmed Okapi BM25 via Reciprocal Rank Fusion (RRF), refines context with local ONNX cross-encoder reranking, synthesizes structured answers through **Gemini 3.5 Flash-Lite** (with automatic local extractive fallback), and validates every inline `[1]`/`[2]` citation back to verified document titles and physical page numbers.

---

## System Architecture

```mermaid
flowchart LR
    PDF[10 Verified PDFs\n224 Physical Pages] --> PREP[Text Extraction & Cleaning\nOffset Mapping + Quality Warnings]
    PREP --> CHUNK[4 Isolated Chunking Strategies\nFixed 708 · Overlap 793 · Recursive 796 · Semantic V2 1,378]
    CHUNK --> EMB[BAAI/bge-small-en-v1.5\nQuantized ONNX · 384-D CPU]
    CHUNK --> BM25[Okapi BM25 Sparse Index\nFastEmbed Tokenizer + Snowball Stemmer]
    EMB --> QDRANT[(4 Persistent Qdrant Collections\n3,675 Vectors)]
    Q[User Query\n+ Acronym & Follow-up Expansion] --> RET[Unified 5-Mode Retriever\ndense · bm25 · dense_rerank · hybrid RRF · hybrid_rerank]
    QDRANT --> RET
    BM25 --> RET
    RET --> RERANK[Cross-Encoder Reranker\nXenova/ms-marco-MiniLM-L-6-v2]
    RERANK --> GUARD[Prompt-Injection Guard\n& Grounding Context Builder]
    GUARD --> LLM[Gemini 3.5 Flash-Lite\n/ Local Extractive Fallback]
    LLM --> CITE[Numbered Citation & Truncation Validator\nfinish_reason + LaTeX Preservation]
    CITE --> API[FastAPI Backend\nSingle-Owner Qdrant Lock]
    API --> UI[Streamlit 5-Page Studio]
```

---

## Simple RAG vs. Advanced RAG

| Dimension | Simple / Naive RAG Baseline | DocuMind AI (Advanced RAG) |
|---|---|---|
| **Document Parsing** | Raw text dumps without page provenance | Page-level PyPDF extraction, Unicode/ligature cleaning, character offset mapping, and quality warning propagation |
| **Chunking** | Single naive fixed-length splitter | Four isolated strategies (`fixed`, `overlap`, `recursive`, embedding-based `semantic V2`) stored in dedicated Qdrant + BM25 indexes |
| **Query Understanding** | Literal query string only | Whole-word AI/NLP/RAG acronym expansion (`ML`, `AI`, `NLP`, `RAG`, `LLM`, `DPR`, `RRF`, `SBERT`) + multi-turn follow-up resolution while preserving the original question |
| **Retrieval Strategy** | Dense vector search alone (misses exact symbols/acronyms) | 5 selectable modes: `dense`, `bm25`, `dense_rerank`, `hybrid` (RRF `k=60`), and `hybrid_rerank` without mixing stage score scales |
| **Context Ordering** | Raw top-k cosine similarity order | Second-stage local ONNX cross-encoder reranking (`Xenova/ms-marco-MiniLM-L-6-v2`) with candidate rank-delta visibility (`Δ`) |
| **Answer & Citation Integrity** | Unverified prose or chunk ID leaks | Numbered `[1]`/`[1, 2]` citations tied to physical pages, `finish_reason`-aware retry, bracket/LaTeX guards, prompt-injection defense, and fail-closed abstention |
| **Evaluation Discipline** | Ad-hoc manual spot checks | Leakage-free 50-question evaluation harness (`20` development / `30` held-out) locked behind manual verification & SHA-256 dataset freeze before benchmarking |

---

## Technology Stack

- **Backend API:** FastAPI (`0.165.0`), Uvicorn (`0.55.0`), Pydantic (`2.14.4`) — thread-safe single-owner Qdrant lifecycle across `9` REST endpoints (`/health`, `/documents`, `/configurations`, `/search`, `/playground/compare`, `/chat`, `/benchmarks`, `/evaluation/dataset`, `/evaluation/review`)
- **Frontend Studio:** Streamlit (`1.68.0`), Pandas (`3.1.2`), PyArrow — light-themed 5-page application (`Overview`, `AI Research Assistant`, `Knowledge Base`, `Retrieval Playground`, `Evaluation Dashboard`)
- **Vector Store & Embeddings:** Persistent local Qdrant (`1.20.0`), FastEmbed (`0.9.1`) running `Qdrant/bge-small-en-v1.5-onnx-Q` (`384`-D quantized ONNX) + SQLite embedding cache
- **Lexical Search & Reranking:** Custom Snowball-stemmed Okapi BM25 (`py_rust_stemmers`), `Reciprocal Rank Fusion (RRF)`, local `Xenova/ms-marco-MiniLM-L-6-v2` ONNX cross-encoder
- **Generative LLM & Policy Gates:** Google **Gemini 3.5 Flash-Lite** (`gemini-3.5-flash-lite` via OpenAI-compatible API endpoint) + deterministic **Local Extractive Fallback**
- **Document Parsing & Testing:** PyPDF (`7.1.1`), `unittest` + FastAPI `TestClient`

---

## Gemini 3.5 Flash-Lite Integration

- Uses `GeminiOpenAIProvider` (`https://generativelanguage.googleapis.com/v1beta/openai/`) targeting `gemini-3.5-flash-lite`.
- **Dual Policy Authorization:** External API and retrieved-passage transmission remain strictly gated behind BOTH `DOCUMIND_ALLOW_EXTERNAL_LLM=1` and `DOCUMIND_ALLOW_EXTERNAL_CORPUS=1` in `.env` plus per-turn UI consent; secrets are never logged or exposed in health/API responses.
- **Reliability & Fallbacks:** Inspects `finish_reason`, automatically retries within an expanded token budget (`1200` up to `2400`) on length truncation, rejects unclosed citation brackets / dangling LaTeX `$$` / unclosed code fences, formats beginner-friendly Markdown headings and formulas, and preserves deterministic `LocalExtractiveLLMProvider` (`extractive-sentence-ranker-v1`) as an explicit/offline fallback.

---

## Four Chunking Strategies & Five Retrieval Modes

### Chunking Collections (`3,675` Total Vectors)

| Strategy Alias | Config ID | Collection Name | Parameters | Chunks / Vectors |
|---|---|---|---|---:|
| `fixed` | `FIXED_1000_0_V1` | `documind_fixed` | `1,000` chars, `0` overlap | `708` |
| `overlap` | `FIXED_1000_200_V1` | `documind_overlap` | `1,000` chars, `200` overlap | `793` |
| `recursive` | `RECURSIVE_1000_200_V1` | `documind_recursive` | Structural hierarchy, `1,000` / `200` | `796` |
| `semantic` | `SEMANTIC_1000_200_V2` | `documind_semantic` | BGE cosine similarity breakpoints | `1,378` |

### Retrieval Modes

| Mode | Pipeline Stages | Score Scale |
|---|---|---|
| `dense` | BGE-small-en-v1.5 query embedding -> Qdrant Cosine search | Cosine similarity `[0, 1]` |
| `bm25` | Snowball-stemmed tokenizer -> Okapi BM25 sparse index | Unbounded positive BM25 score |
| `dense_rerank` | Top-`N` dense candidates -> `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder | Cross-encoder logit (`~ -12 .. +12`) |
| `hybrid` | Dense + BM25 candidate pools -> Reciprocal Rank Fusion (`rrf_k=60`) | RRF score `1 / (60 + rank)` |
| `hybrid_rerank` | Hybrid RRF pool -> `Xenova/ms-marco-MiniLM-L-6-v2` cross-encoder reranking | Cross-encoder logit (`~ -12 .. +12`) |

---

## Application Screenshots

### 1. System Overview & Corpus Health
![DocuMind AI Overview](docs/screenshots/01_overview.png)
*Live corpus telemetry (`10` PDFs, `224` physical pages, `3,675` vectors across `4` Qdrant collections, `384`-D embeddings), pipeline diagram, and runtime provider status.*

### 2. AI Research Assistant — Grounded Math, Citations & Refusals
![Multi-Head Attention Grounded Answer](docs/screenshots/06_conversation.png)
![Follow-Up Conversation with Equations & Citations](docs/screenshots/07_conversation.png)
*Structured Gemini 3.5 Flash-Lite answers with clean headings, KaTeX mathematical equations, inline `[1]`–`[5]` source citations to exact PDFs/physical pages, latency breakdown, and token usage.*

![Out-of-Corpus Abstention & Expanded Retrieval Query](docs/screenshots/02_research_assistant.png)
*Fail-closed abstention (`INSUFFICIENT_EVIDENCE`), displayed expanded retrieval query (`what is gen ai (artificial intelligence)`), and expandable per-stage chunk provenance.*

### 3. Knowledge Base Explorer
![Knowledge Base Explorer](docs/screenshots/03_knowledge_base.png)
*Per-document page counts, cleaned word counts, preprocessing warning indicators, chunk counts across all four collections, and document-filtered passage inspection.*

### 4. Retrieval Playground (5-Mode Side-by-Side Comparison)
![Retrieval Playground](docs/screenshots/04_retrieval_playground.png)
*Stage-separated latencies and rank deltas (`Δ`) comparing `dense`, `bm25`, `hybrid`, and `hybrid_rerank` cleanly on their native score scales.*

### 5. Evaluation Dashboard & Manual Review Queue
![Evaluation Dashboard](docs/screenshots/05_evaluation_dashboard.png)
*Interactive 50-question golden evaluation review queue (`20` development / `30` held-out) enforcing manual approval before dataset freeze and benchmark execution.*

---

## Installation & Execution Instructions

### 1. Environment Setup (Python 3.12+)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` to configure your local credentials and external consent flags:

```ini
GEMINI_API_KEY=<your-gemini-api-key>
DOCUMIND_ALLOW_EXTERNAL_LLM=1
DOCUMIND_ALLOW_EXTERNAL_CORPUS=1
```

*(Leave `DOCUMIND_ALLOW_EXTERNAL_LLM=0` and `DOCUMIND_ALLOW_EXTERNAL_CORPUS=0` to run strictly offline using `LocalExtractiveLLMProvider`.)*

### 2. Rebuilding the Local Corpus & Vector Indexes

Raw third-party PDFs (`data/raw/`), extracted/chunked artifacts (`data/processed/`), Qdrant/BM25 stores (`data/vector_store/`), model caches (`.cache/`), `.env`, internal reports (`reports/`), and evaluation evidence JSONs (`data/evaluation/`) are excluded via `.gitignore`.

To rebuild the knowledge base locally:
1. Place the 10 reference PDFs listed in [frozen_corpus_baseline.json](configs/frozen_corpus_baseline.json) into `data/raw/`.
2. Run ingestion, preprocessing, chunking (`fixed`, `overlap`, `recursive`, `semantic V2`), BGE ONNX embedding generation, Qdrant indexing (`app/vector_store/qdrant_store.py`), and BM25 indexing (`app/rag/bm25_retriever.py`).

### 3. Launching Backend & UI

Start **Terminal 1** (FastAPI single-owner backend holding persistent Qdrant locks):

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Start **Terminal 2** (Streamlit 5-page studio):

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend/app.py --server.port 8501
```

- **Frontend UI:** `http://127.0.0.1:8501`
- **FastAPI Swagger Docs:** `http://127.0.0.1:8000/docs`

### 4. Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

---

## Benchmark Results Status (`EXP-01` .. `EXP-07`)

- **Current Status:** **Pending Live Execution** (see `05_evaluation_dashboard.png` and [benchmark.py](app/evaluation/benchmark.py)).
- **Implemented & Verified:** Deterministic `Hit@1/@3/@5`, `Precision@K`, `Recall@K`, `MRR`, `abstention_accuracy`, `citation_accuracy`, `answer_correctness`, `faithfulness`, stage latencies, token accounting, strict development-only selection (`20` dev / `30` held-out), and SHA-256 dataset locking (`EvaluationNotFrozenError` guard).
- **Pending Prerequisites:** Completion of manual review across all `50` draft questions and explicit dataset freeze before running real corpus `EXP-01`..`EXP-07` measurements. Zero fabricated or placeholder metrics are reported.

---

## Safe Git Synchronization & GitHub Publication Guide

If Git (`git`) is not yet installed on Windows, install it first (`winget install --id Git.Git -e --source winget`) and reopen your terminal.

Because the remote repository (`https://github.com/bhavanisai2004/DocuMind-AI-Advanced-RAG.git`) already contains an initial `README`, synchronize safely without `--force` and verify `.gitignore` exclusions before pushing:

```powershell
git init
git branch -M main
git remote add origin https://github.com/bhavanisai2004/DocuMind-AI-Advanced-RAG.git

# 1. Fetch remote initial commit & preserve/merge without overwriting local work
git fetch origin
git pull origin main --allow-unrelated-histories --no-rebase

# 2. Verify ignored sensitive files (.env, .venv, .cache, data/, reports/) never appear untracked
git status
git status --ignored

# 3. Stage approved public files, commit, and publish
git add .gitignore .env.example .streamlit/ README.md requirements.txt app/ configs/ docs/EVALUATION_PLAN.md docs/screenshots/ frontend/ tests/
git commit -m "feat: publish DocuMind AI advanced RAG platform, FastAPI/Streamlit studio, and evaluation suite"
git push -u origin main
```
