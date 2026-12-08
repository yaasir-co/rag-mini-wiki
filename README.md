---
title: Benchmarked Mini-Wikipedia RAG Engine
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Benchmarked Mini-Wikipedia RAG Engine

A Retrieval-Augmented Generation (RAG) Q&A engine built over `rag-datasets/rag-mini-wikipedia` (~3,200 passages, 918 test questions). It combines dense semantic retrieval (**FAISS**), lexical keyword matching (**RankBM25**), **Reciprocal Rank Fusion (RRF)**, and **Cross-Encoder Reranking** (`ms-marco-MiniLM-L6-v2`), served through a **FastAPI** backend and **Streamlit** UI.

## Architecture

1. **Offline Indexing & Benchmarking (Google Colab T4 GPU):** Encodes ~3,200 Wikipedia passages with `sentence-transformers/all-MiniLM-L6-v2` into a normalized `IndexFlatIP` FAISS index and benchmarks retrieval strategies across test queries.
2. **Multi-Stage Hybrid Retrieval (`retriever.py`):**
   - **Candidate Generation:** Queries FAISS (dense) and RankBM25 (sparse) in parallel (`top_k=20`) and merges rankings via Reciprocal Rank Fusion ($k=60$).
   - **Cross-Encoder Reranking:** Rescores fused candidates with `cross-encoder/ms-marco-MiniLM-L6-v2` to surface the highest-precision evidence at rank `#1`.
3. **Grounded Synthesis (`api.py` & `app.py`):** FastAPI serves `/ask` and `/health` endpoints backed by an OpenAI-compatible LLM client with inline `[Passage ID]` citations.

## Benchmark Results

| Retrieval Strategy | Recall@5 | MRR |
| :--- | :---: | :---: |
| Sparse Only (`RankBM25`) | `XX.XX%` | `0.XXXX` |
| Dense Only (`FAISS MiniLM-L6-v2`) | `XX.XX%` | `0.XXXX` |
| Hybrid (`FAISS + BM25 RRF`) | `XX.XX%` | `0.XXXX` |
| **Hybrid RRF + Cross-Encoder Rerank** | **`XX.XX%`** | **`0.XXXX`** |

| Ragas Generation Metric | Mean Score |
| :--- | :---: |
| Faithfulness | `0.XXX` |
| Answer Relevancy | `0.XXX` |

## Local Setup

```bash
git clone [https://github.com/](https://github.com/)<your-username>/rag-mini-wiki.git
cd rag-mini-wiki
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt