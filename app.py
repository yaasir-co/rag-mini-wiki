import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="Mini-Wikipedia RAG Engine", page_icon="📚", layout="wide")
st.title("📚 Benchmarked Mini-Wikipedia RAG Engine")
st.caption("Hybrid Retrieval (FAISS Dense + RankBM25 Lexical via RRF) + LLM Grounded Synthesis")

# Sidebar Configuration
with st.sidebar:
    st.header("Retrieval Settings")
    mode = st.selectbox(
        "Search Strategy",
        options=["hybrid_rerank", "hybrid", "dense", "sparse"],
        format_func=lambda m: {
            "hybrid_rerank": "Hybrid + Cross-Encoder Rerank",
            "hybrid": "Hybrid (FAISS + BM25 RRF)",
            "dense": "Dense Only (FAISS)",
            "sparse": "Sparse Only (RankBM25)",
        }[m],
    )
    top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=5)

    st.divider()
    try:
        health = requests.get(f"{API_URL}/health", timeout=2).json()
        st.success(f"API Online • {health['indexed_chunks']} passages indexed")
        st.info(f"Model: `{health['llm_model']}`")
    except Exception:
        st.error("FastAPI backend offline. Start it with: `uvicorn api:app --reload`")

# Sample questions from rag-mini-wikipedia
sample_questions = [
    "Was Abraham Lincoln the sixteenth President of the United States?",
    "Who assassinated Abraham Lincoln?",
    "When was the Ford Theatre built?",
    "What is the capital of Uruguay?",
]

selected_sample = st.selectbox("Try a sample dataset question (or type your own below):", [""] + sample_questions)
question = st.text_input("Ask a question:", value=selected_sample, placeholder="Enter your question...")

if st.button("Search & Answer", type="primary", disabled=not question.strip()):
    with st.spinner("Retrieving passages and synthesizing answer..."):
        try:
            resp = requests.post(
                f"{API_URL}/ask",
                json={"question": question.strip(), "top_k": top_k, "mode": mode},
                timeout=90,
            )
            if resp.status_code != 200:
                st.error(f"Error {resp.status_code}: {resp.json().get('detail', resp.text)}")
            else:
                data = resp.json()
                st.subheader("Answer")
                st.markdown(data["answer"])
                st.caption(f"Mode: `{data['mode']}` | Total Latency: `{data['latency_ms']} ms`")

                st.subheader(f"Retrieved Evidence (Top {len(data['passages'])})")
                for rank, p in enumerate(data["passages"], start=1):
                    rerank_tag = f" | Rerank: {p['rerank_score']}" if p.get("rerank_score") is not None else ""
                    header = (
                            f"#{rank} • Passage ID: {p['passage_id']} • "
                            f"Score: {p['score']}{rerank_tag} "
                            f"(FAISS rank: {p['faiss_rank']}, BM25 rank: {p['bm25_rank']})"
                        )
                    with st.expander(header, expanded=(rank == 1)):
                        st.write(p["text"])
        except requests.exceptions.ConnectionError:
            st.error("Could not connect to FastAPI at http://127.0.0.1:8000.")