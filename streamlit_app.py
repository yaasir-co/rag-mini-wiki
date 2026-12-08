import os
import time
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from retriever import HybridRetriever

load_dotenv()


def get_secret(key: str, default: str = "") -> str:
    env_val = os.getenv(key)
    if env_val:
        return env_val
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default


st.set_page_config(page_title="CiteGuard RAG Engine", page_icon="📚", layout="wide")
st.title("📚 CiteGuard RAG — Hybrid Document Search & Q&A")
st.caption("FAISS Dense + RankBM25 Lexical + Reciprocal Rank Fusion + Cross-Encoder Reranking")


@st.cache_resource(show_spinner="Loading FAISS index, BM25, and Cross-Encoder models...")
def load_retriever() -> HybridRetriever:
    return HybridRetriever(
        index_path="artifacts/index.faiss",
        chunks_path="artifacts/chunks.pkl",
    )


@st.cache_resource
def load_llm_client(api_key: str, base_url: str) -> OpenAI | None:
    if not api_key:
        return None
    return OpenAI(api_key=api_key, base_url=base_url, timeout=45.0, max_retries=0)


retriever = load_retriever()

api_key = get_secret("LLM_API_KEY", "")
base_url = get_secret("LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
llm_model = get_secret("LLM_MODEL", "gemini-3.5-flash-lite")
reasoning_effort = get_secret("LLM_REASONING_EFFORT", "").strip()
llm_client = load_llm_client(api_key, base_url)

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
    st.success(f"Index Ready • {len(retriever.chunks)} passages")
    if llm_client:
        st.info(f"Model: `{llm_model}`")
    else:
        st.error("Missing `LLM_API_KEY` in Secrets or `.env`.")

sample_questions = [
    "Who assassinated Abraham Lincoln?",
    "Was Abraham Lincoln the sixteenth President of the United States?",
    "When was the Ford Theatre built?",
    "What is the capital of Uruguay?",
]

selected_sample = st.selectbox("Try a sample dataset question (or type your own below):", [""] + sample_questions)
question = st.text_input("Ask a question:", value=selected_sample, placeholder="Enter your question...")

if st.button("Search & Answer", type="primary", disabled=not question.strip()):
    if not llm_client:
        st.error("Configure `LLM_API_KEY` in Streamlit App Secrets before running queries.")
        st.stop()

    with st.spinner("Retrieving evidence and generating cited answer..."):
        t0 = time.perf_counter()
        passages = retriever.retrieve(query=question.strip(), top_k=top_k, mode=mode)

        context_blocks = "\n\n".join(
            f"[Passage {p['passage_id']}]\n{p['text']}" for p in passages
        )
        system_prompt = (
            "You are a precise factual Q&A assistant. Answer the user's question using ONLY "
            "the provided Wikipedia passages. Cite passage IDs inline like [Passage 12]. "
            "If the passages do not contain the answer, state that clearly without guessing."
        )
        user_prompt = f"Context Passages:\n{context_blocks}\n\nQuestion: {question.strip()}"

        kwargs = {
            "model": llm_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        if reasoning_effort:
            kwargs["reasoning_effort"] = reasoning_effort

        try:
            completion = llm_client.chat.completions.create(**kwargs)
            answer_text = completion.choices[0].message.content.strip()
        except Exception as exc:
            st.error(f"LLM API Error: {exc}")
            st.stop()

        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    st.subheader("Answer")
    st.markdown(answer_text)
    st.caption(f"Strategy: `{mode}` | Total Latency: `{latency_ms} ms`")

    st.subheader(f"Retrieved Evidence (Top {len(passages)})")
    for rank, p in enumerate(passages, start=1):
        rerank_tag = f" | Rerank: {p['rerank_score']}" if p.get("rerank_score") is not None else ""
        header = (
            f"#{rank} • Passage ID: {p['passage_id']} • "
            f"Score: {p['score']}{rerank_tag} "
            f"(FAISS rank: {p['faiss_rank']}, BM25 rank: {p['bm25_rank']})"
        )
        with st.expander(header, expanded=(rank == 1)):
            st.write(p["text"])