import os
import time
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from openai import OpenAI
from pydantic import BaseModel, Field
from retriever import HybridRetriever

load_dotenv()

retriever: HybridRetriever | None = None
llm_client: OpenAI | None = None
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "").strip()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global retriever, llm_client
    retriever = HybridRetriever(
        index_path="artifacts/index.faiss",
        chunks_path="artifacts/chunks.pkl",
    )
    api_key = os.getenv("LLM_API_KEY", "")
    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
    if api_key:
        llm_client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=45.0,
            max_retries=0,
        )
    yield


app = FastAPI(title="Benchmarked Mini-Wikipedia RAG API", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2, description="User question")
    top_k: int = Field(default=5, ge=1, le=15)
    mode: str = Field(default="hybrid_rerank", pattern="^(hybrid_rerank|hybrid|dense|sparse)$")


class RetrievedPassage(BaseModel):
    passage_id: int
    text: str
    score: float
    rerank_score: float | None = None
    faiss_rank: int | None
    faiss_score: float | None
    bm25_rank: int | None
    bm25_score: float | None


class QueryResponse(BaseModel):
    question: str
    answer: str
    mode: str
    latency_ms: float
    passages: list[RetrievedPassage]


@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "indexed_chunks": len(retriever.chunks) if retriever else 0,
        "llm_configured": llm_client is not None,
        "llm_model": LLM_MODEL,
    }


@app.post("/ask", response_model=QueryResponse)
def ask_question(req: QueryRequest):
    if retriever is None:
        raise HTTPException(status_code=503, detail="Retriever not initialized.")

    t0 = time.perf_counter()
    retrieved = retriever.retrieve(query=req.question, top_k=req.top_k, mode=req.mode)
    t_ret = time.perf_counter()
    print(f"[ASK] Retrieval finished in {(t_ret - t0) * 1000:.1f} ms | Calling {LLM_MODEL}...")

    if not llm_client:
        raise HTTPException(
            status_code=500,
            detail="LLM_API_KEY is missing in .env. Set it to generate answers.",
        )

    context_blocks = "\n\n".join(
        f"[Passage {p['passage_id']}]\n{p['text']}" for p in retrieved
    )

    system_prompt = (
        "You are a precise factual Q&A assistant. Answer the user's question using ONLY "
        "the provided Wikipedia passages. Cite passage IDs inline like [Passage 12]. "
        "If the passages do not contain the answer, state that clearly without guessing."
    )
    user_prompt = f"Context Passages:\n{context_blocks}\n\nQuestion: {req.question}"

    request_kwargs = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
    }
    if LLM_REASONING_EFFORT:
        request_kwargs["reasoning_effort"] = LLM_REASONING_EFFORT

    try:
        completion = llm_client.chat.completions.create(**request_kwargs)
        answer_text = completion.choices[0].message.content.strip()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM API error: {exc}") from exc

    t_end = time.perf_counter()
    print(f"[ASK] LLM responded in {(t_end - t_ret) * 1000:.1f} ms")
    latency_ms = round((t_end - t0) * 1000, 1)

    return QueryResponse(
        question=req.question,
        answer=answer_text,
        mode=req.mode,
        latency_ms=latency_ms,
        passages=[RetrievedPassage(**p) for p in retrieved],
    )