import os
import time
from datasets import load_dataset
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI
from openai import OpenAI
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import Faithfulness, ResponseRelevancy
from retriever import HybridRetriever

load_dotenv()

NUM_SAMPLES = 20  # Keep modest on free-tier API rate limits (~10-15 RPM)
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-3.5-flash-lite")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")

if not LLM_API_KEY:
    raise RuntimeError("LLM_API_KEY missing in .env")

# 1. Initialize local retriever & generator client
retriever = HybridRetriever()
gen_client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL, timeout=60.0, max_retries=2)

# 2. Load test questions from Hugging Face
qa_ds = load_dataset("rag-datasets/rag-mini-wikipedia", "question-answer", split="test")
test_rows = [row for row in qa_ds if row["answer"].strip().lower() not in {"yes", "no", ""}][:NUM_SAMPLES]

samples: list[SingleTurnSample] = []
print(f"Generating RAG answers for {len(test_rows)} test questions...")

for i, row in enumerate(test_rows, start=1):
    question = row["question"]
    gold_answer = row["answer"]
    passages = retriever.retrieve(question, top_k=5, mode="hybrid_rerank")
    contexts = [p["text"] for p in passages]

    context_blocks = "\n\n".join(f"[Passage {p['passage_id']}]\n{p['text']}" for p in passages)
    completion = gen_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "Answer the question using ONLY the provided Wikipedia passages. "
                    "Cite passage IDs inline like [Passage 12]. Be concise and factual."
                ),
            },
            {"role": "user", "content": f"Context:\n{context_blocks}\n\nQuestion: {question}"},
        ],
        temperature=0.1,
    )
    response_text = completion.choices[0].message.content.strip()

    samples.append(
        SingleTurnSample(
            user_input=question,
            response=response_text,
            retrieved_contexts=contexts,
            reference=gold_answer,
        )
    )
    print(f"[{i}/{len(test_rows)}] Done: {question[:60]}...")
    time.sleep(4.0)  # Gentle pacing for free-tier RPM limits

# 3. Configure Ragas Judge (LLM via .env + local MiniLM embeddings)
judge_llm = LangchainLLMWrapper(
    ChatOpenAI(
        model=LLM_MODEL,
        api_key=LLM_API_KEY,
        base_url=LLM_BASE_URL,
        temperature=0,
    )
)
judge_embeddings = LangchainEmbeddingsWrapper(
    HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
)

eval_dataset = EvaluationDataset(samples=samples)
metrics = [
    Faithfulness(llm=judge_llm),
    ResponseRelevancy(llm=judge_llm, embeddings=judge_embeddings),
]

print("\nRunning Ragas Faithfulness & Answer Relevancy evaluation...")
scores = evaluate(dataset=eval_dataset, metrics=metrics)

df_scores = scores.to_pandas()
df_scores.to_csv("ragas_eval_results.csv", index=False)

print("\n=== Ragas Generation Benchmark Summary ===")
print(scores)
print("Detailed per-question scores saved to ragas_eval_results.csv")