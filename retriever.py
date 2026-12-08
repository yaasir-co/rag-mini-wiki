import pickle
import re
from pathlib import Path
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer


class HybridRetriever:
    def __init__(
        self,
        index_path: str = "artifacts/index.faiss",
        chunks_path: str = "artifacts/chunks.pkl",
        reranker_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2",
    ):
        idx_file = Path(index_path)
        chk_file = Path(chunks_path)

        if not idx_file.exists() or not chk_file.exists():
            raise FileNotFoundError(
                f"Missing artifacts. Ensure '{index_path}' and '{chunks_path}' exist."
            )

        self.index = faiss.read_index(str(idx_file))

        with open(chk_file, "rb") as f:
            payload = pickle.load(f)

        self.model_name: str = payload["model_name"]
        self.chunks: list[dict] = payload["chunks"]

        if self.index.ntotal != len(self.chunks):
            raise RuntimeError(
                f"Index count ({self.index.ntotal}) does not match chunk count ({len(self.chunks)})."
            )

        self.embedder = SentenceTransformer(self.model_name, device="cpu")
        self.reranker = CrossEncoder(reranker_model, device="cpu")

        tokenized_corpus = [self._tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(tokenized_corpus)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())

    def _search_dense(self, query: str, top_k: int) -> dict[int, tuple[int, float]]:
        q_vec = self.embedder.encode(
            [query], normalize_embeddings=True, convert_to_numpy=True
        ).astype("float32")
        scores, indices = self.index.search(q_vec, top_k)

        results = {}
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx != -1:
                results[int(idx)] = (rank, float(score))
        return results

    def _search_bm25(self, query: str, top_k: int) -> dict[int, tuple[int, float]]:
        scores = self.bm25.get_scores(self._tokenize(query))
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = {}
        for rank, idx in enumerate(top_indices, start=1):
            results[int(idx)] = (rank, float(scores[idx]))
        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        candidate_k: int = 20,
        rrf_k: int = 60,
    ) -> list[dict]:
        """
        Retrieve top_k passages using 'hybrid_rerank', 'hybrid', 'dense', or 'sparse'.
        """
        mode = mode.lower()
        use_hybrid = mode in {"hybrid", "hybrid_rerank"}
        fetch_k = candidate_k if use_hybrid else top_k

        dense_hits = self._search_dense(query, fetch_k) if mode in {"hybrid_rerank", "hybrid", "dense"} else {}
        bm25_hits = self._search_bm25(query, fetch_k) if mode in {"hybrid_rerank", "hybrid", "sparse"} else {}

        candidate_ids = set(dense_hits.keys()) | set(bm25_hits.keys())
        scored_candidates = []

        for doc_idx in candidate_ids:
            d_rank, d_score = dense_hits.get(doc_idx, (None, None))
            b_rank, b_score = bm25_hits.get(doc_idx, (None, None))

            if mode == "dense":
                final_score = d_score if d_score is not None else 0.0
            elif mode == "sparse":
                final_score = b_score if b_score is not None else 0.0
            else:
                rrf_score = 0.0
                if d_rank is not None:
                    rrf_score += 1.0 / (rrf_k + d_rank)
                if b_rank is not None:
                    rrf_score += 1.0 / (rrf_k + b_rank)
                final_score = rrf_score

            scored_candidates.append({
                "chunk_index": doc_idx,
                "passage_id": self.chunks[doc_idx]["id"],
                "text": self.chunks[doc_idx]["text"],
                "score": round(final_score, 5),
                "rerank_score": None,
                "faiss_rank": d_rank,
                "faiss_score": round(d_score, 4) if d_score is not None else None,
                "bm25_rank": b_rank,
                "bm25_score": round(b_score, 4) if b_score is not None else None,
            })

        scored_candidates.sort(key=lambda x: x["score"], reverse=True)

        if mode == "hybrid_rerank" and scored_candidates:
            pool = scored_candidates[:candidate_k]
            pairs = [(query, item["text"]) for item in pool]
            ce_scores = self.reranker.predict(pairs)

            for item, ce_score in zip(pool, ce_scores):
                item["rerank_score"] = round(float(ce_score), 4)
                item["score"] = round(float(ce_score), 4)

            pool.sort(key=lambda x: x["score"], reverse=True)
            return pool[:top_k]

        return scored_candidates[:top_k]