import json
import re
from pathlib import Path

try:
    import chromadb  # type: ignore
except ImportError:
    chromadb = None

from rank_bm25 import BM25Okapi

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except ImportError:
    SentenceTransformer = None

BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_DIR = BASE_DIR / ".chroma"
BM25_PATH = BASE_DIR / "data/bm25_chunks.jsonl"
COLLECTION_NAME = "rag_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class HybridRetriever:
    def __init__(self, embed_model: str = EMBED_MODEL) -> None:
        if not BM25_PATH.exists():
            raise FileNotFoundError(f"Missing {BM25_PATH}. Run python -m src.ingest first.")

        self.chunks: list[dict] = []
        with BM25_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.chunks.append(json.loads(line))

        self.id_to_chunk = {c["id"]: c for c in self.chunks}
        corpus_tokens = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        self.embedder = None
        self.collection = None
        self.vector_enabled = False

        if SentenceTransformer is not None and chromadb is not None and CHROMA_DIR.exists():
            try:
                self.embedder = SentenceTransformer(embed_model)
                client = chromadb.PersistentClient(path=str(CHROMA_DIR))
                self.collection = client.get_collection(COLLECTION_NAME)
                self.vector_enabled = True
            except Exception:
                self.embedder = None
                self.collection = None
                self.vector_enabled = False

    def search(
        self,
        query: str,
        top_k: int = 5,
        candidates: int = 15,
        rrf_k: int = 60,
        source_filter: str | None = None,
    ) -> list[dict]:
        # 1. BM25 ranking (optional source filter)
        bm25_scores = self.bm25.get_scores(tokenize(query))
        eligible_indices = [
            i
            for i, c in enumerate(self.chunks)
            if source_filter is None or c["metadata"].get("source") == source_filter
        ]
        bm25_top_idx = sorted(
            eligible_indices, key=lambda i: bm25_scores[i], reverse=True
        )[:candidates]

        scores: dict[str, float] = {}
        for rank, idx in enumerate(bm25_top_idx, start=1):
            cid = self.chunks[idx]["id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        # 2. Dense vector ranking (only when embeddings + Chroma collection are available)
        if self.vector_enabled and self.embedder is not None and self.collection is not None:
            q_emb = self.embedder.encode([query], normalize_embeddings=True).tolist()
            where_clause = {"source": source_filter} if source_filter else None
            vec_res = self.collection.query(
                query_embeddings=q_emb,
                n_results=candidates,
                where=where_clause,
            )
            vec_ids = vec_res["ids"][0] if vec_res.get("ids") else []

            for rank, cid in enumerate(vec_ids, start=1):
                if cid in self.id_to_chunk:
                    scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank)

        ranked_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_k]
        results = []
        for cid in ranked_ids:
            chunk = dict(self.id_to_chunk[cid])
            chunk["rrf_score"] = round(scores[cid], 5)
            results.append(chunk)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever()
    hits = retriever.search(
        "Semester V VI machine learning credits syllabus",
        top_k=3,
        source_filter="CSE(AIML)_NEP_SEM V-VI.pdf",
    )
    for h in hits:
        m = h["metadata"]
        print(f"[{m['source']} p.{m['page']} | score={h['rrf_score']}] {h['text'][:160]}...")