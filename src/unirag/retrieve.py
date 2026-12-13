"""Keyword, semantic and hybrid search with re-ranking."""
import json
import re
from functools import lru_cache

from . import config

MODES = ("bm25", "dense", "hybrid", "hybrid_rerank")


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[str]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: each ranking adds 1 / (k + rank) to a document's score."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: -item[1])


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


@lru_cache(maxsize=1)
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.RERANK_MODEL, device="cpu", max_length=512)


@lru_cache(maxsize=1)
def chroma_client():
    import chromadb
    from chromadb.config import Settings
    config.INDEX_DIR.mkdir(exist_ok=True)
    return chromadb.PersistentClient(path=str(config.INDEX_DIR / "chroma"),
                                     settings=Settings(anonymized_telemetry=False))


def embed_passages(texts: list[str]):
    # E5 expects "passage:" and "query:" prefixes
    return embedder().encode([f"passage: {t}" for t in texts],
                             normalize_embeddings=True, batch_size=16).tolist()


def embed_query(text: str):
    return embedder().encode([f"query: {text}"], normalize_embeddings=True).tolist()


class Retriever:
    def __init__(self, chunk_set: str = config.DEFAULT_CHUNKS):
        from rank_bm25 import BM25Okapi
        path = config.PROCESSED_DIR / f"chunks_{chunk_set}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run: python -m unirag.ingest")
        with path.open(encoding="utf-8") as f:
            self.chunks = {c["id"]: c for c in map(json.loads, f)}
        self.ids = list(self.chunks)
        self.bm25 = BM25Okapi([tokenize(c["section"] + " " + c["text"])
                               for c in self.chunks.values()])
        self.collection = chroma_client().get_collection(f"chunks_{chunk_set}")

    def _bm25(self, query: str, n: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: -scores[i])[:n]
        return [(self.ids[i], float(scores[i])) for i in order if scores[i] > 0]

    def _dense(self, query: str, n: int) -> list[tuple[str, float]]:
        res = self.collection.query(query_embeddings=embed_query(query),
                                    n_results=min(n, len(self.ids)))
        return [(i, 1.0 - d) for i, d in zip(res["ids"][0], res["distances"][0])]

    def _rerank(self, query: str, ids: list[str]) -> list[tuple[str, float]]:
        pairs = [(query, f'{self.chunks[i]["section"]}\n{self.chunks[i]["text"]}') for i in ids]
        scores = reranker().predict(pairs, show_progress_bar=False)
        return sorted(zip(ids, map(float, scores)), key=lambda item: -item[1])

    def search(self, query: str, mode: str = "hybrid_rerank", k: int = config.TOP_K) -> list[dict]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        n = max(k, config.CANDIDATES)
        if mode == "bm25":
            ranked = self._bm25(query, n)
        elif mode == "dense":
            ranked = self._dense(query, n)
        else:
            ranked = rrf([[i for i, _ in self._bm25(query, n)],
                          [i for i, _ in self._dense(query, n)]])
            if mode == "hybrid_rerank":
                ranked = self._rerank(query, [i for i, _ in ranked[:n]])
        return [{**self.chunks[i], "score": s} for i, s in ranked[:k]]
