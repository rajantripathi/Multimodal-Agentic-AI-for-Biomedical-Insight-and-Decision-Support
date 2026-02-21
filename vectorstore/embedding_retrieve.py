from __future__ import annotations

import hashlib
from typing import Dict, List

import numpy as np

from vectorstore.ingest import load_corpus


class EmbeddingRetriever:
    def __init__(self, model_id: str) -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except Exception as exc:  # pragma: no cover - optional dependency path
            raise RuntimeError("sentence-transformers is not installed") from exc
        self._model_id = model_id
        self._model = SentenceTransformer(model_id)

    def _doc_text(self, doc: Dict[str, object]) -> str:
        return f"{doc.get('title', '')}\n{doc.get('abstract', '')}".strip()

    def _cache_key(self, docs: List[Dict[str, object]]) -> str:
        joined = "|".join(str(d.get("corpus_id", "")) for d in docs)
        return hashlib.sha1(f"{self._model_id}:{joined}".encode("utf-8")).hexdigest()

    def _encode(self, texts: List[str]) -> np.ndarray:
        embs = self._model.encode(texts, normalize_embeddings=True)
        return np.asarray(embs, dtype=np.float32)

    def retrieve(
        self,
        query: str,
        k: int,
        corpus_path: str,
        embeddings_cache_path: str,
    ) -> List[Dict[str, object]]:
        docs = load_corpus(path=corpus_path)
        if not docs:
            return []

        texts = [self._doc_text(doc) for doc in docs]
        cache_key = self._cache_key(docs)
        embeddings: np.ndarray

        try:
            payload = np.load(embeddings_cache_path, allow_pickle=False)
            if str(payload["key"]) == cache_key:
                embeddings = payload["embeddings"]
            else:
                raise ValueError("embedding cache key mismatch")
        except Exception:
            embeddings = self._encode(texts)
            np.savez_compressed(embeddings_cache_path, key=cache_key, embeddings=embeddings)

        q = self._encode([query])[0]
        sims = embeddings @ q

        ranked_idx = sorted(
            range(len(docs)),
            key=lambda idx: (
                -float(sims[idx]),
                str(docs[idx].get("corpus_id", "")),
            ),
        )

        out: List[Dict[str, object]] = []
        for idx in ranked_idx[:k]:
            item = dict(docs[idx])
            item["score"] = float(sims[idx])
            out.append(item)
        return out
