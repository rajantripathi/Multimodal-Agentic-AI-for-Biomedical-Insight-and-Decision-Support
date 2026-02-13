from __future__ import annotations

from typing import Dict, List


class FaissStore:
    """Optional acceleration path guarded by import checks."""

    def __init__(self) -> None:
        try:
            import faiss  # type: ignore
            import numpy  # type: ignore
        except ImportError as exc:
            raise RuntimeError("faiss-cpu/numpy not installed; FAISS acceleration unavailable") from exc
        self._faiss = faiss
        self._np = numpy

    def build(self, vectors: List[List[float]]) -> None:
        _ = vectors

    def search(self, query_vector: List[float], k: int = 3) -> List[Dict[str, object]]:
        _ = (query_vector, k)
        return []
