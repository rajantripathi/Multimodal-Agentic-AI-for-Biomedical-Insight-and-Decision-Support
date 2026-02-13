from __future__ import annotations

from typing import Dict, List


class ChromaStore:
    """Optional Chroma integration; not required for default offline TF-IDF flow."""

    def __init__(self) -> None:
        try:
            import chromadb  # type: ignore
        except ImportError as exc:
            raise RuntimeError("chromadb is not installed; install it to enable Chroma integration") from exc
        self._client = chromadb.Client()

    def upsert(self, docs: List[Dict[str, object]]) -> None:
        _ = docs

    def query(self, query_text: str, k: int = 3) -> List[Dict[str, object]]:
        _ = (query_text, k)
        return []
