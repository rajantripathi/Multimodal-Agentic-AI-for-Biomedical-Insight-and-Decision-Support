from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def load_corpus(path: str = "data/processed/papers.jsonl") -> List[Dict[str, object]]:
    docs: List[Dict[str, object]] = []
    corpus_path = Path(path)
    if not corpus_path.exists():
        return docs

    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            docs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return docs
