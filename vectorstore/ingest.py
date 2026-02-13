from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List


def load_corpus(path: str = "sample_cases/literature_corpus/papers.jsonl") -> List[Dict[str, object]]:
    docs: List[Dict[str, object]] = []
    corpus_path = Path(path)
    if not corpus_path.exists():
        return docs

    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        docs.append(json.loads(line))
    return docs
