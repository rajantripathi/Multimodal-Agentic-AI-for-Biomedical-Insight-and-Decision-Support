from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List

from vectorstore.embedding_retrieve import EmbeddingRetriever
from vectorstore.ingest import load_corpus


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9]+", (text or "").lower())


def _tfidf_scores(query: str, docs: List[Dict[str, object]]) -> List[Dict[str, object]]:
    tokenized_docs: List[List[str]] = []
    df_counter: Counter = Counter()

    for doc in docs:
        text = f"{doc.get('title', '')} {doc.get('abstract', '')}"
        tokens = _tokenize(text)
        tokenized_docs.append(tokens)
        df_counter.update(set(tokens))

    n_docs = max(len(docs), 1)
    query_tokens = _tokenize(query)
    query_counts = Counter(query_tokens)

    scored: List[Dict[str, object]] = []
    for doc, tokens in zip(docs, tokenized_docs):
        if not tokens:
            score = 0.0
        else:
            token_counts = Counter(tokens)
            norm = math.sqrt(sum((count / len(tokens)) ** 2 for count in token_counts.values())) or 1.0
            score = 0.0
            for tok, q_count in query_counts.items():
                tf = token_counts.get(tok, 0) / len(tokens)
                idf = math.log((n_docs + 1) / (1 + df_counter.get(tok, 0))) + 1
                score += q_count * tf * idf
            score = score / norm

        out = dict(doc)
        out["score"] = float(score)
        scored.append(out)

    return scored


def _rank(scored: List[Dict[str, object]], k: int) -> List[Dict[str, object]]:
    ranked = sorted(
        scored,
        key=lambda item: (
            -float(item.get("score", 0.0)),
            str(item.get("corpus_id", "")),
        ),
    )
    return ranked[:k]


def retrieve_top_k(
    query: str,
    k: int = 3,
    backend: str = "tfidf",
    corpus_path: str = "sample_cases/literature_corpus/papers.jsonl",
    model_id: str = "sentence-transformers/all-MiniLM-L6-v2",
    embeddings_cache_path: str = "data/processed/lit_embeddings.npz",
) -> List[Dict[str, object]]:
    docs = load_corpus(path=corpus_path)
    if not docs and corpus_path != "sample_cases/literature_corpus/papers.jsonl":
        docs = load_corpus(path="sample_cases/literature_corpus/papers.jsonl")

    if backend == "embedding":
        try:
            retriever = EmbeddingRetriever(model_id=model_id)
            return retriever.retrieve(
                query=query,
                k=k,
                corpus_path=corpus_path,
                embeddings_cache_path=embeddings_cache_path,
            )
        except Exception:
            pass

    scored = _tfidf_scores(query=query, docs=docs)
    return _rank(scored, k)
