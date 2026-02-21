from __future__ import annotations

from vectorstore.retrieve import retrieve_top_k


def test_retrieve_embedding_backend_falls_back_to_tfidf(tmp_path) -> None:
    corpus = tmp_path / "papers.jsonl"
    corpus.write_text(
        "\n".join(
            [
                '{"corpus_id":"p1","title":"Gene risk factors","year":2022,"abstract":"risk signal"}',
                '{"corpus_id":"p2","title":"Benign tissue","year":2021,"abstract":"low concern"}',
            ]
        ),
        encoding="utf-8",
    )

    docs = retrieve_top_k(
        query="risk",
        k=1,
        backend="embedding",
        corpus_path=str(corpus),
        model_id="not-a-real-model",
        embeddings_cache_path=str(tmp_path / "cache.npz"),
    )
    assert len(docs) == 1
    assert docs[0]["corpus_id"] == "p1"
