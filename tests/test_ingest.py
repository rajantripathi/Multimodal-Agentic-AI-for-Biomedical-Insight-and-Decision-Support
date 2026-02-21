from __future__ import annotations

from vectorstore.ingest import load_corpus


def test_load_corpus_skips_malformed_jsonl_lines(tmp_path) -> None:
    corpus = tmp_path / "papers.jsonl"
    corpus.write_text(
        '\n'.join(
            [
                '{"corpus_id":"p1","title":"Valid A","year":2020,"abstract":"x"}',
                '{"corpus_id":"bad",',
                '{"corpus_id":"p2","title":"Valid B","year":2021,"abstract":"y"}',
            ]
        ),
        encoding="utf-8",
    )

    docs = load_corpus(str(corpus))
    assert [str(d.get("corpus_id")) for d in docs] == ["p1", "p2"]
