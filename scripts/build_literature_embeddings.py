from __future__ import annotations

import argparse

from runtime.config import get_runtime_config
from vectorstore.retrieve import retrieve_top_k


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute and cache literature embeddings.")
    parser.add_argument("--query", default="biomedical risk factors")
    parser.add_argument("--k", type=int, default=1)
    args = parser.parse_args()

    cfg = get_runtime_config()
    docs = retrieve_top_k(
        query=args.query,
        k=args.k,
        backend="embedding",
        corpus_path=cfg.literature_corpus_path,
        model_id=cfg.lit_embed_model_id,
        embeddings_cache_path=cfg.embeddings_cache_path,
    )
    print(f"embedding_cache_built=true docs_returned={len(docs)} cache={cfg.embeddings_cache_path}")


if __name__ == "__main__":
    main()
