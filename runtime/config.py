from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

try:
    from dotenv import load_dotenv
except Exception:  # pragma: no cover - optional dependency
    load_dotenv = None


@dataclass(frozen=True)
class RuntimeConfig:
    hf_token: str
    hf_home: str
    transformers_cache: str
    torch_home: str
    device: str
    vision_model_id: str
    ehr_model_id: str
    lit_embed_model_id: str
    use_real_vision: bool
    use_real_ehr: bool
    use_real_literature: bool
    inference_timeout_seconds: float
    literature_backend: str
    literature_corpus_path: str
    embeddings_cache_path: str


def _to_bool(value: str, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _to_float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


@lru_cache(maxsize=1)
def get_runtime_config() -> RuntimeConfig:
    if load_dotenv is not None:
        load_dotenv(override=False)

    hf_home = os.getenv("HF_HOME", "/mnt/models/hf_cache")
    transformers_cache = os.getenv("TRANSFORMERS_CACHE", hf_home)
    torch_home = os.getenv("TORCH_HOME", "/mnt/models/torch_cache")
    os.environ.setdefault("HF_HOME", hf_home)
    os.environ.setdefault("TRANSFORMERS_CACHE", transformers_cache)
    os.environ.setdefault("TORCH_HOME", torch_home)
    use_real_literature = _to_bool(os.getenv("USE_REAL_LITERATURE"), False)

    return RuntimeConfig(
        hf_token=os.getenv("HF_TOKEN", ""),
        hf_home=hf_home,
        transformers_cache=transformers_cache,
        torch_home=torch_home,
        device=os.getenv("DEVICE", "cpu").strip().lower() or "cpu",
        vision_model_id=os.getenv("VISION_MODEL_ID", "google/vit-base-patch16-224"),
        ehr_model_id=os.getenv("EHR_MODEL_ID", "facebook/bart-large-mnli"),
        lit_embed_model_id=os.getenv("LIT_EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"),
        use_real_vision=_to_bool(os.getenv("USE_REAL_VISION"), False),
        use_real_ehr=_to_bool(os.getenv("USE_REAL_EHR"), False),
        use_real_literature=use_real_literature,
        inference_timeout_seconds=_to_float(os.getenv("INFERENCE_TIMEOUT_SECONDS"), 20.0),
        literature_backend=("embedding" if use_real_literature else "tfidf"),
        literature_corpus_path=os.getenv("LITERATURE_CORPUS_PATH", "data/processed/papers.jsonl"),
        embeddings_cache_path=os.getenv("LIT_EMBED_CACHE_PATH", "data/processed/lit_embeddings.npz"),
    )
