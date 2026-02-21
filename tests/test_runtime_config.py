from __future__ import annotations

from runtime.config import get_runtime_config


def test_runtime_defaults_to_safe_mode(monkeypatch) -> None:
    monkeypatch.delenv("USE_REAL_VISION", raising=False)
    monkeypatch.delenv("USE_REAL_EHR", raising=False)
    monkeypatch.delenv("USE_REAL_LITERATURE", raising=False)
    monkeypatch.delenv("DEVICE", raising=False)

    get_runtime_config.cache_clear()
    cfg = get_runtime_config()

    assert cfg.use_real_vision is False
    assert cfg.use_real_ehr is False
    assert cfg.use_real_literature is False
    assert cfg.device in {"cpu", "cuda"}
    get_runtime_config.cache_clear()


def test_runtime_uses_embedding_backend_when_enabled(monkeypatch) -> None:
    monkeypatch.setenv("USE_REAL_LITERATURE", "true")
    get_runtime_config.cache_clear()
    cfg = get_runtime_config()

    assert cfg.literature_backend == "embedding"
    get_runtime_config.cache_clear()
