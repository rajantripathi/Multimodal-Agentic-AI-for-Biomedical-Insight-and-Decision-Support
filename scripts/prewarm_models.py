from __future__ import annotations

from runtime.config import get_runtime_config


def main() -> None:
    cfg = get_runtime_config()

    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:
        print(f"huggingface_hub unavailable: {exc}")
        return

    model_ids = [cfg.vision_model_id, cfg.ehr_model_id, cfg.lit_embed_model_id]
    for model_id in model_ids:
        try:
            snapshot_download(
                repo_id=model_id,
                cache_dir=cfg.hf_home,
                token=(cfg.hf_token or None),
                local_files_only=False,
            )
            print(f"prefetched={model_id}")
        except Exception as exc:  # pragma: no cover - network/runtime dependent
            print(f"prefetch_failed={model_id} error={exc}")


if __name__ == "__main__":
    main()
