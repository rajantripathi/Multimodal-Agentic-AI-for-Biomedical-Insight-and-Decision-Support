from __future__ import annotations


def main() -> None:
    try:
        import torch
    except Exception as exc:
        print(f"torch import failed: {exc}")
        return

    print(f"cuda_available={torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"device_name={torch.cuda.get_device_name(0)}")
        print(f"cuda_version={torch.version.cuda}")


if __name__ == "__main__":
    main()
