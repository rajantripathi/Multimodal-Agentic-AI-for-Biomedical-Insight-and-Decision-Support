from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

REQUIRED_HEADERS = ["image_path", "label", "split", "source", "license"]


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return [{k: str(v or "").strip() for k, v in row.items()} for row in reader]


def normalize(rows: List[Dict[str, str]], base_dir: Path) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for row in rows:
        image_path = row.get("image_path", "")
        if not image_path:
            continue
        full_path = str((base_dir / image_path).resolve()) if not Path(image_path).is_absolute() else image_path
        out.append(
            {
                "image_path": full_path,
                "label": row.get("label", "unknown"),
                "split": row.get("split", "train"),
                "source": row.get("source", "unknown"),
                "license": row.get("license", "unknown"),
            }
        )
    return out


def write_rows(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=REQUIRED_HEADERS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize vision dataset manifest.")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="data/processed/vision_manifest.csv")
    parser.add_argument("--base-dir", default=".")
    args = parser.parse_args()

    rows = read_rows(Path(args.input))
    normalized = normalize(rows, Path(args.base_dir))
    write_rows(Path(args.output), normalized)
    print(f"wrote_rows={len(normalized)} output={args.output}")


if __name__ == "__main__":
    main()
