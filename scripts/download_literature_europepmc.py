from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List
from urllib.parse import quote_plus
from urllib.request import urlopen

REQUIRED_KEYS = ["corpus_id", "title", "year", "abstract", "source_url", "license"]


def _validate_record(rec: Dict[str, object]) -> Dict[str, object]:
    out = {k: rec.get(k) for k in REQUIRED_KEYS}
    for key in REQUIRED_KEYS:
        if out.get(key) is None:
            out[key] = ""
    out["title"] = str(out["title"]).strip() or "Untitled"
    out["abstract"] = str(out["abstract"]).strip()
    out["year"] = str(out["year"]).strip() or "n/a"
    out["source_url"] = str(out["source_url"]).strip()
    out["license"] = str(out["license"]).strip() or "unknown"
    out["corpus_id"] = str(out["corpus_id"]).strip() or "unknown"
    return out


def fetch_europepmc(query: str, page_size: int, pages: int) -> List[Dict[str, object]]:
    records: List[Dict[str, object]] = []
    for page in range(1, pages + 1):
        url = (
            "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
            f"?query={quote_plus(query)}&format=json&pageSize={page_size}&page={page}"
        )
        with urlopen(url, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))

        result_list = payload.get("resultList", {}).get("result", [])
        if not result_list:
            break

        for item in result_list:
            title = str(item.get("title", "")).strip()
            abstract = str(item.get("abstractText", "")).strip()
            if not title and not abstract:
                continue
            source_url = str(item.get("fullTextUrlList", {}))
            records.append(
                _validate_record(
                    {
                        "corpus_id": item.get("id", ""),
                        "title": title,
                        "year": item.get("pubYear", ""),
                        "abstract": abstract,
                        "source_url": source_url,
                        "license": item.get("license", "unknown"),
                    }
                )
            )
    return records


def write_jsonl(records: List[Dict[str, object]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for rec in records:
            row = _validate_record(rec)
            json.dumps(row)  # validation step: ensure serializable
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download biomedical literature metadata to canonical JSONL.")
    parser.add_argument("--query", default="biomedical risk factors", help="Europe PMC search query")
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--pages", type=int, default=1)
    parser.add_argument("--output", default="data/processed/papers.jsonl")
    args = parser.parse_args()

    records = fetch_europepmc(query=args.query, page_size=args.page_size, pages=args.pages)
    write_jsonl(records, Path(args.output))
    print(f"wrote_records={len(records)} output={args.output}")


if __name__ == "__main__":
    main()
