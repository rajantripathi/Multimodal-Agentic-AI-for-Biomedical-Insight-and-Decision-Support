from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import pandas as pd

GENE_COLS = ("gene", "gene_symbol", "symbol")
EXPR_COLS = ("expression", "expr", "value", "tpm")


def analyze_file(path: Path) -> Dict[str, object]:
    report: Dict[str, object] = {
        "file": str(path),
        "exists": path.exists(),
        "rows": 0,
        "columns": [],
        "missing_gene_column": True,
        "missing_expression_column": True,
        "non_numeric_expression_rate": None,
        "null_rate": {},
        "parse_error": None,
    }

    if not path.exists():
        return report

    try:
        df = pd.read_csv(path, on_bad_lines="skip", engine="python")
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, ValueError, csv.Error) as exc:
        report["parse_error"] = str(exc)
        return report

    report["rows"] = int(df.shape[0])
    report["columns"] = [str(c) for c in df.columns]

    lower_cols = {str(c).lower(): str(c) for c in df.columns}
    gene_col = next((lower_cols[c] for c in GENE_COLS if c in lower_cols), None)
    expr_col = next((lower_cols[c] for c in EXPR_COLS if c in lower_cols), None)

    report["missing_gene_column"] = gene_col is None
    report["missing_expression_column"] = expr_col is None

    null_rate = {}
    for col in df.columns:
        null_rate[str(col)] = float(df[col].isna().mean()) if len(df) else 0.0
    report["null_rate"] = null_rate

    if expr_col is not None and len(df):
        coerced = pd.to_numeric(df[expr_col], errors="coerce")
        report["non_numeric_expression_rate"] = float(coerced.isna().mean())

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate genomics CSV quality report.")
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--output", default="data/processed/genomics_qc.json")
    args = parser.parse_args()

    reports: List[Dict[str, object]] = [analyze_file(Path(p)) for p in args.paths]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"wrote_reports={len(reports)} output={args.output}")


if __name__ == "__main__":
    main()
