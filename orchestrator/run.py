from __future__ import annotations

import argparse
import json

from connectors.local_files import load_case_from_directory
from orchestrator.graph import run_pipeline

DISCLAIMER = (
    "DISCLAIMER: Research/competition prototype only. Not for clinical diagnosis, treatment, or medical decision-making."
)


def run_case(case_dir: str) -> dict:
    case_input = load_case_from_directory(case_dir)
    verifier_output = run_pipeline(case_input)
    return verifier_output.model_dump()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multimodal biomedical prototype pipeline")
    parser.add_argument("case_dir", help="Path to case directory, e.g. sample_cases/case_01")
    args = parser.parse_args()

    print(DISCLAIMER)
    result = run_case(args.case_dir)
    genomics_meta = result.get("audit_trail", {}).get("genomics", {}).get("metadata", {})
    if genomics_meta.get("fallback_used"):
        effective_path = genomics_meta.get("genomics_effective_path") or genomics_meta.get("effective_genomics_path")
        print(
            "NOTE: Genomics demo fallback used "
            f"({effective_path}) "
            f"because: {genomics_meta.get('fallback_reason')}"
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
