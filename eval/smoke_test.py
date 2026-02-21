from __future__ import annotations

import tempfile
from pathlib import Path

from connectors.local_files import load_case_from_directory
from orchestrator.graph import run_pipeline
from orchestrator.run import run_case


def main() -> None:
    case_dir = "sample_cases/case_01"
    first = run_case(case_dir)
    second = run_case(case_dir)

    assert first == second, "Smoke test failed: output is not deterministic"
    assert "audit_trail" in first, "Smoke test failed: missing audit trail"

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp_csv:
        tmp_path = tmp_csv.name
    try:
        case_input = load_case_from_directory(case_dir)
        case_input = case_input.model_copy(update={"genomics_path": tmp_path})
        fallback_first = run_pipeline(case_input).model_dump()
        fallback_second = run_pipeline(case_input).model_dump()
        assert fallback_first == fallback_second, "Smoke test failed: fallback output is not deterministic"
        assert (
            "Additional genomics evidence is needed." not in fallback_first.get("missing_info", [])
        ), "Smoke test failed: genomics missing_info present despite fallback"
        genomics_meta = fallback_first.get("audit_trail", {}).get("genomics", {}).get("metadata", {})
        assert genomics_meta.get("fallback_used") is True, "Smoke test failed: expected fallback_used=true"
        assert (
            genomics_meta.get("genomics_effective_path") == "genomics.csv"
        ), "Smoke test failed: genomics_effective_path is not normalized"
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    print("Smoke test passed")


if __name__ == "__main__":
    main()
