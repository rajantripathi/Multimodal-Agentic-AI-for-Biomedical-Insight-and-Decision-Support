from __future__ import annotations

from unittest.mock import patch

from orchestrator.graph import run_pipeline_fallback
from schemas.inputs import CaseInput


def test_fallback_survives_agent_exception() -> None:
    case = CaseInput(case_id="c1", question="q", metadata={})
    with patch("orchestrator.graph.GenomicsAgent.run", side_effect=RuntimeError("boom")):
        output = run_pipeline_fallback(case)

    genomics_audit = output.audit_trail["genomics"]
    assert genomics_audit["findings"] == []
    assert genomics_audit["metadata"]["error"] == "boom"
    assert any("genomics agent failed: RuntimeError" in lim for lim in genomics_audit["limits"])
