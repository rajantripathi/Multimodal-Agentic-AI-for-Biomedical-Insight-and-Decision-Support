from __future__ import annotations

from agents.ehr_agent import EHRAgent
from schemas.inputs import CaseInput


def _run_text(text: str):
    case = CaseInput(case_id="c1", question="q", clinical_text=text, metadata={})
    return EHRAgent().run(case)


def test_age_extraction_matches_explicit_age_patterns() -> None:
    output = _run_text("Age: 58. Family history present.")
    claims = [f.claim for f in output.findings]
    assert "Patient age feature captured: 58" in claims


def test_age_extraction_does_not_capture_unrelated_numbers() -> None:
    output = _run_text("Glucose 120 noted. Blood pressure 130/80. No age documented.")
    claims = [f.claim for f in output.findings]
    assert not any(claim.startswith("Patient age feature captured:") for claim in claims)
