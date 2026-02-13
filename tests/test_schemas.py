from __future__ import annotations

from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding, VerifierOutput


def test_case_input_model_dump_serializable() -> None:
    case = CaseInput(case_id="c1", question="q", metadata={"a": 1})
    dumped = case.model_dump()
    assert dumped["case_id"] == "c1"


def test_agent_output_model_dump_serializable() -> None:
    output = AgentOutput(
        modality="vision",
        findings=[
            Finding(
                claim="x",
                score=0.5,
                rationale="r",
                evidence=[EvidenceItem(type="feature", content="c")],
            )
        ],
        confidence=0.5,
        limits=[],
        metadata={},
    )
    dumped = output.model_dump()
    assert dumped["modality"] == "vision"


def test_verifier_output_model_dump_serializable() -> None:
    out = VerifierOutput(
        consensus=[],
        contradictions=[],
        missing_info=[],
        uncertainty_summary="u",
        final_json={},
        audit_trail={},
    )
    dumped = out.model_dump()
    assert "uncertainty_summary" in dumped
