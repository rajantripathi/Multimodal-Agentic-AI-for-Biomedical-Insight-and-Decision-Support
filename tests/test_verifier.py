from __future__ import annotations

from agents.verifier_agent import VerifierAgent
from schemas.outputs import AgentOutput, EvidenceItem, Finding


def _finding(claim: str, score: float) -> Finding:
    return Finding(claim=claim, score=score, rationale="r", evidence=[EvidenceItem(type="rule", content="x")])


def test_verifier_detects_contradiction_and_audit_trail_keys() -> None:
    outputs = {
        "vision": AgentOutput(
            modality="vision",
            findings=[_finding("Visual pattern suggests benign morphology", 0.7)],
            confidence=0.7,
            limits=[],
            metadata={},
        ),
        "ehr": AgentOutput(
            modality="ehr",
            findings=[_finding("Clinical narrative indicates high-risk concern", 0.85)],
            confidence=0.85,
            limits=[],
            metadata={},
        ),
        "genomics": AgentOutput(modality="genomics", findings=[], confidence=0.2, limits=[], metadata={}),
        "literature": AgentOutput(modality="literature", findings=[], confidence=0.2, limits=[], metadata={}),
    }

    result = VerifierAgent().run(outputs)

    assert result.contradictions, "Expected contradiction between benign vision and high-risk EHR"
    assert set(result.audit_trail.keys()) == {"vision", "ehr", "genomics", "literature"}


def test_consensus_order_is_deterministic() -> None:
    outputs = {
        "vision": AgentOutput(
            modality="vision",
            findings=[_finding("bbb", 0.5), _finding("aaa", 0.5)],
            confidence=0.5,
            limits=[],
            metadata={},
        ),
        "ehr": AgentOutput(modality="ehr", findings=[], confidence=0.1, limits=[], metadata={}),
        "genomics": AgentOutput(modality="genomics", findings=[], confidence=0.1, limits=[], metadata={}),
        "literature": AgentOutput(modality="literature", findings=[], confidence=0.1, limits=[], metadata={}),
    }
    result = VerifierAgent().run(outputs)
    claims = [f.claim for f in result.consensus]
    assert claims[:2] == ["aaa", "bbb"]


def test_verifier_missing_info_excludes_genomics_when_fallback_has_findings() -> None:
    outputs = {
        "vision": AgentOutput(modality="vision", findings=[], confidence=0.1, limits=[], metadata={}),
        "ehr": AgentOutput(modality="ehr", findings=[], confidence=0.1, limits=[], metadata={}),
        "literature": AgentOutput(modality="literature", findings=[], confidence=0.1, limits=[], metadata={}),
        "genomics": AgentOutput(
            modality="genomics",
            findings=[
                _finding(
                    "Demo fallback genomics signal (not from uploaded file): Mutation signal detected",
                    0.8,
                )
            ],
            confidence=0.8,
            limits=[],
            metadata={
                "fallback_used": True,
                "effective_genomics_path": "genomics.csv",
                "genomics_effective_path": "genomics.csv",
            },
        ),
    }
    result = VerifierAgent().run(outputs)
    assert "Additional genomics evidence is needed." not in result.missing_info


def test_contradiction_order_prioritizes_high_over_medium() -> None:
    outputs = {
        "vision": AgentOutput(
            modality="vision",
            findings=[_finding("Visual pattern suggests benign morphology", 0.7)],
            confidence=0.7,
            limits=[],
            metadata={},
        ),
        "ehr": AgentOutput(
            modality="ehr",
            findings=[
                _finding("Family history indicates elevated risk context", 0.82),
                _finding("Clinical narrative indicates high-risk concern", 0.86),
            ],
            confidence=0.86,
            limits=[],
            metadata={},
        ),
        "genomics": AgentOutput(
            modality="genomics",
            findings=[_finding("No actionable mutation signal detected", 0.45)],
            confidence=0.45,
            limits=[],
            metadata={},
        ),
        "literature": AgentOutput(modality="literature", findings=[], confidence=0.1, limits=[], metadata={}),
    }
    result = VerifierAgent().run(outputs)
    assert len(result.contradictions) == 2
    assert result.contradictions[0].severity == "high"
    assert result.contradictions[1].severity == "medium"
