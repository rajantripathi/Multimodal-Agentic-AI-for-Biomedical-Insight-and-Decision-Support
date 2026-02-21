from __future__ import annotations

from typing import Dict, List

from schemas.outputs import AgentOutput, Contradiction


def detect_contradictions(agent_outputs: Dict[str, AgentOutput]) -> List[Contradiction]:
    contradictions: List[Contradiction] = []

    vision_claims = " ".join(f.claim.lower() for f in agent_outputs.get("vision", AgentOutput(modality="vision", findings=[], confidence=0.0)).findings)
    ehr_claims = " ".join(f.claim.lower() for f in agent_outputs.get("ehr", AgentOutput(modality="ehr", findings=[], confidence=0.0)).findings)

    if "benign" in vision_claims and "high-risk" in ehr_claims:
        contradictions.append(
            Contradiction(
                a="vision: benign morphology",
                b="ehr: high-risk concern",
                reason="Imaging heuristic suggests low risk while clinical narrative flags high risk.",
                severity="high",
            )
        )

    genomics_claims = " ".join(
        f.claim.lower() for f in agent_outputs.get("genomics", AgentOutput(modality="genomics", findings=[], confidence=0.0)).findings
    )

    if "no actionable mutation" in genomics_claims and "elevated risk" in ehr_claims:
        contradictions.append(
            Contradiction(
                a="genomics: no actionable mutation",
                b="ehr: elevated risk context",
                reason="Clinical risk factors may not be explained by present mutation heuristics.",
                severity="medium",
            )
        )

    severity_rank = {"high": 0, "medium": 1, "low": 2}
    return sorted(contradictions, key=lambda c: (severity_rank.get(c.severity, 99), c.a, c.b))
