from __future__ import annotations

from pathlib import Path
from typing import List

from agents.base import BaseAgent, sort_findings
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding


class VisionAgent(BaseAgent):
    modality = "vision"

    def run(self, case_input: CaseInput) -> AgentOutput:
        findings: List[Finding] = []
        limits: List[str] = [
            "Mock vision inference only; no diagnostic imaging model is loaded.",
            "TODO: Add optional transformers vision pipeline hook (lazy-loaded, no default downloads).",
        ]
        image_path = case_input.image_path
        if image_path and Path(image_path).exists():
            findings = [
                Finding(
                    claim="Visual pattern suggests benign morphology",
                    score=0.72,
                    rationale="Observed smooth boundary and low texture heterogeneity in placeholder image.",
                    evidence=[
                        EvidenceItem(type="feature", content="border_smoothness=high", source=image_path, score=0.72),
                        EvidenceItem(type="feature", content="texture_irregularity=low", source=image_path, score=0.68),
                    ],
                ),
                Finding(
                    claim="Mild shape asymmetry warrants corroboration",
                    score=0.54,
                    rationale="Simple heuristic marks slight shape deviation from circular form.",
                    evidence=[
                        EvidenceItem(type="feature", content="shape_asymmetry=mild", source=image_path, score=0.54),
                    ],
                ),
            ]
        else:
            limits.append("No image available; vision findings omitted.")

        sorted_findings = sort_findings(findings)
        confidence = sorted_findings[0].score if sorted_findings else 0.2
        return AgentOutput(
            modality="vision",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={"image_path": image_path, "mock_mode": True},
        )
