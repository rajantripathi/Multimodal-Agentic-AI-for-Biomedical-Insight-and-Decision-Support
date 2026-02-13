from __future__ import annotations

import re
from typing import List

from agents.base import BaseAgent, sort_findings
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding


class EHRAgent(BaseAgent):
    modality = "ehr"

    def run(self, case_input: CaseInput) -> AgentOutput:
        text = (case_input.clinical_text or "").strip()
        text_lower = text.lower()

        findings: List[Finding] = []
        limits: List[str] = [
            "Rule-based extraction only; no clinical NLP model is used.",
        ]

        if not text:
            limits.append("No clinical text provided.")
        else:
            age_match = re.search(r"(?:age\s*:?\s*|)(\d{1,3})\s*(?:-year-old|year old|yo)?", text_lower)
            if age_match:
                age = int(age_match.group(1))
                findings.append(
                    Finding(
                        claim=f"Patient age feature captured: {age}",
                        score=0.51,
                        rationale="Age token extracted from clinical note.",
                        evidence=[EvidenceItem(type="feature", content=f"age={age}", source="clinical_note")],
                    )
                )

            family_keywords = ["family history", "mother", "father", "sister", "brother"]
            if any(keyword in text_lower for keyword in family_keywords):
                findings.append(
                    Finding(
                        claim="Family history indicates elevated risk context",
                        score=0.82,
                        rationale="Clinical note contains family history signals.",
                        evidence=[
                            EvidenceItem(type="feature", content="family_history_present=true", source="clinical_note", score=0.82)
                        ],
                    )
                )

            biopsy_keywords = ["biopsy", "malignant", "high risk", "suspicious"]
            if any(keyword in text_lower for keyword in biopsy_keywords):
                findings.append(
                    Finding(
                        claim="Clinical narrative indicates high-risk concern",
                        score=0.86,
                        rationale="Detected biopsy/high-risk language in note.",
                        evidence=[
                            EvidenceItem(type="rule", content="keyword_match=biopsy/high risk", source="clinical_note", score=0.86)
                        ],
                    )
                )

        sorted_findings = sort_findings(findings)
        confidence = sorted_findings[0].score if sorted_findings else 0.25
        return AgentOutput(
            modality="ehr",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={"text_length": len(text), "mock_mode": True},
        )
