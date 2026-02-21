from __future__ import annotations

import re
import time
from typing import List

from agents.base import BaseAgent, sort_findings
from runtime import get_runtime_config, run_with_timeout
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding


class EHRAgent(BaseAgent):
    modality = "ehr"

    def _run_real_model(self, text: str) -> List[Finding]:
        cfg = get_runtime_config()

        def _infer() -> List[Finding]:
            from transformers import pipeline  # type: ignore

            classifier = pipeline(
                "zero-shot-classification",
                model=cfg.ehr_model_id,
                device=(0 if cfg.device == "cuda" else -1),
            )
            labels = ["high risk concern", "low risk benign concern"]
            result = classifier(text, labels, multi_label=False)
            out_labels = result.get("labels", [])
            out_scores = result.get("scores", [])
            if not out_labels or not out_scores:
                return []

            top_label = str(out_labels[0])
            top_score = float(out_scores[0])
            claim = (
                "Clinical narrative indicates high-risk concern"
                if "high risk" in top_label
                else "Clinical narrative indicates lower-risk context"
            )
            return [
                Finding(
                    claim=claim,
                    score=max(0.0, min(1.0, top_score)),
                    rationale="Zero-shot text classification over clinical note.",
                    evidence=[
                        EvidenceItem(
                            type="model",
                            content=f"label={top_label}",
                            source="clinical_note",
                            score=top_score,
                        )
                    ],
                )
            ]

        return run_with_timeout(_infer, cfg.inference_timeout_seconds)

    def run(self, case_input: CaseInput) -> AgentOutput:
        cfg = get_runtime_config()
        text = (case_input.clinical_text or "").strip()
        text_lower = text.lower()

        findings: List[Finding] = []
        limits: List[str] = []
        started = time.perf_counter()

        if not text:
            limits.append("No clinical text provided.")
        else:
            if cfg.use_real_ehr:
                try:
                    findings.extend(self._run_real_model(text))
                except Exception as exc:
                    limits.append(f"EHR model unavailable; rule fallback used ({exc.__class__.__name__}).")

            age_match = re.search(r"\bage\s*:?\s*(\d{1,3})\b", text_lower)
            if not age_match:
                age_match = re.search(r"\b(\d{1,3})\s*(?:-year-old|year old|yo)\b", text_lower)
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

            if not cfg.use_real_ehr:
                limits.append("Rule-based extraction only; no clinical NLP model is used.")

        sorted_findings = sort_findings(findings)
        confidence = sorted_findings[0].score if sorted_findings else 0.25
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return AgentOutput(
            modality="ehr",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={
                "text_length": len(text),
                "mock_mode": not cfg.use_real_ehr,
                "model_id": cfg.ehr_model_id,
                "device": cfg.device,
                "inference_ms": (round(elapsed_ms, 2) if cfg.use_real_ehr else 0.0),
            },
        )
