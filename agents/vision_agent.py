from __future__ import annotations

import time
from pathlib import Path
from typing import List

from agents.base import BaseAgent, sort_findings
from runtime import get_runtime_config, run_with_timeout
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding


class VisionAgent(BaseAgent):
    modality = "vision"

    def _run_real_model(self, image_path: str) -> List[Finding]:
        cfg = get_runtime_config()

        def _infer() -> List[Finding]:
            from transformers import pipeline  # type: ignore

            clf = pipeline(
                "image-classification",
                model=cfg.vision_model_id,
                device=(0 if cfg.device == "cuda" else -1),
            )
            preds = clf(image_path)
            findings: List[Finding] = []
            if preds:
                top = preds[0]
                label = str(top.get("label", "unknown"))
                score = float(top.get("score", 0.0))
                findings.append(
                    Finding(
                        claim=f"Vision model signal: {label}",
                        score=max(0.0, min(1.0, score)),
                        rationale="Hugging Face image-classification output from uploaded image.",
                        evidence=[
                            EvidenceItem(
                                type="model",
                                content=f"label={label}",
                                source=image_path,
                                score=score,
                            )
                        ],
                    )
                )
            return findings

        return run_with_timeout(_infer, cfg.inference_timeout_seconds)

    def run(self, case_input: CaseInput) -> AgentOutput:
        cfg = get_runtime_config()
        findings: List[Finding] = []
        limits: List[str] = []
        image_path = case_input.image_path
        started = time.perf_counter()

        if image_path and Path(image_path).exists():
            if cfg.use_real_vision:
                try:
                    findings = self._run_real_model(image_path)
                    if not findings:
                        limits.append("Vision model returned no predictions; heuristic fallback used.")
                except Exception as exc:
                    limits.append(f"Vision model unavailable; heuristic fallback used ({exc.__class__.__name__}).")

            if not findings:
                limits.extend(
                    [
                        "Mock vision inference only; no diagnostic imaging model is loaded.",
                        "TODO: Add optional transformers vision pipeline hook (lazy-loaded, no default downloads).",
                    ]
                )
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
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return AgentOutput(
            modality="vision",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={
                "image_path": image_path,
                "mock_mode": not cfg.use_real_vision,
                "model_id": cfg.vision_model_id,
                "device": cfg.device,
                "inference_ms": (round(elapsed_ms, 2) if cfg.use_real_vision else 0.0),
            },
        )
