from __future__ import annotations

from typing import Dict, List

from agents.base import sort_findings
from eval.contradiction_rules import detect_contradictions
from schemas.outputs import AgentOutput, Finding, VerifierOutput


class VerifierAgent:
    modalities = ["vision", "ehr", "genomics", "literature"]

    def run(self, agent_outputs: Dict[str, AgentOutput]) -> VerifierOutput:
        combined_findings: List[Finding] = []
        for modality in self.modalities:
            output = agent_outputs.get(modality)
            if output:
                combined_findings.extend(output.findings)

        consensus = sort_findings(combined_findings)
        contradictions = detect_contradictions(agent_outputs)

        missing_info: List[str] = []
        for modality in self.modalities:
            output = agent_outputs.get(modality)
            if not output or not output.findings:
                missing_info.append(f"Additional {modality} evidence is needed.")

        uncertainty_summary = (
            "Moderate uncertainty due to mock inference and heuristic-only reasoning; "
            f"{len(contradictions)} contradiction(s) detected."
        )

        audit_trail = {}
        for modality in self.modalities:
            output = agent_outputs.get(modality)
            if output is None:
                output = AgentOutput(modality=modality, findings=[], confidence=0.0, limits=["No output provided."], metadata={})
            audit_trail[modality] = output.model_dump()

        final_json = {
            "consensus": [item.model_dump() for item in consensus],
            "contradictions": [item.model_dump() for item in contradictions],
            "missing_info": missing_info,
            "report": (
                f"Consensus findings: {len(consensus)} | Contradictions: {len(contradictions)} | "
                f"Missing info prompts: {len(missing_info)}"
            ),
        }

        return VerifierOutput(
            consensus=consensus,
            contradictions=contradictions,
            missing_info=missing_info,
            uncertainty_summary=uncertainty_summary,
            final_json=final_json,
            audit_trail=audit_trail,
        )
