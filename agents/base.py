from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, Finding


class BaseAgent(ABC):
    modality: str

    @abstractmethod
    def run(self, case_input: CaseInput) -> AgentOutput:
        raise NotImplementedError



def sort_findings(findings: List[Finding]) -> List[Finding]:
    return sorted(findings, key=lambda item: (-item.score, item.claim))
