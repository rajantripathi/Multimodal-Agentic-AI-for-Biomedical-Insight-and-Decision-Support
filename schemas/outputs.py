from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class EvidenceItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["model", "feature", "citation", "rule"]
    content: str
    source: Optional[str] = None
    score: Optional[float] = None


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claim: str
    score: float
    rationale: str
    evidence: List[EvidenceItem] = Field(default_factory=list)


class AgentOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    modality: Literal["vision", "ehr", "genomics", "literature"]
    findings: List[Finding] = Field(default_factory=list)
    confidence: float
    limits: List[str] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class Contradiction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    a: str
    b: str
    reason: str
    severity: Literal["low", "medium", "high"]


class VerifierOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    consensus: List[Finding] = Field(default_factory=list)
    contradictions: List[Contradiction] = Field(default_factory=list)
    missing_info: List[str] = Field(default_factory=list)
    uncertainty_summary: str
    final_json: Dict[str, Any] = Field(default_factory=dict)
    audit_trail: Dict[str, Any] = Field(default_factory=dict)
