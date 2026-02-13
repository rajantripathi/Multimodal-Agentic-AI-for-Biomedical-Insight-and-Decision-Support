from __future__ import annotations

from typing import Any, Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class CaseInput(BaseModel):
    """Normalized case payload consumed by all modality agents."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    question: str
    image_path: Optional[str] = None
    clinical_text: Optional[str] = None
    genomics_path: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)
