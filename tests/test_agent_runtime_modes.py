from __future__ import annotations

from agents.ehr_agent import EHRAgent
from agents.literature_agent import LiteratureAgent
from agents.vision_agent import VisionAgent
from runtime.config import get_runtime_config
from schemas.inputs import CaseInput


def test_literature_defaults_to_tfidf_and_grounded_citations(monkeypatch) -> None:
    monkeypatch.setenv("USE_REAL_LITERATURE", "false")
    get_runtime_config.cache_clear()

    case = CaseInput(case_id="c1", question="risk", metadata={})
    out = LiteratureAgent().run(case)

    assert out.metadata["retrieval_backend"] == "tfidf"
    assert all(e.source and str(e.source).startswith("papers.jsonl:") for f in out.findings for e in f.evidence)
    get_runtime_config.cache_clear()


def test_vision_default_mode_is_mock() -> None:
    get_runtime_config.cache_clear()
    case = CaseInput(case_id="c1", question="q", image_path="missing.jpg", metadata={})
    out = VisionAgent().run(case)
    assert out.metadata["mock_mode"] is True


def test_ehr_default_mode_is_rules() -> None:
    get_runtime_config.cache_clear()
    case = CaseInput(case_id="c1", question="q", clinical_text="Age: 55", metadata={})
    out = EHRAgent().run(case)
    assert out.metadata["mock_mode"] is True
