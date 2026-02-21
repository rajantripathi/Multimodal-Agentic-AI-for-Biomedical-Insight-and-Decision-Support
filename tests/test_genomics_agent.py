from __future__ import annotations

from agents.genomics_agent import GenomicsAgent
from schemas.inputs import CaseInput


def _case(path: str) -> CaseInput:
    return CaseInput(case_id="c1", question="q", genomics_path=path, metadata={})


def test_empty_uploaded_csv_uses_fallback_demo(tmp_path) -> None:
    csv_path = tmp_path / "empty.csv"
    csv_path.write_text("", encoding="utf-8")
    output = GenomicsAgent().run(_case(str(csv_path)))

    assert output.metadata["fallback_used"] is True
    assert output.metadata["genomics_source"] == "fallback_demo"
    assert output.metadata["original_genomics_path"] == str(csv_path)
    assert output.metadata["genomics_effective_path"] == "genomics.csv"
    assert output.metadata["effective_genomics_path"] == "genomics.csv"
    assert output.findings
    assert all(
        finding.claim.startswith("Demo fallback genomics signal (not from uploaded file): ")
        for finding in output.findings
    )


def test_unparseable_uploaded_csv_uses_fallback_demo(tmp_path) -> None:
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text("\x00\x00\x00,###\n", encoding="latin-1")
    output = GenomicsAgent().run(_case(str(csv_path)))

    assert output.metadata["fallback_used"] is True
    assert output.metadata["genomics_source"] == "fallback_demo"
    assert output.metadata["original_genomics_path"] == str(csv_path)
    assert output.metadata["genomics_effective_path"] == "genomics.csv"
    assert output.metadata["effective_genomics_path"] == "genomics.csv"
    assert output.findings


def test_valid_uploaded_csv_does_not_use_fallback(tmp_path) -> None:
    csv_path = tmp_path / "genomics.csv"
    csv_path.write_text(
        "gene,expression,mutation\nMYC,10.1,\nTP53,9.8,R175H\n",
        encoding="utf-8",
    )
    output = GenomicsAgent().run(_case(str(csv_path)))

    claims = [f.claim for f in output.findings]
    assert output.metadata["fallback_used"] is False
    assert output.metadata["genomics_source"] == "uploaded"
    assert output.metadata["original_genomics_path"] == str(csv_path)
    assert output.metadata["genomics_effective_path"] == str(csv_path)
    assert output.metadata["effective_genomics_path"] == str(csv_path)
    assert any(claim == "Top expressed gene signal: MYC" for claim in claims)
    assert all(
        not claim.startswith("Demo fallback genomics signal (not from uploaded file): ")
        for claim in claims
    )


def test_non_numeric_expression_does_not_crash(tmp_path) -> None:
    csv_path = tmp_path / "genomics_non_numeric.csv"
    csv_path.write_text(
        "gene,expression,mutation\nMYC,not_a_number,\nTP53,also_bad,R175H\n",
        encoding="utf-8",
    )
    output = GenomicsAgent().run(_case(str(csv_path)))

    claims = [f.claim for f in output.findings]
    assert output.metadata["fallback_used"] is False
    assert "Mutation signal detected" in claims
    assert any("contains no numeric values" in lim for lim in output.limits)
    assert not any(claim.startswith("Top expressed gene signal:") for claim in claims)
