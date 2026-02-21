from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Optional

import streamlit as st

# Ensure top-level packages (e.g., orchestrator/) are importable when Streamlit launches from apps/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from orchestrator.graph import run_pipeline
from schemas.inputs import CaseInput


DISCLAIMER = "Research/competition prototype only. NOT for clinical diagnosis, treatment, or medical decisions."


def _save_upload(uploaded_file, suffix: str) -> Optional[str]:
    if uploaded_file is None:
        return None
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name


def _cleanup_temp_file(path: Optional[str]) -> None:
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


def _effective_genomics_path(metadata: dict) -> Optional[str]:
    return metadata.get("genomics_effective_path") or metadata.get("effective_genomics_path")


def _display_source(source: str) -> str:
    if not source:
        return "n/a"
    lower = source.lower()
    if "/var/folders/" in lower:
        if lower.endswith((".jpg", ".jpeg", ".png")):
            return "uploaded_image"
        if lower.endswith(".csv"):
            return "uploaded_genomics.csv"
    return source


def _format_score(claim: str, score: float) -> str:
    if claim.startswith("Literature support:") and score < 0.01:
        return "Low relevance"
    return f"{score:.2f}"


def _render_consensus_findings(consensus: list) -> None:
    st.subheader("Consensus Findings")
    if not consensus:
        st.info("No consensus findings were produced.")
        return

    for idx, finding in enumerate(consensus, start=1):
        claim = finding.get("claim", "Untitled finding")
        score = float(finding.get("score", 0.0))
        rationale = finding.get("rationale", "")
        evidence = finding.get("evidence", [])

        st.markdown(f"#### {idx}. {claim}")
        st.metric("Score", _format_score(claim, score))
        if rationale:
            st.caption(rationale)

        if evidence:
            st.markdown("**Evidence**")
            for item in evidence:
                e_type = item.get("type", "unknown")
                content = item.get("content", "")
                source = _display_source(str(item.get("source", "n/a")))
                st.markdown(f"- `{e_type}`: {content} _(source: {source})_")
        st.divider()


def _render_contradictions(contradictions: list) -> None:
    st.subheader("Contradictions")
    if not contradictions:
        st.success("No contradictions detected.")
        return

    for idx, item in enumerate(contradictions, start=1):
        a = item.get("a", "")
        b = item.get("b", "")
        reason = item.get("reason", "")
        severity = str(item.get("severity", "unknown")).upper()
        st.error(f"{idx}. {a} vs {b} | Severity: {severity}")
        if reason:
            st.caption(reason)
        st.caption("Interpretation: requires additional data review before action.")


def _render_audit_trail(audit_trail: dict) -> None:
    with st.expander("Audit Trail (by modality)", expanded=False):
        tabs = st.tabs(["vision", "ehr", "genomics", "literature"])
        for tab, modality in zip(tabs, ["vision", "ehr", "genomics", "literature"]):
            with tab:
                modal = audit_trail.get(modality, {})
                st.write(f"Confidence: `{modal.get('confidence', 'n/a')}`")
                limits = modal.get("limits", [])
                if limits:
                    st.markdown("**Limits**")
                    for lim in limits:
                        st.markdown(f"- {lim}")

                metadata = modal.get("metadata", {})
                if modality == "genomics" and metadata.get("fallback_used"):
                    st.warning(
                        "Genomics fallback was used in this run. "
                        f"Reason: {metadata.get('fallback_reason')} | "
                        f"Using: {_effective_genomics_path(metadata)}"
                    )
                st.markdown("**Metadata**")
                st.json(metadata)
                st.markdown("**Findings**")
                st.json(modal.get("findings", []))


def main() -> None:
    st.set_page_config(page_title="Multimodal Agentic Biomedical Prototype", layout="wide")
    st.title("Multimodal Agentic AI for Biomedical Insight and Decision Support")
    st.warning(DISCLAIMER)

    question = st.text_area("Clinical / research question", value="What signals suggest elevated malignancy risk?")
    clinical_note = st.text_area(
        "Clinical note",
        value=(
            "58-year-old patient with family history of breast cancer. "
            "Recent biopsy described as suspicious and high risk."
        ),
    )
    image_file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"])
    genomics_file = st.file_uploader("Upload genomics CSV", type=["csv"])

    if st.button("Run Pipeline"):
        image_path = _save_upload(image_file, ".jpg")
        genomics_path = _save_upload(genomics_file, ".csv")
        case_input = CaseInput(
            case_id="streamlit_case",
            question=question,
            image_path=image_path,
            clinical_text=clinical_note,
            genomics_path=genomics_path,
            metadata={"source": "streamlit"},
        )
        try:
            payload = run_pipeline(case_input).model_dump()
        finally:
            _cleanup_temp_file(image_path)
            _cleanup_temp_file(genomics_path)
        genomics_meta = payload.get("audit_trail", {}).get("genomics", {}).get("metadata", {})
        contradictions = payload.get("contradictions", [])
        consensus = payload.get("consensus", [])
        missing_info = payload.get("missing_info", [])
        uncertainty = payload.get("uncertainty_summary", "")
        fallback_used = bool(genomics_meta.get("fallback_used"))

        if genomics_meta.get("fallback_used"):
            effective_path = genomics_meta.get("genomics_effective_path") or genomics_meta.get("effective_genomics_path")
            st.warning(
                "Genomics fallback was used. "
                f"Reason: {genomics_meta.get('fallback_reason')} | "
                f"Using: {effective_path}"
            )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Consensus Findings", str(len(consensus)))
        c2.metric("Contradictions", str(len(contradictions)))
        c3.metric("Missing Info", str(len(missing_info)))
        c4.metric("Fallback Used", "Yes" if fallback_used else "No")

        if contradictions:
            st.warning(uncertainty)
            st.markdown("**Key Message:** High conflict present across modalities; review contradiction section.")
        else:
            st.info(uncertainty)
            st.markdown("**Key Message:** No conflicts detected in the current run.")

        if missing_info:
            st.markdown("**Missing Information Suggestions**")
            for item in missing_info:
                st.markdown(f"- {item}")

        if any("No actionable mutation signal detected" in finding.get("claim", "") for finding in consensus):
            st.info(
                "No actionable mutation found in uploaded genomics file; "
                "this does not rule out risk indicated by other modalities."
            )

        _render_consensus_findings(consensus)
        _render_contradictions(contradictions)
        _render_audit_trail(payload.get("audit_trail", {}))

        with st.expander("Final JSON (Advanced)", expanded=False):
            st.json(payload)

        st.download_button(
            label="Download final JSON",
            data=json.dumps(payload, indent=2),
            file_name="biomedical_decision_support_output.json",
            mime="application/json",
        )


if __name__ == "__main__":
    main()
