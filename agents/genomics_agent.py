from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from agents.base import BaseAgent, sort_findings
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding


class GenomicsAgent(BaseAgent):
    modality = "genomics"
    fallback_path = "sample_cases/case_01/genomics.csv"
    fallback_display_path = "genomics.csv"
    fallback_claim_prefix = "Demo fallback genomics signal (not from uploaded file): "

    @staticmethod
    def _read_genomics_csv(path: str) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
        # Try robust parsing paths in order: strict CSV, delimiter sniffing, and common delimiters.
        attempts = [
            {"kwargs": {"encoding": "utf-8"}},
            {"kwargs": {"sep": None, "engine": "python", "encoding": "utf-8"}},
            {"kwargs": {"sep": ";", "engine": "python", "encoding": "utf-8"}},
            {"kwargs": {"sep": "\t", "engine": "python", "encoding": "utf-8"}},
            {"kwargs": {"sep": "|", "engine": "python", "encoding": "utf-8"}},
            {"kwargs": {"sep": None, "engine": "python", "encoding": "latin-1"}},
        ]

        last_error: Optional[str] = None
        for attempt in attempts:
            try:
                df = pd.read_csv(path, on_bad_lines="skip", **attempt["kwargs"])
                # Normalize column names to avoid hidden whitespace/bom issues.
                df.columns = [str(col).strip().replace("\ufeff", "") for col in df.columns]
                # If we got a single unsplit header containing common delimiters, keep trying.
                if len(df.columns) == 1 and any(sep in df.columns[0] for sep in (";", "\t", "|")):
                    continue
                return df, None
            except (EmptyDataError, ParserError, UnicodeDecodeError, ValueError, csv.Error) as exc:
                last_error = str(exc)
                continue
        return None, last_error

    def run(self, case_input: CaseInput) -> AgentOutput:
        findings: List[Finding] = []
        limits: List[str] = [
            "Heuristic CSV analysis only; no predictive genomics model is used.",
            "TODO: Add optional ML/genomics model hooks with lazy loading.",
        ]

        original_path = case_input.genomics_path
        effective_path: Optional[str] = None
        df: Optional[pd.DataFrame] = None
        fallback_used = False
        fallback_reason: Optional[str] = None
        parse_error: Optional[str] = None

        if not original_path:
            fallback_reason = "No genomics CSV provided."
        else:
            uploaded_path = Path(original_path)
            if not uploaded_path.exists():
                fallback_reason = "Uploaded genomics CSV path does not exist."
            elif uploaded_path.stat().st_size == 0:
                fallback_reason = "Uploaded genomics CSV is empty."
            else:
                uploaded_df, uploaded_error = self._read_genomics_csv(original_path)
                if uploaded_df is None:
                    parse_error = uploaded_error
                    fallback_reason = "Uploaded genomics CSV could not be parsed."
                elif uploaded_df.empty:
                    fallback_reason = "Uploaded genomics CSV has headers but no data rows."
                else:
                    df = uploaded_df
                    effective_path = original_path

        if df is None:
            fallback_df = None
            fallback_file = Path(self.fallback_path)
            if fallback_file.exists() and fallback_file.stat().st_size > 0:
                fallback_df, parse_error = self._read_genomics_csv(str(fallback_file))
                if fallback_df is not None and not fallback_df.empty:
                    df = fallback_df
                    effective_path = self.fallback_display_path
                    fallback_used = True
                    limits.append("Uploaded genomics input invalid; demo fallback data was used.")
            if df is None:
                limits.append(
                    "Genomics CSV could not be parsed; provide a valid CSV with headers and at least one data row."
                )
                return AgentOutput(
                    modality="genomics",
                    findings=[],
                    confidence=0.2,
                    limits=limits,
                    metadata={
                        "genomics_source": "unavailable",
                        "fallback_used": False,
                        "fallback_reason": fallback_reason,
                        "original_genomics_path": original_path,
                        "effective_genomics_path": None,
                        "genomics_effective_path": None,
                        "mock_mode": True,
                        "parse_error": parse_error,
                    },
                )

        lower_cols = {col.lower(): col for col in df.columns}
        claim_prefix = self.fallback_claim_prefix if fallback_used else ""

        gene_col = None
        expr_col = None
        for candidate in ("gene", "gene_symbol", "symbol"):
            if candidate in lower_cols:
                gene_col = lower_cols[candidate]
                break
        for candidate in ("expression", "expr", "value", "tpm"):
            if candidate in lower_cols:
                expr_col = lower_cols[candidate]
                break

        if expr_col and gene_col:
            numeric_expr = pd.to_numeric(df[expr_col], errors="coerce")
            ranked_df = df.assign(_expr_numeric=numeric_expr).dropna(subset=["_expr_numeric"])
            if not ranked_df.empty:
                top_row = ranked_df.sort_values(by="_expr_numeric", ascending=False).iloc[0]
                top_gene = str(top_row[gene_col])
                top_value = float(top_row["_expr_numeric"])
                findings.append(
                    Finding(
                        claim=f"{claim_prefix}Top expressed gene signal: {top_gene}",
                        score=0.74,
                        rationale="Highest numeric expression row identified in provided genomics CSV.",
                        evidence=[
                            EvidenceItem(
                                type="feature",
                                content=f"top_expression={top_gene}:{top_value}",
                                source=effective_path,
                                score=0.74,
                            )
                        ],
                    )
                )
            else:
                limits.append("Expression column present but contains no numeric values.")
        else:
            limits.append("Could not find both gene/expression columns (accepted: gene|gene_symbol|symbol and expression|expr|value|tpm).")

        mutation_cols = [col for col in df.columns if "mutation" in col.lower()]
        mutation_present = False
        mutation_summary = ""
        if mutation_cols:
            mcol = mutation_cols[0]
            non_empty = df[mcol].fillna("").astype(str)
            hits = [val for val in non_empty.tolist() if val.strip() and val.strip().lower() not in {"none", "na", "nan", "wt"}]
            if hits:
                mutation_present = True
                mutation_summary = hits[0]

        findings.append(
            Finding(
                claim=(
                    f"{claim_prefix}Mutation signal detected"
                    if mutation_present
                    else f"{claim_prefix}No actionable mutation signal detected"
                ),
                score=(0.8 if mutation_present else 0.45),
                rationale="Mutation column inspection over non-empty values.",
                evidence=[
                    EvidenceItem(
                        type="feature",
                        content=(f"mutation={mutation_summary}" if mutation_present else "mutation=none_detected"),
                        source=effective_path,
                        score=(0.8 if mutation_present else 0.45),
                    )
                ],
            )
        )

        sorted_findings = sort_findings(findings)
        confidence = sorted_findings[0].score if sorted_findings else 0.25
        return AgentOutput(
            modality="genomics",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={
                "rows": int(df.shape[0]),
                "columns": list(df.columns),
                "genomics_source": ("fallback_demo" if fallback_used else "uploaded"),
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
                "original_genomics_path": original_path,
                "effective_genomics_path": effective_path,
                "genomics_effective_path": effective_path,
                "mock_mode": True,
            },
        )
