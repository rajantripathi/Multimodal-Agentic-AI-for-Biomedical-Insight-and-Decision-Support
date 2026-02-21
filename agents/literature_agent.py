from __future__ import annotations

import time
from typing import List

from agents.base import BaseAgent, sort_findings
from runtime import get_runtime_config, run_with_timeout
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding
from vectorstore.retrieve import retrieve_top_k


class LiteratureAgent(BaseAgent):
    modality = "literature"

    def run(self, case_input: CaseInput) -> AgentOutput:
        cfg = get_runtime_config()
        query = case_input.question.strip() if case_input.question else "biomedical risk factors"
        backend = cfg.literature_backend
        started = time.perf_counter()

        try:
            docs = run_with_timeout(
                lambda: retrieve_top_k(
                    query=query,
                    k=3,
                    backend=backend,
                    corpus_path=cfg.literature_corpus_path,
                    model_id=cfg.lit_embed_model_id,
                    embeddings_cache_path=cfg.embeddings_cache_path,
                ),
                cfg.inference_timeout_seconds,
            )
        except Exception as exc:
            docs = retrieve_top_k(
                query=query,
                k=3,
                backend="tfidf",
                corpus_path=cfg.literature_corpus_path,
                model_id=cfg.lit_embed_model_id,
                embeddings_cache_path=cfg.embeddings_cache_path,
            )
            backend = "tfidf"
            limits_timeout = f"Embedding retrieval unavailable; TF-IDF fallback used ({exc.__class__.__name__})."
        else:
            limits_timeout = ""

        findings: List[Finding] = []
        limits: List[str] = [
            "Retrieval grounded in local corpus only. No external citation generation.",
        ]
        if limits_timeout:
            limits.append(limits_timeout)
        if backend == "tfidf":
            limits.append("Default backend is offline TF-IDF; optional embedding stores are not required.")

        for doc in docs:
            corpus_id = str(doc.get("corpus_id", "unknown"))
            title = str(doc.get("title", "Untitled"))
            year = str(doc.get("year", "n/a"))
            abstract = str(doc.get("abstract", ""))
            score = float(doc.get("score", 0.0))
            snippet = abstract[:140].strip()
            findings.append(
                Finding(
                    claim=f"Literature support: {title} ({year})",
                    score=score,
                    rationale=f"Retrieved from local corpus for query relevance. Snippet: {snippet}",
                    evidence=[
                        EvidenceItem(
                            type="citation",
                            content=f"{title} ({year})",
                            source=f"papers.jsonl:{corpus_id}",
                            score=score,
                        )
                    ],
                )
            )

        sorted_findings = sort_findings(findings)
        confidence = sorted_findings[0].score if sorted_findings else 0.2
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return AgentOutput(
            modality="literature",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={
                "retrieval_backend": backend,
                "corpus_path": cfg.literature_corpus_path,
                "mock_mode": backend == "tfidf",
                "model_id": (cfg.lit_embed_model_id if backend == "embedding" else None),
                "device": cfg.device,
                "inference_ms": (round(elapsed_ms, 2) if backend == "embedding" else 0.0),
            },
        )
