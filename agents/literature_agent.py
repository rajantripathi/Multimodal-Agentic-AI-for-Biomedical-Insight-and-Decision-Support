from __future__ import annotations

from typing import List

from agents.base import BaseAgent, sort_findings
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, EvidenceItem, Finding
from vectorstore.retrieve import retrieve_top_k


class LiteratureAgent(BaseAgent):
    modality = "literature"

    def run(self, case_input: CaseInput) -> AgentOutput:
        query = case_input.question.strip() if case_input.question else "biomedical risk factors"
        docs = retrieve_top_k(query=query, k=3, backend="tfidf")

        findings: List[Finding] = []
        limits: List[str] = [
            "Retrieval grounded in local corpus only. No external citation generation.",
            "Default backend is offline TF-IDF; optional embedding stores are not required.",
        ]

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
        return AgentOutput(
            modality="literature",
            findings=sorted_findings,
            confidence=confidence,
            limits=limits,
            metadata={
                "retrieval_backend": "tfidf",
                "corpus_path": "sample_cases/literature_corpus/papers.jsonl",
                "mock_mode": True,
            },
        )
