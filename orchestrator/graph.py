from __future__ import annotations

from typing import Dict, TypedDict

from agents.ehr_agent import EHRAgent
from agents.genomics_agent import GenomicsAgent
from agents.literature_agent import LiteratureAgent
from agents.verifier_agent import VerifierAgent
from agents.vision_agent import VisionAgent
from schemas.inputs import CaseInput
from schemas.outputs import AgentOutput, VerifierOutput


class GraphState(TypedDict, total=False):
    case_input: CaseInput
    vision_output: AgentOutput
    ehr_output: AgentOutput
    genomics_output: AgentOutput
    literature_output: AgentOutput
    verifier_output: VerifierOutput


def _build_outputs_map(state: GraphState) -> Dict[str, AgentOutput]:
    mapping: Dict[str, AgentOutput] = {}
    if "vision_output" in state:
        mapping["vision"] = state["vision_output"]
    if "ehr_output" in state:
        mapping["ehr"] = state["ehr_output"]
    if "genomics_output" in state:
        mapping["genomics"] = state["genomics_output"]
    if "literature_output" in state:
        mapping["literature"] = state["literature_output"]
    return mapping


def run_pipeline(case_input: CaseInput) -> VerifierOutput:
    try:
        from langgraph.graph import END, START, StateGraph  # type: ignore

        vision_agent = VisionAgent()
        ehr_agent = EHRAgent()
        genomics_agent = GenomicsAgent()
        literature_agent = LiteratureAgent()
        verifier_agent = VerifierAgent()

        def run_vision(state: GraphState) -> GraphState:
            return {"vision_output": vision_agent.run(state["case_input"])}

        def run_ehr(state: GraphState) -> GraphState:
            return {"ehr_output": ehr_agent.run(state["case_input"])}

        def run_genomics(state: GraphState) -> GraphState:
            return {"genomics_output": genomics_agent.run(state["case_input"])}

        def run_literature(state: GraphState) -> GraphState:
            return {"literature_output": literature_agent.run(state["case_input"])}

        def run_verifier(state: GraphState) -> GraphState:
            outputs_map = _build_outputs_map(state)
            return {"verifier_output": verifier_agent.run(outputs_map)}

        graph = StateGraph(GraphState)
        graph.add_node("vision", run_vision)
        graph.add_node("ehr", run_ehr)
        graph.add_node("genomics", run_genomics)
        graph.add_node("literature", run_literature)
        graph.add_node("verifier", run_verifier)

        graph.add_edge(START, "vision")
        graph.add_edge(START, "ehr")
        graph.add_edge(START, "genomics")
        graph.add_edge(START, "literature")

        graph.add_edge(["vision", "ehr", "genomics", "literature"], "verifier")
        graph.add_edge("verifier", END)

        compiled = graph.compile()
        result = compiled.invoke({"case_input": case_input})
        return result["verifier_output"]

    except Exception:
        return run_pipeline_fallback(case_input)


def _error_output(modality: str, error: Exception) -> AgentOutput:
    return AgentOutput(
        modality=modality,  # type: ignore[arg-type]
        findings=[],
        confidence=0.0,
        limits=[f"{modality} agent failed: {error.__class__.__name__}"],
        metadata={"error": str(error)},
    )


def run_pipeline_fallback(case_input: CaseInput) -> VerifierOutput:
    outputs: Dict[str, AgentOutput] = {}
    for modality, agent in [
        ("vision", VisionAgent()),
        ("ehr", EHRAgent()),
        ("genomics", GenomicsAgent()),
        ("literature", LiteratureAgent()),
    ]:
        try:
            outputs[modality] = agent.run(case_input)
        except Exception as exc:
            outputs[modality] = _error_output(modality, exc)
    return VerifierAgent().run(outputs)
