"""LangGraph StateGraph assembly for the clinical agent."""
from __future__ import annotations

from langchain_core.messages import AIMessage
from langgraph.graph import END, StateGraph

from server.agent.nodes import (
    TOOLS,
    after_verification,
    agent_node,
    compaction_node,
    parallel_tools_node,
    phi_scrubber_node,
    should_continue,
    verification_node,
)
from server.agent.state import AgentState


def _low_confidence_node(state: AgentState) -> dict:
    """Terminal node that replaces the last AI message with a safe refusal."""
    if state.get("ehr_unavailable"):
        refusal = AIMessage(
            content=(
                "EHR system error: The electronic health record system is currently "
                "unavailable. Unable to retrieve or verify patient data at this time. "
                "Please try again later or contact IT support if the issue persists."
            )
        )
    else:
        refusal = AIMessage(
            content=(
                "Insufficient data in the patient record to make this determination. "
                "Please review the chart manually or provide additional context."
            )
        )
    return {"messages": [refusal], "confidence_score": state.get("confidence_score", 0.0)}


def build_graph() -> "CompiledGraph":
    """Assemble and compile the clinical agent StateGraph.

    Topology:
        START → agent
        agent → tools  (if tool_calls present)
        agent → verification  (if no tool_calls)
        tools → agent  (loop for multi-step reasoning)
        verification → low_confidence  (score < 0.6) → END
        verification → compaction  (turn_count >= 3) → phi_scrubber → END
        verification → phi_scrubber  (else) → END
    """
    workflow = StateGraph(AgentState)

    # Register all nodes
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", parallel_tools_node)
    workflow.add_node("verification", verification_node)
    workflow.add_node("compaction", compaction_node)
    workflow.add_node("phi_scrubber", phi_scrubber_node)
    workflow.add_node("low_confidence", _low_confidence_node)

    # Entry point
    workflow.set_entry_point("agent")

    # agent → tools OR verification
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "tools": "tools",
            "verification": "verification",
        },
    )

    # tools → back to agent (enables multi-step tool chaining)
    workflow.add_edge("tools", "agent")

    # verification → low_confidence OR compaction OR phi_scrubber
    workflow.add_conditional_edges(
        "verification",
        after_verification,
        {
            "low_confidence": "low_confidence",
            "compaction": "compaction",
            "phi_scrubber": "phi_scrubber",
        },
    )

    # compaction always leads to phi_scrubber
    workflow.add_edge("compaction", "phi_scrubber")

    # phi_scrubber and low_confidence terminate
    workflow.add_edge("phi_scrubber", END)
    workflow.add_edge("low_confidence", END)

    return workflow.compile()


# Module-level compiled graph singleton
clinical_graph = build_graph()
