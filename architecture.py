"""
AMEIE (Autonomous Multimodal Enterprise Intelligence Engine)
High-Level Workflow Graph Representation / Architecture
"""

from langgraph.graph import StateGraph, END
from state import AgentState
from agent import (
    query_analysis_node, 
    planner_node, 
    retrieval_node,
    execution_node, 
    generation_node, 
    validator_node
)

# Edge Routers
def route_query(state: AgentState):
    """Router returning 'retrieve' (ReAct) or 'plan' (Plan-and-Execute)."""
    if len(state.get("plan", [])) > 0:
        return "planner"
    return "retrieval"

def validation_router(state: AgentState):
    """Router returning 'generation', 'success' (END), or 'retrieval'."""
    if state.get("is_hallucinated"):
        return "generation"
    if not state.get("is_relevant"):
        return "retrieval"
    return "success"

def plan_router(state: AgentState):
    """Route from execution node to check if plan is completed."""
    if len(state.get("plan", [])) > 0:
        return "execution"
    return "generation"

# Build Orchestration Graph
workflow = StateGraph(AgentState)

workflow.add_node("query_analysis", query_analysis_node)
workflow.add_node("planner", planner_node)
workflow.add_node("retrieval", retrieval_node)
workflow.add_node("execution", execution_node)
workflow.add_node("generation", generation_node)
workflow.add_node("validator", validator_node)

# Set up flow patterns
workflow.set_entry_point("query_analysis")
workflow.add_conditional_edges("query_analysis", route_query, {
    "planner": "planner", 
    "retrieval": "retrieval"
})

# Plan-and-Execute Pathway
workflow.add_edge("planner", "execution")
workflow.add_conditional_edges("execution", plan_router, {
    "execution": "execution",
    "generation": "generation"
})

# ReAct Pathway
workflow.add_edge("retrieval", "generation")

# Validator Routing
workflow.add_edge("generation", "validator")
workflow.add_conditional_edges("validator", validation_router, {
    "success": END,
    "hallucination": "generation", 
    "irrelevant_context": "retrieval"
})

ameie_app = workflow.compile()
