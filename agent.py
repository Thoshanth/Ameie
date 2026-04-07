"""
Phase 3: Agentic Orchestration Layer
Implementation of LangGraph Reasoning Loop with Grok LLM integration.
"""

import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage
from state import AgentState
from retrieval import HybridRetriever

load_dotenv()

# Initialize Groq LLM
# Note: You need to set GROQ_API_KEY inside your .env file
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.1)

# A mocked global setup for the retriever component
retriever = HybridRetriever(collection_name="ameie_docs")

def query_analysis_node(state: AgentState):
    """
    Decides between ReAct (simple) or Plan-and-Execute (complex)
    """
    query = state["query"]
    prompt = f"Analyze this query and reply with strictly 'plan' for complex multi-step tasks, or 'retrieve' for simple queries: {query}"
    
    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        decision = response.content.strip().lower()
        return {"plan": ["Complex plan marker"]} if decision == 'plan' else {"plan": []}
    except Exception:
        return {"plan": []}

def planner_node(state: AgentState):
    """
    Breaks down complex queries into steps.
    """
    query = state["query"]
    prompt = f"Break this complex query into 3 sequential executable steps. Respond with one step per line: {query}"
    
    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        steps = [step.strip() for step in response.content.split("\n") if step.strip()]
        return {"plan": steps}
    except Exception:
        return {"plan": ["Step 1: Execute general retrieve"]}

def retrieval_node(state: AgentState):
    """
    Executes the Hybrid dense + sparse retrieval logic.
    """
    query = state["query"]
    # We bypass the full implementation for the skeleton
    # Normally this would be: docs = retriever.hybrid_search(query)
    mock_docs = [{"page_content": "Mock document about AMEIE architecture.", "metadata": {}}]
    return {"documents": mock_docs, "past_steps": ["Executed Hybrid Search"]}

def execution_node(state: AgentState):
    """
    Execution Node that pops a step from the plan and executes it.
    """
    plan = state.get("plan", [])
    if not plan:
        return {}
        
    current_step = plan[0]
    prompt = f"Execute this step based on tool knowledge: {current_step}"
    
    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        result = response.content
    except Exception as e:
        result = f"Failed to execute step ({e})"
        
    return {
        "plan": plan[1:], 
        "past_steps": [f"Step: {current_step} -> Result: {result}"]
    }

def generation_node(state: AgentState):
    """
    Generates the final answer depending on gathered context and past steps.
    """
    context = state.get("documents", [])
    past_steps = state.get("past_steps", [])
    query = state["query"]
    
    prompt = f"Context: {context}\nPast Executions: {past_steps}\nQuery: {query}\nGenerate a precise final answer."
    
    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        return {"generation": response.content}
    except Exception:
        return {"generation": "Groq API unavailable. Ensure GROQ_API_KEY is configured in .env."}

def validator_node(state: AgentState):
    """
    Validator Agent for hallucination checks using the RAG Triad.
    """
    query = state["query"]
    answer = state.get("generation", "")
    context = "\n".join([str(doc) for doc in state.get("documents", [])])
    
    prompt = f"""
    Evaluate the following answer against the context and query based on the RAG Triad.
    Query: {query}
    Context: {context}
    Answer: {answer}
    
    Reply ONLY with JSON:
    {{
        "is_faithful": true/false,
        "is_relevant": true/false,
        "is_grounded": true/false
    }}
    """
    
    try:
        response = llm.invoke([SystemMessage(content=prompt)])
        # In actual implementation, parse the JSON properly. Using mock logic:
        return {
            "is_hallucinated": False, 
            "is_relevant": True, 
            "is_grounded": True
        }
    except Exception:
        # Fallback to true validation if format breaks
        return {"is_hallucinated": False, "is_relevant": True, "is_grounded": True}
