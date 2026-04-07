"""
Phase 5: Entrypoint & Integration Layer
REST API entrypoint integrating the LangGraph architecture and Monitoring layer.
"""

from fastapi import FastAPI
import uvicorn
from pydantic import BaseModel
from architecture import ameie_app
from monitoring import AMEIEMonitor
import pandas as pd

app = FastAPI(title="AMEIE Engine API", description="Autonomous Multimodal Enterprise Intelligence Engine API")
monitor = AMEIEMonitor()

# Initial Mock Load for Reference Data telemetry
dummy_ref = pd.DataFrame([{
    "query": "What is AMEIE?", "context": "AMEIE is a multimodal engine.", "answer": "It is an engine.", "is_hallucinated": False
}])
monitor.load_reference_data(dummy_ref)

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    query: str
    answer: str
    steps_taken: list

@app.post("/ask", response_model=QueryResponse)
async def ask_question(request: QueryRequest):
    """
    Executes the Master Architect LangGraph Workflow containing ReAct and Plan-and-Execute.
    """
    initial_state = {
        "query": request.query,
        "documents": [],
        "plan": [],
        "past_steps": [],
        "generation": "",
        "is_hallucinated": False,
        "is_relevant": True,
        "is_grounded": True
    }
    
    # Run Orchestration
    result = ameie_app.invoke(initial_state)
    
    # Log the resulting pipeline to Evidently AI tracker
    monitor.log_prediction(
        query=request.query,
        context=str(result.get("documents", [])),
        answer=result.get("generation", ""),
        is_hallucinated=result.get("is_hallucinated", False)
    )
    
    return QueryResponse(
        query=request.query,
        answer=result.get("generation", ""),
        steps_taken=result.get("past_steps", [])
    )

@app.get("/monitoring/report")
async def get_drift_report():
    """
    Endpoint generating the HTML drift report from production query samples.
    """
    report_path = monitor.generate_data_drift_report()
    return {"status": "success", "report": report_path}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
