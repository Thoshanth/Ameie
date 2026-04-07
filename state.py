from typing import TypedDict, Annotated, Sequence
import operator

class AgentState(TypedDict):
    """
    Core state for the AMEIE workflow reasoning loop.
    """
    query: str
    documents: list
    plan: list
    past_steps: Annotated[Sequence[str], operator.add]
    generation: str
    is_hallucinated: bool
    is_relevant: bool
    is_grounded: bool
