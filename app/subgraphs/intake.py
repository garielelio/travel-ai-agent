from typing import Annotated, TypedDict
from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph import StateGraph, add_messages, START, END

from app.nodes.extract import extract
from app.nodes.clarify import compose_question, wait_user_response
from app.state import TripSpec
from helper import log

MAX_CLARIFY_ROUNDS = 3

class IntakeState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    spec: TripSpec | None
    clarify_rounds: int
    missing_spec: list[str]

def give_up(state: IntakeState):
    return {
        "messages": [AIMessage(
            "I couldn't pin down the trip details. Could you restate the whole trip: "
            "where you're leaving from, where you're going, your dates, and your total budget?"
        )],
        "clarify_rounds": 0,
    }

def route_extract(state: IntakeState):
    if not state["missing_spec"]:
        log("Routing to end node...")
        log(f"Current State Spec: {state['spec']}")
        return END
    if state.get("clarify_rounds", 0) >= MAX_CLARIFY_ROUNDS:
        log("Model Gave Up...")
        return "give_up"
    return "compose_question"

def build_intake_graph(checkpointer=None):
    g = StateGraph(IntakeState)
    g.add_node("extract", extract)
    g.add_node("compose_question", compose_question)
    g.add_node("wait_user_response", wait_user_response)
    g.add_node("give_up", give_up)

    g.add_edge(START, "extract")
    g.add_conditional_edges("extract", route_extract, ["compose_question", "give_up", END])
    g.add_edge("compose_question", "wait_user_response")
    g.add_edge("wait_user_response", "extract")
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer)

