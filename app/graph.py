from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from app.nodes.transport import transport_node
from app.nodes.lodging import lodging_node
from app.nodes.activities import activities_node
from app.state import TripState
from app.subgraphs.intake import build_intake_graph
from helper import logger

RESEARCH = ["transport", "lodging", "activities"]

def route_after_intake(state: TripState):
    if state.get("spec") is None:
        return END
    return RESEARCH

def build_itinerary(state: TripState):
    """ONLY A STUB CURRENTLY. THE REAL VERSION RANKS OPTIONS AND BUILDS DAY-TO-DAY PLAN."""
    logger("BUILDING INTINERARY STUB")
    return {"itinerary": {
        "transport": state.get("transport", [])[:1],
        "lodging": state.get("lodging", [])[:1],
        "activities": state.get("activities", []),
    }}

def build_graph(checkpointer = None, nodes: dict | None = None):
    nodes = nodes or {"transport": transport_node, "lodging": lodging_node, "activities": activities_node}
    g = StateGraph(TripState)
    g.add_node("intake", build_intake_graph())
    for name in RESEARCH:
        g.add_node(name, nodes[name])
    g.add_node("build_itinerary", build_itinerary)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, [*RESEARCH, END])
    g.add_edge(RESEARCH, "build_itinerary")     # join: runs once, after all three finish
    g.add_edge("build_itinerary", END)
    return g.compile(checkpointer=checkpointer)

