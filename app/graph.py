from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from app.nodes.booking import booking_handoff
from app.nodes.export import export_itinerary
from app.nodes.review import interpret_feedback, review, route_after_review
from app.nodes.itinerary import build_itinerary, prepare_research, route_after_validate, validate_budget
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
    return "prepare_research"

# def build_itinerary(state: TripState):
#     """ONLY A STUB CURRENTLY. THE REAL VERSION RANKS OPTIONS AND BUILDS DAY-TO-DAY PLAN."""
#     logger.info("BUILDING INTINERARY STUB")
#     return {"itinerary": {
#         "transport": state.get("transport", [])[:1],
#         "lodging": state.get("lodging", [])[:1],
#         "activities": state.get("activities", []),
#     }}

def build_graph(checkpointer = None, nodes: dict | None = None):
    nodes = nodes or {"transport": transport_node, "lodging": lodging_node, "activities": activities_node}
    g = StateGraph(TripState)
    g.add_node("intake", build_intake_graph())
    g.add_node("prepare_research", prepare_research)
    for name in RESEARCH:
        g.add_node(name, nodes[name])
    g.add_node("build_itinerary", build_itinerary)
    g.add_node("validate_budget", validate_budget)
    g.add_node("review", review)
    g.add_node("interpret_feedback", interpret_feedback)
    g.add_node("export_itinerary", export_itinerary)
    g.add_node("booking_handoff", booking_handoff)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", route_after_intake, ["prepare_research", END])
    for name in RESEARCH:
        g.add_edge("prepare_research", name)            # fan out: all three in parallel
    g.add_edge(RESEARCH, "build_itinerary")             # join: runs once, after all three finish
    g.add_edge("build_itinerary", "validate_budget")
    g.add_conditional_edges("validate_budget", route_after_validate, [*RESEARCH, "review"])
    g.add_edge("review", "interpret_feedback")
    g.add_conditional_edges("interpret_feedback", route_after_review,
                            ["export_itinerary", "build_itinerary", "review", *RESEARCH, END])
    g.add_edge("export_itinerary", "booking_handoff")
    g.add_edge("booking_handoff", END)
    
    return g.compile(checkpointer=checkpointer)

