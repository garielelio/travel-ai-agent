from datetime import date
from functools import lru_cache
from typing import Literal
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END
from pydantic import BaseModel, Field, ValidationError
from app.nodes.itinerary import RESEARCH
from app.state import TripSpec, TripState
from app.tools.itinerary.plan import build_prompt
from app.tools.present import plan_details, plan_summary
from langgraph.types import interrupt
from helper import logger

from constants import HAIKU

# Node to show the plan and ask approval or changes to user
def review(state: TripState):
    spec: TripSpec = state["spec"]
    it = state["itinerary"]
    problem = (state.get("approval") or {}).get("message")      # e.g. a change that couldn't be applied
    text = (f"{problem + chr(10) * 2 if problem else ''}"
            f"{plan_summary(spec, it, state.get('budget_ok', False))}\n\n{plan_details(it)}\n\n"
            "Reply 'approve' to save it and open the bookings, 'cancel' to stop, "
            "or tell me what you'd like to change.")
    answer = interrupt({"type": "approval", "question": text})
    return {"approval": {"answer": str(answer).strip()}}



APPROVE_WORDS = {"approve", "approved", "yes", "y", "ok", "okay", "looks good", "book it", "go ahead"}
CANCEL_WORDS = {"cancel", "stop", "quit", "no thanks"}

# Changing any of these makes the old search results useless, so everything is searched again.
FRESH_RESEARCH_FIELDS = {"origin", "destination", "start_date", "end_date", "travelers", "currency"}

class TripChanges(BaseModel):
    origin: str | None = None
    destination: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    travelers: int | None = None
    budget: float | None = Field(None, description="New TOTAL budget")
    currency: str | None = None
    add_note: str | None = Field(None, description="A new lasting preference, e.g. 'prefers quiet areas'")

class ResearchRequest(BaseModel):
    domain: Literal["transport", "lodging", "activities"]
    what_to_find: str = Field(description="What the new search should look for, e.g. 'hotels with a pool'")

class FeedbackDecision(BaseModel):
    intent: Literal["approve", "cancel", "change"]
    trip_changes: TripChanges | None = Field(None, description="Only if the trip itself changes: "
                                             "dates, places, group size, budget, or a lasting preference")
    research: list[ResearchRequest] = Field(default_factory=list, description=(
        "Only for requests that NONE of the researched options can satisfy. Empty if the "
        "change can be made with the options already found"))
    request: str = Field("", description="The requested change, restated clearly for the planner")

INTERPRET_PROMPT = """You read a traveler's reply to a draft trip plan and decide what to do.
- intent "approve": they accept the plan as it is. "cancel": they want to stop. Anything else is "change".
- trip_changes: only for changes to the trip itself (dates, places, group size, budget, currency,
  or a lasting preference). Leave it empty otherwise.
- research: only when the request needs options that are NOT among the researched options listed
  below (e.g. they want a hotel with a pool and no listed hotel has one, or they want to take the
  train and no train option was found). Prefer an empty list: if any listed option could satisfy
  the request, the planner can just use it.
- request: restate the change clearly so the planner can apply it."""

@lru_cache(maxsize=1)
def _interpreter():
    return ChatAnthropic(model=HAIKU, temperature=0).with_structured_output(FeedbackDecision)

def _ask_llm(spec: TripSpec, state: TripState, answer: str) -> FeedbackDecision | None:
    options = {k: state.get(k) or [] for k in RESEARCH}
    
    try:
        return _interpreter().invoke([
            SystemMessage(INTERPRET_PROMPT),
            HumanMessage(f"{build_prompt(spec, options)}\n\nCURRENT PLAN:\n{plan_details(state['itinerary'])}"
                         f"\n\nTRAVELER'S REPLY:\n{answer}"),
        ])
    except Exception as e:
        logger.error(f"feedback interpreter failed: {e!r}")
        return None


# Node to interpret feedback by user from the review node above
def interpret_feedback(state: TripState):
    answer = (state.get("approval") or {}).get("answer", "")
    simple = answer.lower().strip(" .!")

    spec: TripSpec = state["spec"]

    if simple in APPROVE_WORDS:
        return {"approval": {"action": "approve"}}
    if simple in CANCEL_WORDS:
        return {"approval": {"action": "cancel"}, "messages": [AIMessage("Okay, I've stopped here.")]}

    decision = _ask_llm(spec, state, answer)
    if decision is None:
        decision = FeedbackDecision(intent="change", request=answer)

    if decision.intent == "approve":
        return {"approval": {"action": "approve"}}

    if decision.intent == "cancel":
        return {"approval": {"action": "cancel"}, "messages": [AIMessage("Okay, I've stopped here.")]}

    requests = [*(state.get("user_feedback") or []), decision.request or answer]
    update: dict = {"user_feedback": requests, "revisions": 0}

    # Changes to the trip itself.
    changes = decision.trip_changes.model_dump(exclude_none=True) if decision.trip_changes else {}
    note = changes.pop("add_note", None)

    if note:
        changes["notes"] = f"{spec.notes}; {note}".strip("; ")

    if changes:
        try:
            spec = TripSpec(**(spec.model_dump() | changes))
        except ValidationError as e:
            problems = "; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors())
            return {"approval": {"action": "retry",
                                 "message": f"I couldn't apply that change: {problems}."}}
        update["spec"] = spec

    if FRESH_RESEARCH_FIELDS & changes.keys():
        logger.info(f"trip changed ({', '.join(changes)}); researching everything again")
        return update | {"research_feedback": None, "approval": {"action": "research"}}
    if decision.research:
        feedback = {r.domain: f"The traveler asked: {r.what_to_find}" for r in decision.research}
        logger.info(f"researching again for the user's request: {feedback}")
        return update | {"research_feedback": feedback, "approval": {"action": "research"}}
    return update | {"approval": {"action": "replan"}}


def route_after_review(state: TripState):
    action = (state.get("approval") or {}).get("action")
    if action == "approve":
        return "export_itinerary"
    if action == "cancel":
        return END
    if action == "research":
        return RESEARCH          # the research nodes skip domains without feedback, as in the budget loop
    if action == "retry":
        return "review"
    return "build_itinerary"     # replan with the options already found





