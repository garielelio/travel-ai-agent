
from app.agents.research import BUDGET_SHARE
from app.state import Itinerary, Option, TripSpec, TripState
from app.tools.itinerary.plan import make_itinerary
from helper import logger

MAX_REVISIONS = 3
RESEARCH = ["transport", "lodging", "activities"]

def prepare_research(state: TripState):
    """Reset per-trip keys, so a new request in the same thread starts clean."""
    return {"revisions": 0, "research_feedback": None, "itinerary": None, "budget_ok": False,
            "user_feedback": [], "approval": None, "export_path": None, "bookings": []}


def build_itinerary(state: TripState):
    spec: TripSpec = state["spec"]

    options = {k: state.get(k) or [] for k in RESEARCH}
    previous = state.get("itinerary")
    current_ids = {o.id for opts in options.values() for o in opts}

    if previous is not None and not {o.id for o in previous.chosen()} <= current_ids:
        previous = None          # researched from scratch (new dates/places): the old plan doesn't apply
    
    itinerary = make_itinerary(spec, options, requests=state.get("user_feedback") or [], previous=previous)
    logger.info(f"Itinerary: {len(itinerary.days)} day(s), {len(itinerary.activities)} activities, "
        f"total {itinerary.total():.0f} {spec.currency}")
    return {"itinerary": itinerary}


HOW_TO_SAVE = {
    "transport": "Consider cheaper modes (bus, train, driving), nearby airports, or flights with a stop.",
    "lodging": "Consider a cheaper area, guesthouses or hostels, or a lower hotel class.",
}

def make_feedback(spec: TripSpec, itinerary: Itinerary, state: TripState) -> dict[str, str]:
    """Which domains to research again, and what each should change.
    Activities are never re-researched for budget: the planner can simply use fewer."""

    feedback: dict[str, str] = {}

    over = -itinerary.remaining()

    for key in ("transport", "lodging"):
        options: list[Option] = state.get(key) or []

        if not options:
            feedback[key] = "The last search found nothing usable. Try a broader search."
            continue

        budget_share = spec.budget * BUDGET_SHARE[key]

        cheapest = min(o.price for o in options)

        if over > 0 and cheapest > budget_share:
            feedback[key] = (f"The plan is {over:.0f} {spec.currency} over budget. The cheapest {key} "
                                f"option found cost {cheapest:.0f}; find options under {budget_share:.0f} "
                                f"{spec.currency}. {HOW_TO_SAVE[key]}")

    if over > 0 and not feedback:
        # Neither is over its share on its own: target whichever the plan spends most on.
        key = max(("transport", "lodging"),
                  key=lambda k: getattr(itinerary, k).price if getattr(itinerary, k) else 0)
        feedback[key] = (f"The plan is {over:.0f} {spec.currency} over budget. Find {key} options "
                         f"at least {over:.0f} {spec.currency} cheaper. {HOW_TO_SAVE[key]}")
    
    return feedback



# ----------------------- Functions to check budgets -----------------------

# Validate budget node
def validate_budget(state: TripState):
    spec: TripSpec = state["spec"]

    itinerary: Itinerary = state["itinerary"]
    revisions = state.get("revisions", 0)

    ok = itinerary.remaining() >= 0 and itinerary.transport is not None and itinerary.lodging is not None

    logger.info(f"Budget check: {itinerary.total():.0f} / {spec.budget:.0f} {spec.currency} -> "
        f"{'ok' if ok else 'not ok'} (revision {revisions})")

    if ok or revisions >= MAX_REVISIONS:
        return {"budget_ok": ok, "research_feedback": None}

    feedback = make_feedback(spec, itinerary, state)
    if not feedback:
        return {"budget_ok": ok, "research_feedback": None}

    logger.info(f"Researching again: {feedback}")

    return {"budget_ok": False, "research_feedback": feedback, "revisions": revisions + 1}


def route_after_validate(state: TripState):
    # A list -> the research nodes run again in parallel. Domains without feedback return
    # immediately and keep their results, so the join after them still fires.
    return RESEARCH if state.get("research_feedback") else "review"

    