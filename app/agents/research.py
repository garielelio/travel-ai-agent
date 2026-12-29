from typing import Sequence

from langchain.agents import create_agent
from langchain_anthropic import ChatAnthropic
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage

from app.state import Option, ResearchResult, TripSpec, TripState
from constants import HAIKU
from helper import logger


BUDGET_SHARE = {"transport": 0.4, "lodging": 0.4, "activities": 0.2}
RECURSION_LIMIT = 20

def spec_brief(spec: TripSpec, state_key: str, feedback: str | None = None) -> str:
    """The message that is being passed to each subagent. Taken from the TripSpec"""
    nights = (spec.end_date - spec.start_date).days
    share = spec.budget * BUDGET_SHARE[state_key]
    target = f"aim to keep {state_key} under about {share:.0f} {spec.currency} in total"
    if state_key == "lodging":
        target += f" (about {share / nights:.0f} per night)"

    lines = [
        f"Trip: {spec.origin} -> {spec.destination}, {spec.start_date} to {spec.end_date} "
        f"({nights} nights), {spec.travelers} traveler(s).",
        f"Currency: {spec.currency}. Pass it to every search.",
        f"Total budget {spec.budget:.0f} {spec.currency}; {target}.",
        f"Interests: {', '.join(spec.interests) or 'none given'}.",
        f"Notes: {spec.notes or 'none'}.",
    ]

    if feedback:  # from validate_budget or the user's change request
        lines.append(f"Feedback on the previous plan: {feedback}")
    return "\n".join(lines)

def collect_options(messages: Sequence[BaseMessage]) -> dict[str, Option]:
    """Every Option the tools returned during this run, keyed by ref."""
    return {o.id: o
            for m in messages if isinstance(m, ToolMessage)
            for o in (m.artifact or []) if isinstance(o, Option)}

def resolve_picks(research: ResearchResult, found: dict[str, Option]) -> list[Option]:
    """Turn the agent's refs back into full Options. Unknown refs are dropped,
    so the model can't invent an option, a price, or a URL."""
    options: list[Option] = []
    uses: dict[str, int] = {}

    for pick in research.picks:
        opt = found.get(pick.ref.strip())
        if opt is None:
            logger.info(f"dropping unknown ref {pick.ref!r}")
            continue
        n = uses.get(opt.id, 0)
        if n and opt.kind != "activity":   # same route/hotel picked twice
            continue
        uses[opt.id] = n + 1

        update: dict = {"notes": pick.notes}
        # The model may only price results the tool couldn't (price 0 + estimate flag):
        # activities and transit with an unknown or foreign-currency fare.
        if pick.est_price is not None and opt.price_is_estimate and opt.price == 0:
            update["price"] = max(0.0, pick.est_price)
        if opt.kind == "activity":
            if pick.title:
                update["title"] = pick.title
            if n:
                update["id"] = f"{opt.id}-{n + 1}"
        options.append(opt.model_copy(update=update, deep=True))
    return options

def make_research_node(state_key: str, tools: list, system_prompt:str, agent=None):
    """Build a graph node that runs one research subagent and writes `state_key`.
 
    The subagent keeps its own message history. Only the resolved Options go back
    to TripState, so tool-call chatter never reaches the user's messages.
    Pass `agent=` in tests to skip the real model.
    """
    if agent is None:
        agent = create_agent(
            model=ChatAnthropic(model=HAIKU),
            tools=tools,
            system_prompt=system_prompt,
            response_format=ToolStrategy(ResearchResult),   # retries on a malformed answer
            name=f"{state_key}_research",
        )

    def node(state: TripState):
        requested = state.get("research_feedback")     # None = research everything
        if requested and state_key not in requested:
            return {}                                  # keep this domain's earlier results

        logger.info(f"Starting {state_key} research...")
        brief = spec_brief(state["spec"], state_key, (requested or {}).get(state_key))
        nothing = {} if requested else {state_key: []}   # a failed retry keeps the earlier results
        try:
            result = agent.invoke({"messages": [HumanMessage(brief)]},
                                  {"recursion_limit": RECURSION_LIMIT})
        except Exception as e:                         # one failed domain shouldn't kill the run
            logger.error(f"{state_key} research failed: {e!r}")
            return nothing

        research: ResearchResult | None = result.get("structured_response")
        if research is None:
            logger.info(f"{state_key} research returned no structured answer")
            return nothing

        options = resolve_picks(research, collect_options(result["messages"]))
        logger.info(f"{state_key}: {len(options)} option(s). {research.summary}")
        return {state_key: options} if options else nothing

    node.__name__ = state_key
    node.agent = agent          # exposed for tests
    return node