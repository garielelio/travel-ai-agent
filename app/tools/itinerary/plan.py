"""Build the itinerary with one LLM call, then run a few small checks.
 
The LLM sees everything research found and writes a timed, day-by-day plan.
Entries that use a researched option carry its ref. Then code:
  1. keeps a ref only if it exists in the research results,
  2. marks every entry without a valid ref as a suggestion (code decides this, not the LLM),
  3. keeps one transport and one lodging (the first ones the plan uses),
  4. computes the total from the options the plan uses: the LLM never does the money,
  5. if the plan is over budget and a cheaper plan is possible, asks the LLM once to revise.
If the LLM call fails, it falls back to a rank-based choice with no schedule.
"""

from datetime import timedelta
from functools import lru_cache
import re

from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel, Field

from app.state import DayPlan, Itinerary, ItineraryItem, Option, TripSpec
from app.tools.itinerary.describe import describe_option
from app.tools.itinerary.select import choose_options
from constants import HAIKU
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, HumanMessage
from helper import logger

PLAN_PROMPT = """You are a travel planner. Write a detailed, timed, day-by-day schedule for this trip,
using the researched options below.
 
Choose:
- exactly one transport option and one lodging option,
- the activities that best fit the traveler's interests and pace.
Keep the options you use within the budget, leaving money for meals and local transport.
The exact total is computed afterwards, and you'll be told if it's over.
 
Schedule every day, from day 1 ({start}) to day {n_days} ({end}):
- day 1 starts with the outbound travel; check in after arriving. Respect the travel times.
- the last day ends with check-out and the travel home.
- add meals, walks, rest, and getting between places where they make sense.
 
Refs:
- An entry that uses a researched option MUST carry that option's ref, copied exactly.
- Everything else (meals, walks, free time, getting around) has NO ref. Those are shown to the
  traveler as suggestions: don't give them prices or links, and don't present them as booked.
 
If the traveler has asked for changes to an earlier plan, follow every request and keep the rest
of the current plan the same."""

PLANNER_MODEL = HAIKU
TIME = re.compile(r"^([01]?\d|2[0-3]):[0-5]\d$")

class PlanEntry(BaseModel):
    time: str = Field(description="Start time, 24-hour HH:MM, e.g. '14:30'")
    title: str = Field(description="What happens, e.g. 'Check in at Memmo Alfama', 'Lunch in Baixa'")
    ref: str | None = Field(None, description="Ref of the researched option this entry uses "
                                              "(transport, lodging or activity). Null for anything else")
    note: str = Field("", description="Practical tip: how to get there, how long it takes, what to book")

class PlanDay(BaseModel):
    day: int = Field(description="Day number, starting at 1")
    title: str = Field(description="Short theme, e.g. 'Arrival and Alfama'")
    entries: list[PlanEntry]

class TripPlan(BaseModel):
    days: list[PlanDay]
    reasoning: str = Field(description="2-3 sentences for the traveler: why these options, "
                                       "and the main trade-off")

@lru_cache(maxsize=1)
def _planner():
    return ChatAnthropic(model=PLANNER_MODEL, max_tokens=8000).with_structured_output(TripPlan)

def _ask_llm(messages: list[BaseMessage]) -> TripPlan | None:
    try:
        return _planner().invoke(messages)
    except Exception as e:
        logger.error(f"planner LLM failed: {e!r}")
        return None

# ─────────────────────────────────────────────── prompt generation

def _current_plan(it: Itinerary) -> str:
    lines = [f"Uses: {', '.join(o.id for o in it.chosen()) or 'nothing'}"]
    for d in it.days:
        lines.append(f"Day {d.day}: {d.title}")
        lines += [f"  {i.time} {i.title}{' [' + i.option_id + ']' if i.option_id else ''}" for i in d.items]
    return "\n".join(lines)

def build_prompt(spec: TripSpec, options: dict[str, list[Option]],
                 requests: list[str] = (), previous: Itinerary | None = None) -> str:
    lines = [
        f"Trip: {spec.origin} → {spec.destination}, {spec.start_date} to {spec.end_date}, "
        f"{spec.travelers} traveler(s). Budget {spec.budget:,.0f} {spec.currency}.",
        f"Interests: {', '.join(spec.interests) or 'none given'}. Notes: {spec.notes or 'none'}.",
    ]
    for group, opts in options.items():
        lines.append(f"\n{group.upper()} OPTIONS:")
        for o in opts:
            est = " (estimate)" if o.price_is_estimate else ""
            details = describe_option(o)
            lines.append(f"ref={o.id} | {o.title} | {o.price:,.0f} {o.currency}{est}"
                         f"{' | ' + details if details else ''}{' | ' + o.notes if o.notes else ''}")
        if not opts:
            lines.append("(none found)")
    if requests:
        lines.append("\nTRAVELER'S CHANGE REQUESTS (oldest first):")
        lines += [f"- {r}" for r in requests]
        if previous is not None:
            lines.append(f"\nCURRENT PLAN:\n{_current_plan(previous)}")
    return "\n".join(lines)

# ─────────────────────────────────────────────── checks

def check_plan(spec: TripSpec, plan: TripPlan, found: dict[str, Option]) -> Itinerary:
    """Turn the LLM's plan into an Itinerary. Only real refs survive; everything else is a suggestion."""
    n_days = (spec.end_date - spec.start_date).days + 1
    transport: Option | None = None
    lodging: Option | None = None
    activities: list[Option] = []
    days: list[DayPlan] = []

    for d in sorted(plan.days, key=lambda d: d.day):
        if not 1 <= d.day <= n_days or any(x.day == d.day for x in days):
            logger.info(f"dropping day {d.day} (outside the trip or repeated)")
            continue
        items = []
        for e in d.entries:
            opt = found.get((e.ref or "").strip())
            # One transport and one lodging: the first ones the plan uses.
            if opt is not None and opt.kind == "transport":
                transport = transport or opt
                opt = opt if opt.id == transport.id else None
            elif opt is not None and opt.kind == "lodging":
                lodging = lodging or opt
                opt = opt if opt.id == lodging.id else None
            elif opt is not None and all(a.id != opt.id for a in activities):
                activities.append(opt)
            if e.ref and opt is None:
                logger.info(f"ref {e.ref!r} is unknown or a second transport/lodging; marking as suggestion")
            time = e.time.strip()
            items.append(ItineraryItem(
                time=time if TIME.match(time) else "",
                title=e.title.strip(),
                option_id=opt.id if opt else None,
                suggestion=opt is None,
                note=e.note.strip(),
            ))
        days.append(DayPlan(day=d.day, date=spec.start_date + timedelta(days=d.day - 1),
                            title=d.title.strip() or f"Day {d.day}", items=items))
 
    return Itinerary(transport=transport, lodging=lodging, activities=activities, days=days,
                     currency=spec.currency, budget=spec.budget, reasoning=plan.reasoning.strip())

def _cheaper_plan_possible(spec: TripSpec, options: dict[str, list[Option]]) -> bool:
    cheapest = sum(min((o.price for o in options.get(k) or []), default=0) for k in ("transport", "lodging"))
    return cheapest <= spec.budget

# ─────────────────────────────────────────────── entry point

def make_itinerary(spec: TripSpec, options: dict[str, list[Option]],
                   requests: list[str] = (), previous: Itinerary | None = None) -> Itinerary:
    """`requests` are the user's change requests on earlier drafts; `previous` is the current plan."""
    found = {o.id: o for opts in options.values() for o in opts}
    messages: list[BaseMessage] = [
        SystemMessage(PLAN_PROMPT.format(start=spec.start_date, end=spec.end_date,
                                         n_days=(spec.end_date - spec.start_date).days + 1)),
        HumanMessage(build_prompt(spec, options, requests, previous)),
    ]
    plan = _ask_llm(messages)
    if plan is None:
        sel = choose_options(spec, options.get("transport") or [], options.get("lodging") or [],
                             options.get("activities") or [])
        return Itinerary(transport=sel.transport, lodging=sel.lodging, activities=sel.activities,
                         currency=spec.currency, budget=spec.budget)

    itinerary = check_plan(spec, plan, found)
    if itinerary.remaining() < 0 and _cheaper_plan_possible(spec, options):
        over = -itinerary.remaining()
        logger.info(f"plan is {over:.0f} {spec.currency} over budget; asking for one revision")
        revised = _ask_llm(messages + [
            AIMessage(plan.model_dump_json()),
            HumanMessage(f"The options in your plan cost {itinerary.total():,.0f} {spec.currency}, "
                         f"{over:,.0f} over the {spec.budget:,.0f} budget. Revise the plan: use cheaper "
                         f"options or fewer activities. Return the full plan again."),
        ])
        if revised is not None:
            second = check_plan(spec, revised, found)
            if second.total() < itinerary.total():
                itinerary = second
    return itinerary