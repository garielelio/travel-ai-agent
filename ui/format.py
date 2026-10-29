"""Markdown for the Chainlit UI. Plain functions, so they're easy to test."""
from app.tools.present import plan_summary
from app.state import Itinerary, Option, TripSpec

# Graph node → what the user sees once that step finishes. None = don't show it.
STEP_LABELS = {
    "intake": "Read your trip details",
    "prepare_research": None,
    "transport": "Compared ways to get there",
    "lodging": "Found places to stay",
    "activities": "Found things to do",
    "build_itinerary": "Drafted the itinerary",
    "validate_budget": "Checked the budget",
    "review": None,
    "interpret_feedback": "Read your changes",
    "export_itinerary": "Saved the spreadsheet",
    "booking_handoff": "Opened the bookings",
}


def _cell(text: str) -> str:
    return text.replace("|", "\\|")              # a "|" in a title would break the table


def _price(o: Option) -> str:
    return f"{o.price:,.0f} {o.currency}{' (estimate)' if o.price_is_estimate else ''}"


def _link(o: Option, label: str = "Booking page") -> str:
    return f"[{label}]({o.booking_url or o.url})"


def plan_markdown(spec: TripSpec, it: Itinerary, budget_ok: bool) -> str:
    """The whole plan, for review: summary, what gets booked, and the day-by-day schedule."""
    lines = [f"## {spec.origin} to {spec.destination}",
             f"{spec.start_date:%a %b %d} to {spec.end_date:%a %b %d}, "
             f"{spec.travelers} {'traveler' if spec.travelers == 1 else 'travelers'}", "",
             plan_summary(spec, it, budget_ok).replace("\n", "\n\n"), "",
             "### What gets booked", "", "| Item | Price | |", "|---|---:|---|"]
    lines += [f"| {_cell(o.title)} | {_price(o)} | {_link(o)} |" for o in it.chosen()]

    lines += ["", "### Day by day"]
    if not it.days:
        lines.append("No schedule this time. Ask for a change to try again.")
    by_id = {o.id: o for o in it.chosen()}
    for d in it.days:
        lines += ["", f"**Day {d.day}, {d.date:%a %b %d}: {d.title}**", ""]
        for item in d.items:
            opt = by_id.get(item.option_id)
            parts = [f"**{item.time}**" if item.time else "", item.title]
            if item.suggestion:
                parts.append("_(suggestion)_")
            if item.note:
                parts.append(f"— {item.note}")
            if opt:
                parts.append(_link(opt))
            lines.append("- " + " ".join(p for p in parts if p))
    lines += ["", "_Suggestions weren't found in the search and aren't priced; "
                  "only the booked items count toward the budget._"]
    return "\n".join(lines)