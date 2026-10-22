
from app.state import Itinerary, TripSpec


def plan_summary(spec: TripSpec, it: Itinerary, budget_ok: bool) -> str:
    cur = spec.currency
    lines = [f"Here's your plan for {spec.destination}."]

    if it.transport is None or it.lodging is None:
        missing = " and ".join(k for k in ("transport", "lodging") if getattr(it, k) is None)
        lines.append(f"I couldn't find any {missing} options, so the plan is incomplete.")

    if budget_ok:
        lines.append(f"Total: {it.total():,.0f} {cur} of your {spec.budget:,.0f} {cur} budget "
                     f"({it.remaining():,.0f} {cur} left for food and extras).")

    elif it.remaining() < 0:
        lines.append(f"The cheapest plan I could make comes to {it.total():,.0f} {cur}, "
                     f"{-it.remaining():,.0f} {cur} over your {spec.budget:,.0f} {cur} budget.")

    if it.reasoning:
        lines.append(it.reasoning)
    
    return "\n".join(lines)



def plan_details(it: Itinerary) -> str:
    """What's booked, then the day-by-day schedule. Suggestions are marked."""
    lines = ["Booked items:"]

    for o in it.chosen():
        est = " (estimate)" if o.price_is_estimate else ""
        lines.append(f"  - {o.title}: {o.price:,.0f} {o.currency}{est}")

    if not it.days:
        lines.append("\n(No day-by-day schedule this time.)")

    for d in it.days:
        lines.append(f"\nDay {d.day} ({d.date:%a %b %d}): {d.title}")

        for item in d.items:
            tag = " (suggestion)" if item.suggestion else ""
            lines.append(f"  {item.time or '     '}  {item.title}{tag}")

    return "\n".join(lines)
