from app.state import TripSpec


BUDGET_SHARE = {"transport": 0.4, "lodging": 0.4, "activities": 0.2}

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

    if feedback:  # Hook for the validate_budget / edit loop later (not yet implemented)
        lines.append(f"Feedback on the previous plan: {feedback}")
    return "\n".join(lines)