"""Rank-based fallback choice, used only when the LLM planner fails.

The research agents return options best-first. This keeps the best-ranked transport + lodging
pair that fits the budget (or the cheapest pair if none fits), then adds activities in rank
order while money remains.
"""
from dataclasses import dataclass, field

from app.state import Option, TripSpec


@dataclass
class Selection:
    transport: Option | None
    lodging: Option | None
    activities: list[Option] = field(default_factory=list)

    @property
    def base_cost(self) -> float:
        return sum(o.price for o in (self.transport, self.lodging) if o is not None)


def choose_options(spec: TripSpec, transport: list[Option], lodging: list[Option],
                   activities: list[Option]) -> Selection:
    limit = max(1, (spec.end_date - spec.start_date).days)       # about one activity per day
    best_key, best = None, None
    for ti, t in enumerate(transport or [None]):
        for li, l in enumerate(lodging or [None]):
            sel = Selection(t, l)
            fits = sel.base_cost <= spec.budget
            key = (0, ti + li, sel.base_cost) if fits else (1, sel.base_cost, 0)
            if best_key is None or key < best_key:
                best_key, best = key, sel
    money_left = spec.budget - best.base_cost
    for a in activities:
        if len(best.activities) < limit and a.price <= money_left:
            best.activities.append(a)
            money_left -= a.price
    return best