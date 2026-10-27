import os

from langchain_core.messages import AIMessage
from app.state import BookingHandoff, Itinerary, Option, TripSpec, TripState
from constants import HAIKU
from helper import logger
from langchain_anthropic import ChatAnthropic

MAX_STEPS = 30

def bookable(it: Itinerary) -> list[Option]:
    """Everything with something to book. A drive in your own car has nothing to book."""
    return [o for o in it.chosen()
            if not (o.details is not None and o.details.type == "drive" and o.details.own_car)]

HANDOFF_TASK = """Open {url} in a NEW TAB.
Find this booking: {kind} "{title}", about {price:,.0f} {currency} in total, for {travelers} traveler(s), {dates}.
Select it and continue through the booking flow until a page asks for traveler details or payment.
Then STOP.
Never type personal, contact, or payment information. Never log in or create an account.
Never click a button that completes a purchase.
If you hit a CAPTCHA, a login wall, or the item is unavailable, stop and say so.
Finish by reporting the current URL and what the page is asking for."""

async def run_handoffs(spec: TripSpec, items: list[Option]) -> list[BookingHandoff]:
    from browser_use import Agent, Browser

    browser = Browser(headless=False, keep_alive=True)
    llm = ChatAnthropic(model=HAIKU, temperature=0)
    results = []

    for i in items:
        task = HANDOFF_TASK.format(url=i.booking_url or i.url, kind=i.kind, title=i.title, price=i.price,
                                   currency=i.currency, travelers=spec.travelers,
                                   dates=f"{spec.start_date} to {spec.end_date}")
        
        try:
            agent = Agent(
                task=task,
                llm=llm,
                browser=browser
            )

            agent_result = await agent.run(max_steps=MAX_STEPS)

            urls = [u for u in agent_result.urls() if u]
            ok = bool(agent_result.is_successful())
            results.append(BookingHandoff(option_id=i.id, status="at_checkout" if ok else "failed",
                                          checkout_url=urls[-1] if ok and urls else None,
                                          error=None if ok else (agent_result.final_result() or "didn't reach checkout")))

        except Exception as e:
            logger.error(f"handoff failed for {i.id}: {e!r}")
            results.append(BookingHandoff(option_id=i.id, status="failed", error=str(e)[:200]))

        return results
    

def handoff_message(items: list[Option], results: list[BookingHandoff]) -> str:
    by_id = {r.option_id: r for r in results}
    opened = [o for o in items if by_id.get(o.id) and by_id[o.id].status == "at_checkout"]
    lines = []
    if opened:
        lines.append(f"I opened {len(opened)} of {len(items)} bookings at checkout in the browser window. "
                     "Review the details and pay there; I haven't entered any personal or payment information.")
    rest = [o for o in items if o not in opened]
    if rest:
        lines.append("Continue to booking:" if not opened else "These need you to continue yourself:")
        lines += [f"  - {o.title}: {o.booking_url or o.url}" for o in rest]
    return "\n".join(lines) or "There was nothing to book."


async def booking_handoff(state: TripState):
    spec: TripSpec = state["spec"]
    items = bookable(state["itinerary"])

    if not items:
        return {"bookings": [], "messages": [AIMessage("There was nothing to book.")]}

    if os.getenv("BOOKING_HANDOFF", "true").lower() in ("0", "false"):
        results = []
    else:
        try:
            results = await run_handoffs(spec, items)
        except ImportError:
            logger.info("browser-use isn't installed; giving the user links instead")
            results = []
        except Exception as e:                                   # e.g. the browser couldn't start
            logger.info(f"booking handoff couldn't start: {e!r}")
            results = []
    return {"bookings": results, "messages": [AIMessage(handoff_message(items, results))]}
