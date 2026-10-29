import asyncio
import base64
import html
import os
import time

from langchain_core.messages import AIMessage

from app.tools.flight import resolve_flight_booking
from app.tools.itinerary.describe import describe_option
from app.tools.lodging import resolve_hotel_booking
from app.state import BookingHandoff, Itinerary, Option, TripSpec, TripState
from helper import logger

HANDOFF_MODEL = "claude-sonnet-4-6"      # sonnet-5-5 rejects the forced tool_choice browser-use sends (HTTP 400)
MAX_STEPS = 15
HANDOFF_KINDS = {"transport", "lodging"}  # activity URLs are usually listing pages: give those as links

HANDOFF_TASK = """The booking page is already open (it should be the seller's page for this exact item). Find this booking on it:
{kind} "{title}", about {price:,.0f} {currency} in total, for {travelers} traveler(s), {dates}.
Details: {details}
Select it and continue through the booking flow until a page asks for traveler details or payment.
Then STOP.
Never type personal, contact, or payment information. Never log in or create an account.
Never click a button that completes a purchase.
If you hit a CAPTCHA, a login wall, or the item is unavailable, stop and say so.
Finish by reporting the current URL and what the page is asking for."""


def needs_booking(it: Itinerary) -> list[Option]:
    """Everything with something to book. A drive in your own car has nothing to book."""
    return [o for o in it.chosen()
            if not (o.details is not None and o.details.type == "drive" and o.details.own_car)]


def launch_url(url: str, post: dict | None) -> str:
    """A flight's checkout is a POST request. Open a tiny self-submitting form that sends it."""
    if not post:
        return url
    fields = "".join(f'<input type="hidden" name="{html.escape(k)}" value="{html.escape(v)}">'
                     for k, v in post.items())
    page = (f'<!doctype html><body onload="document.forms[0].submit()">'
            f'<form method="post" action="{html.escape(url)}">{fields}</form>Opening booking…</body>')
    # A data: URL, because browser-use refuses file:// pages (they have no hostname to check)
    return "data:text/html;base64," + base64.b64encode(page.encode("utf-8")).decode("ascii")


def resolve_target(o: Option) -> str:
    """Best page to open for this item: the seller's own checkout if we can find it, else the Google link."""
    try:
        if o.kind == "transport" and o.provider == "google_flights":
            found = resolve_flight_booking(o)
            if found:
                return launch_url(*found)
        elif o.kind == "lodging":
            found = resolve_hotel_booking(o)
            if found:
                return found
    except Exception:
        logger.exception(f"couldn't find a direct booking link for {o.id}")
    return o.booking_url or o.url


async def hand_off_one(spec: TripSpec, o: Option, llm, browser, url: str, new_tab: bool) -> BookingHandoff:
    """Drive one item to checkout in its own tab of the shared browser."""
    from browser_use import Agent
    started = time.monotonic()
    try:
        agent = Agent(
            task=HANDOFF_TASK.format(kind=o.kind, title=o.title, price=o.price, currency=o.currency,
                                     travelers=spec.travelers, dates=f"{spec.start_date} to {spec.end_date}",
                                     details=describe_option(o) or "none"),
            llm=llm,
            browser=browser,
            # Open the page in code. Passing initial_actions also turns off browser-use's
            # automatic "open the URL from the task", which would reuse the current tab.
            initial_actions=[{"navigate": {"url": url, "new_tab": new_tab}}],
            flash_mode=True,                 # skip the thinking/evaluation text each step
            use_judge=False,                 # no extra LLM call after the run
            enable_planning=False,
            max_actions_per_step=3,
            vision_detail_level="low",
            step_timeout=90,
        )
        history = await agent.run(max_steps=MAX_STEPS)
        ok = bool(history.is_successful())          # None (ran out of steps) counts as not done
        urls = [u for u in history.urls() if u]
        return BookingHandoff(option_id=o.id, status="at_checkout" if ok else "failed",
                              checkout_url=urls[-1] if ok and urls else None,
                              error=None if ok else (history.final_result()
                                                     or f"didn't reach checkout in {MAX_STEPS} steps"))
    except Exception as e:
        logger.exception(f"handoff failed for {o.id}")
        return BookingHandoff(option_id=o.id, status="failed", error=str(e)[:200])
    finally:
        logger.info(f"handoff for {o.id} took {time.monotonic() - started:.0f}s")


async def run_handoffs(spec: TripSpec, items: list[Option]) -> list[BookingHandoff]:
    from browser_use import Browser, ChatAnthropic   # ImportError here → links (handled by the node)
    llm = ChatAnthropic(model=HANDOFF_MODEL)
    # Direct links are quick API calls: look them all up at once, then drive the browser one item at a time
    # (agents sharing one browser would fight over which tab is focused).
    urls = await asyncio.gather(*(asyncio.to_thread(resolve_target, o) for o in items))
    browser = Browser(headless=False, keep_alive=True)      # stays open for the user
    await browser.start()
    results = []
    for i, (o, url) in enumerate(zip(items, urls)):
        results.append(await hand_off_one(spec, o, llm, browser, url, new_tab=i > 0))
    return results


def handoff_message(items: list[Option], results: list[BookingHandoff]) -> str:
    by_id = {r.option_id: r for r in results}
    opened = [o for o in items if by_id.get(o.id) and by_id[o.id].status == "at_checkout"]
    lines = []
    if opened:
        lines.append(f"I opened {len(opened)} of {len(items)} bookings at checkout, each in its own tab "
                     "of one browser window. Review the details and pay there; I haven't entered any personal or payment information.")
    rest = [o for o in items if o not in opened]
    if rest:
        lines.append("Continue to booking:" if not opened else "These need you to continue yourself:")
        for o in rest:
            reason = by_id[o.id].error if o.id in by_id and by_id[o.id].error else ""
            lines.append(f"  - {o.title}: {o.booking_url or o.url}" + (f" ({reason})" if reason else ""))
    return "\n".join(lines) or "There was nothing to book."


async def booking_handoff(state: TripState):
    spec: TripSpec = state["spec"]
    items = needs_booking(state["itinerary"])
    if not items:
        return {"bookings": [], "messages": [AIMessage("There was nothing to book.")]}

    to_open = [o for o in items if o.kind in HANDOFF_KINDS]
    results: list[BookingHandoff] = []
    if os.getenv("BOOKING_HANDOFF", "on").lower() in ("off", "0", "false"):
        logger.info("booking handoff is switched off; giving the user links")
    elif to_open:
        try:
            results = await run_handoffs(spec, to_open)
        except ImportError:
            logger.warning("browser-use isn't installed; giving the user links instead")
        except Exception:
            logger.exception("booking handoff couldn't start")
    return {"bookings": results, "messages": [AIMessage(handoff_message(items, results))]}