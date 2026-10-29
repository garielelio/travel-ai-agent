from datetime import date, datetime, timezone

from langchain_core.tools import tool

from app.state import LodgingDetails, Option
from app.tools.serpapi import serpapi_search
from helper import logger, new_ref

MAX_RESULTS = 8

def _to_option(p: dict, params: dict, page_url: str, nights: int, quoted_at: datetime) -> Option:
    nightly = (p.get("rate_per_night") or {}).get("extracted_lowest")
    total = (p.get("total_rate") or {}).get("extracted_lowest")
    estimated = total is None
    if estimated:
        total = nightly * nights            # raises TypeError when there's no price at all → skipped
    hotel_class = p.get("extracted_hotel_class")
    label = f"{hotel_class}-star hotel" if hotel_class else p.get("type", "lodging")
    return Option(
        id=new_ref("lodging"),
        kind="lodging",
        title=f"{p['name']} ({label})",
        price=float(total),
        currency=params["currency"],
        price_is_estimate=estimated,
        quoted_at=quoted_at,
        url=p.get("link") or page_url,
        booking_url=p.get("link"),
        provider="google_hotels",
        provider_ref={k: p[k] for k in ("property_token", "serpapi_property_details_link") if k in p},
        search_params=params,
        details=LodgingDetails(
            name=p["name"],
            check_in=date.fromisoformat(params["check_in_date"]),
            check_out=date.fromisoformat(params["check_out_date"]),
            nightly_rate=nightly,
            hotel_class=hotel_class,
        ),
        rating=p.get("overall_rating"),
    )

def resolve_hotel_booking(o: Option) -> str | None:
    """Find a direct booking link for a chosen hotel (the hotel's own site if offered, else the cheapest)."""
    token = o.provider_ref.get("property_token")
    if not token:
        return None
    p = o.search_params
    data = serpapi_search({"engine": "google_hotels", "property_token": token, "q": p.get("q", o.title),
                           "check_in_date": p["check_in_date"], "check_out_date": p["check_out_date"],
                           "adults": p.get("adults", 1), "currency": p.get("currency", o.currency), "hl": "en"})
    offers = [f for f in data.get("featured_prices", []) + data.get("prices", []) if f.get("link")]
    if not offers:
        return None
    official = next((f for f in offers if f.get("official")), None)
    cheapest = min(offers, key=lambda f: (f.get("rate_per_night") or {}).get("extracted_lowest") or float("inf"))
    return (official or cheapest)["link"]


@tool(response_format="content_and_artifact")
def search_hotels(location: str, check_in: str, check_out: str, adults: int = 1, currency: str = "USD", max_price_per_night: int | None = None):
    """Search hotels and vacation rentals on Google Hotels.
 
    `location` is free text, e.g. 'Ubud, Bali' or 'hotels near Shibuya Station'.
    Dates are ISO (YYYY-MM-DD). `max_price_per_night` filters out pricier places.
    Returns up to 8 options with a ref, total price for the stay, nightly rate, and rating.
    """
    params = {"engine": "google_hotels", "q": location,
              "check_in_date": check_in, "check_out_date": check_out,
              "adults": adults, "currency": currency.upper(), "hl": "en"}

    if max_price_per_night:
        params["max_price"] = int(max_price_per_night)

    try:
        nights = (date.fromisoformat(check_out) - date.fromisoformat(check_in)).days
        data = serpapi_search(params)
    except Exception as e:
        return f"search failed: {e}", []

    page = data.get("search_metadata", {}).get("google_hotels_url", "https://www.google.com/travel/hotels")

    quoted_at = datetime.now(timezone.utc)
    options = []
    for p in data.get("properties", []):
        if len(options) == MAX_RESULTS:
            break
        try:
            options.append(_to_option(p, params, page, nights, quoted_at))
        except (KeyError, ValueError, TypeError) as e:
            logger.error(f"skipping malformed hotel result: {e!r}")

    def line(o: Option) -> str:
        nightly = f"{o.details.nightly_rate:.0f}/night" if o.details.nightly_rate else "?/night"
        rating = f"rating {o.rating}" if o.rating else "no rating"
        est = " (estimated)" if o.price_is_estimate else ""
        return f"ref={o.id} | {o.title} | {o.price:.0f} {o.currency} total{est} ({nightly}) | {rating}"

    return "\n".join(map(line, options)) or "no hotels found", options