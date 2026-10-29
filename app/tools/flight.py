from datetime import date, datetime, timezone
from urllib.parse import parse_qsl

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from app.state import FlightDetails, Option
from app.tools.serpapi import serpapi_search
from helper import new_ref, logger, fmt_minutes

MAX_RESULTS = 8
AIRPORT_OVERHEAD_MIN = 180
SERP_TIME = "%Y-%m-%d %H:%M"

class FlightSearchInput(BaseModel):
    origin_iata: str = Field(description="Origin airport IATA code, e.g. YYZ")
    dest_iata: str = Field(description="Destination airport IATA code, e.g. NRT")
    outbound_date: str = Field(description="Outbound flight date. The format is YYYY-MM-DD")
    return_date: str = Field(description="Return flight date. The format is YYYY-MM-DD")
    adults: int = Field(default=1, ge=1, description="Number of adult passengers")
    currency: str = Field("USD", min_length=3, max_length=3, description="Currency for flight prices")

    @model_validator(mode="after")
    def check(self):
        if self.return_date <= self.outbound_date:
            raise ValueError("return_date must be after outbound_date")
        self.currency = self.currency.upper()
        return self

def convert_to_option(flight: dict, params: dict, page_url: str, quoted_at: datetime) -> Option:
    legs = flight["flights"]
    first, last = legs[0], legs[-1]
    airline = first.get("airline", "Unknown airline")
    stops = len(flight.get("layovers", [])) or len(legs) - 1
    route = f"{first['departure_airport']['id']}→{last['arrival_airport']['id']}"
    stop_txt = "nonstop" if stops == 0 else f"{stops} stop{'s' if stops > 1 else ''}"

    return Option(
        id=new_ref("flight"),
        kind="transport",
        title=f"{airline} {route}, {stop_txt}",
        price=float(flight["price"]),
        currency=params["currency"],
        quoted_at=quoted_at,
        url=page_url,
        provider="google_flights",
        # departure_token fetches the return legs; booking_token fetches booking options
        provider_ref={k: flight[k] for k in ("departure_token", "booking_token") if k in flight},
        search_params=params,
        details=FlightDetails(
            airline=airline,
            flight_numbers=[leg["flight_number"] for leg in legs if leg.get("flight_number")],
            depart_at=datetime.strptime(first["departure_airport"]["time"], SERP_TIME),
            arrive_at=datetime.strptime(last["arrival_airport"]["time"], SERP_TIME),
            stops=stops,
            duration_minutes=flight.get("total_duration"),
            cabin=(first.get("travel_class") or "economy").lower(),
        ),
    )



def _all_flights(data: dict) -> list[dict]:
    return data.get("best_flights", []) + data.get("other_flights", [])


def resolve_flight_booking(o: Option) -> tuple[str, dict] | None:
    """Find the seller's checkout request for a chosen flight: (url, form fields to POST).

    A round-trip outbound result only has a departure_token, so we first take the best matching
    return flight (which yields a booking_token), then ask for the booking options. Prefers booking
    with the airline itself over a travel agency. Returns None when SerpApi has nothing.
    """
    base = {k: v for k, v in o.search_params.items() if k not in ("departure_token", "booking_token")}
    token = o.provider_ref.get("booking_token")
    if not token and (dep := o.provider_ref.get("departure_token")):
        returns = _all_flights(serpapi_search({**base, "departure_token": dep}))
        token = next((r["booking_token"] for r in returns if r.get("booking_token")), None)
    if not token:
        return None

    options = serpapi_search({**base, "booking_token": token}).get("booking_options", [])
    requests = []
    for opt in options:
        part = opt.get("together") or opt.get("separate") or {}
        if part.get("booking_request", {}).get("url"):
            requests.append(part)
    if not requests:
        return None

    airline = (o.details.airline if o.details else "").lower()
    pick = next((p for p in requests if airline and airline in (p.get("book_with") or "").lower()), requests[0])
    req = pick["booking_request"]
    return req["url"], dict(parse_qsl(req.get("post_data") or ""))


@tool(
    args_schema=FlightSearchInput,
    response_format="content_and_artifact"
)
def search_flights(
    origin_iata: str,
    dest_iata: str,
    outbound_date: str,
    return_date: str,
    adults: int = 1,
    currency: str = "USD",
):
    """Search round-trip flights on Google Flights.

    Use 3-letter IATA airport codes (e.g. YYZ, DPS) and ISO dates (YYYY-MM-DD).
    Returns up to 8 outbound options, each with a ref, the round-trip price, stops,
    times, and total duration of the outbound journey.
    """

    params = {
        "engine": "google_flights",
        "type": "1",
        "departure_id": origin_iata.upper(),
        "arrival_id": dest_iata.upper(),
        "outbound_date": outbound_date,
        "return_date": return_date,
        "adults": adults,
        "currency": currency.upper(),
        "hl": "en"
    }

    try:
        data = serpapi_search(params)
    except Exception as e:
        return f"Search failed: {e}", []

    # Get the page URL
    page_url = data.get("search_metadata", {}).get("google_flights_url", "https://www.google.com/travel/flights")

    # Get the flights data stored in best_flights and other_flights
    raw = data.get("best_flights", []) + data.get("other_flights", [])

    quoted_at = datetime.now(timezone.utc)

    options = []
    for flight in raw:
        if len(options) == MAX_RESULTS:
            break
        try:
            options.append(convert_to_option(flight, params, page_url, quoted_at))
        except (KeyError, ValueError, TypeError) as e:   # missing price, odd time format, ...
            logger.warning(f"skipping malformed flight result: {e!r}")

    content = "\n".join(
        f"ref={o.id} | {o.title} | {o.price:.0f} {o.currency} round trip | "
        f"departs {o.details.depart_at:%Y-%m-%d %H:%M}, arrives {o.details.arrive_at:%Y-%m-%d %H:%M} "
        f"({fmt_minutes(o.details.duration_minutes)} in the air, "
        f"≈{fmt_minutes((o.details.duration_minutes or 0) + AIRPORT_OVERHEAD_MIN)} door-to-door)"
        for o in options
    )

    # Return content and artifact (text to LLM and options as artifact)
    return content or "no flights found", options




    
