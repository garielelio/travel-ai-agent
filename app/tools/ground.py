from datetime import datetime, timezone
import math
import time

from langchain_core.tools import tool
from pydantic import BaseModel, Field, model_validator

from app.state import DriveDetails, Option, TransitDetails
from app.tools.serpapi import serpapi_search
from helper import fmt_minutes, new_ref, logger

SEATS_PER_CAR = 5

# Very rough cost for driving and rental
FUEL_L_PER_100KM = 8.5
FUEL_PRICE_PER_L = {"CAD": 1.55, "USD": 1.00, "EUR": 1.75, "GBP": 1.45, "AUD": 1.95}
RENTAL_PER_DAY = {"CAD": 75, "USD": 55, "EUR": 50, "GBP": 45, "AUD": 70}

MAX_TRANSIT = 3

class GroundRoutesInput(BaseModel):
    origin: str = Field(description="Starting city or address, e.g. 'Toronto, ON'")
    destination: str = Field(description="Destination city or address, e.g. 'Montreal, QC'")
    depart_date: str = Field(description="Outbound travel date. The format is YYYY-MM-DD")
    return_date: str = Field(description="Return travel date. The format is YYYY-MM-DD")
    travelers: int = Field(default=1, ge=1, description="Number of travelers")
    currency: str = Field("USD", min_length=3, max_length=3, description="Trip currency code, e.g. CAD")
    own_car: bool = Field(True, description="False if the travelers have no car and would rent one")

    @model_validator(mode="after")
    def check(self):
        if self.return_date <= self.depart_date:
            raise ValueError("return_date must be after depart_date")
        self.currency = self.currency.upper()
        return self

def drive_to_option(d: dict, base: dict, page: str, travelers: int, currency: str, own_car: bool, days: int, quoted_at: datetime) -> Option:
    km = d["distance"] / 1000
    minutes = round(d["duration"] / 60)
    cars = math.ceil(travelers / SEATS_PER_CAR)
    fuel_price = FUEL_PRICE_PER_L.get(currency, FUEL_PRICE_PER_L["USD"])
    price = 2 * km * FUEL_L_PER_100KM / 100 * fuel_price * cars

    if not own_car:
        price += RENTAL_PER_DAY.get(currency, RENTAL_PER_DAY["USD"]) * days * cars

    via = d.get("via")

    return Option(
        id=new_ref("drive"),
        kind="transport",
        title=f"Drive{' via ' + via if via else ''} ({km:.0f} km, {fmt_minutes(minutes)} each way)",
        price=round(price, 2),
        currency=currency,
        price_is_estimate=True,
        quoted_at=quoted_at,
        url=page,
        provider="google_maps",
        search_params={**base, "travel_mode": "0"},
        details=DriveDetails(
            distance_km=round(km, 1), duration_minutes=minutes, route_via=via,
            cars=cars, own_car=own_car,
            has_tolls=any("toll" in e.lower() for e in d.get("extensions", [])),
        ),
    )

def transit_to_option(d: dict, base: dict, page: str, travelers: int, currency: str, quoted_at: datetime) -> Option:
    legs = [t for t in d.get("trips", []) if t.get("travel_mode") == "Transit"]
    operators = list(dict.fromkeys(t["service_run_by"]["name"] for t in legs if (t.get("service_run_by") or {}).get("name")))
    links = [t["service_run_by"]["link"] for t in legs if (t.get("service_run_by") or {}).get("link")]
    fare, fare_cur = d.get("cost"), d.get("currency")
    known = fare is not None and (fare_cur or "").upper() == currency

    return Option(
        id=new_ref("transit"),
        kind="transport",
        title=f"{' + '.join(operators) or 'Public transit'} ({fmt_minutes(round(d['duration'] / 60))} each way)",
        # Google's fare is one way, per adult round trip for everyone. 0 = unknown; the agent estimates it.
        price=round(fare * travelers * 2, 2) if known else 0.0,
        currency=currency,
        price_is_estimate=not known,
        quoted_at=quoted_at,
        url=page,
        booking_url=links[0] if links else None,
        provider="google_maps",
        search_params={**base, "travel_mode": "3"},
        details=TransitDetails(
            operators=operators, depart_time=d.get("start_time"), arrive_time=d.get("end_time"),
            duration_minutes=round(d["duration"] / 60), transfers=max(0, len(legs) - 1),
            fare_per_person_one_way=fare,
            fare_currency=fare_cur,
        ),
    )

def build_drive_content(o: Option) -> str:
    d = o.details
    extra = (" + rental" if not d.own_car else "") + (", has tolls" if d.has_tolls else "")
    return (f"ref={o.id} | {o.title} | ≈{o.price:.0f} {o.currency} round trip "
            f"(fuel for {d.cars} car{'s' if d.cars > 1 else ''}{extra})")

def build_transit_content(o: Option) -> str:
    d = o.details
    if not o.price_is_estimate:
        price = f"{o.price:.0f} {o.currency} round trip, all travelers"
    elif d.fare_per_person_one_way is not None:
        price = f"fare {d.fare_per_person_one_way} {d.fare_currency} one way per person (convert it)"
    else:
        price = "fare unknown"
    times = f"{d.depart_time} → {d.arrive_time}, " if d.depart_time else ""
    return f"ref={o.id} | {o.title} | {times}{d.transfers} transfer(s) | {price}"

@tool(
    args_schema=GroundRoutesInput,
    response_format="content_and_artifact"
)
def search_ground_routes(origin: str, destination: str, depart_date: str, return_date: str, travelers: int = 1, currency: str = "USD", own_car: bool = True) -> Option:
    """Check driving and public transit (intercity bus/train) between two places.

    Call this FIRST: the driving time tells you how far apart the places are.
    If there's no driving route (e.g. an ocean in between), the result says so.
    Driving price = estimated round-trip fuel per car (+ rental if own_car is false).
    Transit price = round-trip fare for all travelers when Google lists one, else 'fare unknown'.
    """

    base = {"engine": "google_maps_directions", "start_addr": origin, "end_addr": destination,
            "hl": "en", "distance_unit": "0"}

    days = (return_date - depart_date).days
    depart_ts = int(datetime.combine(depart_date, time(12), timezone.utc).timestamp())

    quoted_at = datetime.now(timezone.utc)
    options, lines = [], []

    try:
        data = serpapi_search({**base, "travel_mode": "0"})
        page = data.get("search_metadata", {}).get("google_maps_directions_url", "https://www.google.com/maps")

        drives = [d for d in data.get("directions", []) if d.get("travel_mode") == "Driving"]
        if not drives:
            raise RuntimeError("no driving route")

        opt = drive_to_option(drives[0], base, page, travelers, currency, own_car, days, quoted_at)
        options.append(opt)
        lines.append(build_drive_content(opt))
    except Exception as e:
        lines.append(f"driving: no route ({e})")


    try:
        data = serpapi_search({**base, "travel_mode": "3", "time": f"depart_at:{depart_ts}"})
        page = data.get("search_metadata", {}).get("google_maps_directions_url", "https://www.google.com/maps")
        found = 0

        for d in data.get("directions", []):
            if d.get("travel_mode") != "Transit" or found == MAX_TRANSIT:
                continue
            try:
                opt = transit_to_option(d, base, page, travelers, currency, quoted_at)
            except (KeyError, TypeError, ValueError) as e:
                logger.warning(f"skipping malformed transit result: {e!r}")
                continue
            options.append(opt)
            lines.append(build_transit_content(opt))
            found += 1

            if not found:
                lines.append("transit: no routes found")

    except Exception as e:
        lines.append(f"transit: no routes ({e})")

    return "\n".join(lines), options
