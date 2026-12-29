from typing import Annotated, Literal, TypedDict
from langgraph.graph import add_messages
from pydantic import BaseModel, Field, model_validator
from langchain_core.messages import BaseMessage
from datetime import date, datetime

# ─────────────────────────────────────────────────────────────── intake

class DraftTripSpec(BaseModel):
    """What the LLM extracts. Everything optional so it never has to invent values."""
    origin: str | None = Field(None, description="Departure city, e.g. 'Toronto'")
    destination: str | None = Field(None, description="Destination city or region")
    start_date: date | None = Field(None, description="ISO date; resolve relative dates using today's date")
    end_date: date | None = Field(None, description="ISO date; If the user gives a duration, compute it from start_date")
    travelers: int = Field(1, description="Number of travelers; default 1 if not mentioned")
    budget: float | None = Field(None, description="TOTAL trip budget, not per night or per person")
    currency: str = Field("USD", description="Currency of the budget. Use the one the user names or "
                                             "clearly implies (e.g. CAD for a Canadian user writing '$'); default USD")
    interests: list[str] = []
    notes: str = Field("", description="Other preferences: hotel style, flight times, pace, constraints, "
                                         "and transport wishes (owns a car, wants a road trip, avoids flying)")

class TripSpec(DraftTripSpec):
    """The validated spec stored in state. Required fields are no longer optional."""
    origin: str
    destination: str
    start_date: date
    end_date: date
    budget: float

    @model_validator(mode="after")
    def check(self):
        if self.end_date <= self.start_date:
            raise ValueError("end_date must be after start_date")
        if self.start_date < date.today():
            raise ValueError(f"start_date {self.start_date} is in the past")
        if self.budget <= 0:
            raise ValueError("budget must be positive")
        return self

class IntakeState(TypedDict):
    """Keys the intake subgraph reads and writes. A subset of TripState."""
    messages: Annotated[list[BaseMessage], add_messages]
    spec: TripSpec | None
    clarify_rounds: int
    missing_spec: list[str]

# ─────────────────────────────────────────────────────────────── research

class FlightDetails(BaseModel):
    type: Literal["flight"] = "flight"
    airline: str
    flight_numbers: list[str] = []
    depart_at: datetime                         # local time at the departure airport
    arrive_at: datetime                         # local time at the arrival airport
    return_depart_at: datetime | None = None    # needs a 2nd SerpApi call with departure_token
    return_arrive_at: datetime | None = None
    stops: int
    duration_minutes: int | None = None
    cabin: str = "economy"

class DriveDetails(BaseModel):
    type: Literal["drive"] = "drive"
    distance_km: float                          # one way
    duration_minutes: int                       # one way, typical traffic
    route_via: str | None = None
    cars: int = 1
    own_car: bool = True                        # False → price includes a rental estimate
    has_tolls: bool = False

class TransitDetails(BaseModel):
    type: Literal["transit"] = "transit"
    operators: list[str] = []                   # e.g. ["FlixBus"], ["VIA Rail"]
    depart_time: str | None = None              # local time as Google shows it, e.g. "8:15 AM"
    arrive_time: str | None = None
    duration_minutes: int                       # one way
    transfers: int = 0
    fare_per_person_one_way: float | None = None
    fare_currency: str | None = None

class LodgingDetails(BaseModel):
    type: Literal["lodging"] = "lodging"
    name: str
    address: str | None = None
    check_in: date
    check_out: date
    nightly_rate: float | None = None
    hotel_class: int | None = None
    room_type: str | None = None
    free_cancellation: bool | None = None

class ActivityDetails(BaseModel):
    type: Literal["activity"] = "activity"
    vendor: str | None = None
    on_date: date | None = None                 # not "date": a field named like its type breaks pydantic
    time_slot: str | None = None
    duration_hours: float | None = None
    duration_text: str | None = None            # as the page states it, e.g. "4 hours", "full day"
    description: str | None = None              # one sentence: what it is, what's included


class Option(BaseModel):
    """One bookable item. Built by the tools from raw search data, never typed by the LLM."""
    id: str                                     # stable ref, e.g. "flight-3f9a2c"; used by approval
    kind: Literal["transport", "lodging", "activity"]
    title: str
    price: float                                # TOTAL for all travelers, in `currency`
    currency: str
    price_is_estimate: bool = False             # computed (driving) or LLM-estimated (fare unknown)
    quoted_at: datetime                         # lets the browser agent detect price drift
    url: str                                    # human-facing info page
    booking_url: str | None = None              # deep link to the provider page, if known
    provider: str                               # "google_flights", "google_maps", "google_hotels", "tavily"
    provider_ref: dict = Field(default_factory=dict)    # raw tokens: booking_token, property_token, ...
    search_params: dict = Field(default_factory=dict)   # exact query, to re-run on the site
    details: (FlightDetails | DriveDetails | TransitDetails | LodgingDetails | ActivityDetails | None) = Field(
        None, discriminator="type")
    rating: float | None = None
    notes: str = ""

class Pick(BaseModel):
    ref: str = Field(description="The ref of a tool result, e.g. 'flight-3f9a2c'. Copy it exactly")
    notes: str = Field(description="Why you picked this option and its trade-offs")
    title: str | None = Field(None, description="Activities only: the specific activity's name, "
                                                "if the page covers several things")
    est_price: float | None = Field(None, description="Only for results with no usable price (activities, "
                                                      "'fare unknown', or a fare in another currency): "
                                                      "estimated TOTAL for all travelers in the trip "
                                                      "currency; 0 if free")

class ResearchResult(BaseModel):
    """Final answer of a research subagent: refs and reasoning only, never retyped data."""
    picks: list[Pick] = Field(description="2-5 picks, best first. Empty only if the searches found nothing usable")
    summary: str = Field(description="One or two sentences comparing the picks")

# ─────────────────────────────────────────────────────────────── booking (reserved)

class TravelerProfile(BaseModel):
    """PII. Ask for it just before booking, never in intake, and never log it."""
    full_name: str
    date_of_birth: date | None = None
    email: str | None = None
    phone: str | None = None
    passport_number: str | None = None
    passport_expiry: date | None = None

class BookingHandoff(BaseModel):
    option_id: str
    status: Literal["pending", "at_checkout", "price_changed", "unavailable", "failed"]
    checkout_url: str | None = None
    observed_price: float | None = None         # compared against Option.price / quoted_at
    screenshot_path: str | None = None
    error: str | None = None

# ─────────────────────────────────────────────────────────────── parent graph

class TripState(TypedDict):
    # intake
    messages: Annotated[list[BaseMessage], add_messages]
    spec: TripSpec | None
    clarify_rounds: int
    missing_spec: list[str]
    # research: one key per subagent, so the parallel writes never collide
    transport: list[Option]                     # flights, drives, buses/trains
    lodging: list[Option]
    activities: list[Option]
    # planning
    itinerary: dict | None
    budget_ok: bool
    revisions: int
    user_feedback: list[str]                     # the user's change requests, oldest first
    research_feedback: dict[str, str] | None    # {domain: what to change}; None = research everything
    export_path: str | None
    approval: dict | None
    # booking: reserved, filled in later phases
    selections: dict[str, list[str]] | None     # {"transport": ["flight-3f9a2c"], ...}, set at approval
    travelers_info: list[TravelerProfile] | None  # PII: strip or encrypt before using SqliteSaver
    bookings: list[BookingHandoff]

# ─────────────────────────────────────────────────────────────── itinerary

class ItineraryItem(BaseModel):
    time: str = ""                              # "14:30" (24h); empty if the planner gave no valid time
    title: str
    option_id: str | None = None                # the research Option this uses; None for suggestions
    suggestion: bool = False                    # True = planner's idea, not researched: no price, no link
    note: str = ""


class DayPlan(BaseModel):
    day: int                                    # 1-based
    date: date
    title: str
    items: list[ItineraryItem] = []


class Itinerary(BaseModel):
    """The options the plan uses, plus the timed day-by-day schedule written by the planner."""
    transport: Option | None = None
    lodging: Option | None = None
    activities: list[Option] = []
    days: list[DayPlan] = []                    # empty if the planner failed (fallback choice only)
    currency: str
    budget: float
    reasoning: str = ""                         # the planner's explanation of its choices

    def chosen(self) -> list[Option]:
        return [o for o in (self.transport, self.lodging, *self.activities) if o is not None]

    def total(self) -> float:
        return round(sum(o.price for o in self.chosen()), 2)

    def remaining(self) -> float:
        return round(self.budget - self.total(), 2)