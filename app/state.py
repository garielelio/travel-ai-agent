from typing import Annotated, Literal, TypedDict
from langgraph.graph import add_messages
from pydantic import BaseModel, Field, model_validator
from langchain_core.messages import BaseMessage
from datetime import date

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
    notes: str = Field("", description="Other preferences: hotel style, flight times, pace, constraints")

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

class Option(BaseModel):
    kind: Literal["flight", "lodging", "activity"]
    title: str
    price: float
    url: str
    notes: str = ""

class TripState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    spec: TripSpec | None
    clarify_rounds: int
    missing_spec: list[str]
    flights: list[Option]
    lodging: list[Option]
    activities: list[Option]
    itinerary: dict | None
    budget_ok: bool
    revisions: int
    approval: dict | None
