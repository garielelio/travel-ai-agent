
from dotenv import load_dotenv

from helper import logger
load_dotenv()

from datetime import date

from langchain.messages import SystemMessage
# from langchain_ollama import ChatOllama
from langchain_anthropic import ChatAnthropic
from pydantic import ValidationError
from app.state import DraftTripSpec, TripSpec, TripState
from constants import HAIKU


PLANNER_PROMPT = """You extract trip details from a conversation. Today is {today}.
Resolve relative dates ("next weekend", "mid-March") to exact ISO dates.
Only fill a field if the user stated it or it is clearly implied. Leave it null otherwise.
If later messages change a detail, the latest message wins."""

REQUIRED = ["origin", "destination", "start_date", "end_date", "budget"]

llm = ChatAnthropic(model=HAIKU)

structured_llm = llm.with_structured_output(DraftTripSpec)

# This is the node that will extract the user input and fill it into the TripSpec
def extract(state: TripState):
    logger.info("Starting Extract Node...")
    draft = structured_llm.invoke([
        SystemMessage(PLANNER_PROMPT.format(today=date.today().isoformat())),
        *state["messages"]
    ])

    logger.info(f"Draft: {draft}")

    missing_info = [f for f in REQUIRED if getattr(draft, f) is None]

    logger.info(f"Missing Info: {missing_info}")

    if missing_info:
        return {
            "missing_spec": missing_info,
            "spec": None
        }
    try:
        return {"spec": TripSpec(**draft.model_dump()), "missing_spec": [], "clarify_rounds": 0}
    except ValidationError as e:
        return {"missing_spec": [f"fix: {err['msg'].removeprefix('Value error, ')}" for err in e.errors()], "spec": None}

