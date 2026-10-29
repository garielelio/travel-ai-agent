from dotenv import load_dotenv

from helper import logger
load_dotenv()

from langchain.messages import AIMessage, HumanMessage, SystemMessage
# from langchain_ollama import ChatOllama
from langchain_anthropic import ChatAnthropic
from langgraph.types import interrupt

from app.state import TripState
from constants import HAIKU


# question_llm = ChatOllama(model=MODEL)

question_llm = ChatAnthropic(model=HAIKU)


def compose_question(state: TripState):
    items = "\n".join(f"- {m}" for m in state["missing_spec"])
    response = question_llm.invoke([
        SystemMessage(content=f"""You are a travel planning assistant.
Before planning the trip, you need the user to resolve these items:
{items}

Items starting with "fix:" are problems with details the user already gave.
Briefly say what's wrong, then ask for the corrected value.
Other items are field names for details the user hasn't given yet. Ask for them in plain language.

Combine everything into one short, friendly message.
Don't ask about anything else, and don't suggest values."""),
        *state["messages"],
    ])
    return {
        "messages": [AIMessage(content=response.text)],
        "clarify_rounds": state.get("clarify_rounds", 0) + 1,
    }

def wait_user_response(state: TripState):
    logger.info("Waiting for user response...")
    question = state["messages"][-1].text
    answer = interrupt({"type": "clarify", "question": question})
    return {"messages": [HumanMessage(content=answer)]}