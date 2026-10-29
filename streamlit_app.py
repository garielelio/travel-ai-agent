"""Streamlit UI for the travel agent. The graph runs inside this process: no separate backend.

    streamlit run streamlit_app.py          # opens http://localhost:8501

Streamlit reruns this whole script on every click. Two things make that work with an async graph:
  - One event loop runs in a background thread for the app's whole life. Runs are submitted to it,
    so the browser-use connection behind the booking handoff isn't closed between clicks.
  - A run reports progress through a queue kept in session state. If the page reruns while the
    agent is working, the new script run picks up the same queue and carries on.
Each chat is one LangGraph thread; "New trip" starts another. Threads live in memory.
"""
import asyncio
import queue
import threading
import traceback
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command

from app.graph import build_graph
from ui.format import STEP_LABELS, plan_markdown

XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

st.set_page_config(page_title="Trip planner", page_icon="🧳")


# State models the checkpointer may store. LangGraph warns about unlisted types today and will
# refuse to load them in a future version, so list every model kept in TripState here.
CHECKPOINT_TYPES = [("app.state", name) for name in (
    "DraftTripSpec", "TripSpec", "Option", "FlightDetails", "DriveDetails", "TransitDetails",
    "LodgingDetails", "ActivityDetails", "Itinerary", "DayPlan", "ItineraryItem",
    "BookingHandoff", "TravelerProfile")]


@st.cache_resource
def get_graph():
    saver = InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))
    return build_graph(saver)                    # one graph for the app; each chat is its own thread


@st.cache_resource
def get_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, name="graph-loop", daemon=True).start()
    return loop


ss = st.session_state


def new_trip():
    ss.thread_id = uuid4().hex
    ss.chat = []                 # [{"role": "user" | "assistant", "content": markdown}]
    ss.waiting_for = None        # "approval" while a plan is waiting for review
    ss.export_path = None
    ss.pending = None            # the run in progress, if any


if "thread_id" not in ss:
    new_trip()


def config() -> dict:
    return {"configurable": {"thread_id": ss.thread_id}}


# ─────────────────────────────────────────────── running the graph

def start_run(inp) -> None:
    """Submit a run to the background loop. Its progress arrives through a queue."""
    graph, cfg, events = get_graph(), config(), queue.Queue()

    async def go():
        try:
            events.put(("before", len((await graph.aget_state(cfg)).values.get("messages", []))))
            async for chunk in graph.astream(inp, cfg, stream_mode="updates"):
                for node, update in chunk.items():
                    events.put(("interrupt", update[0].value) if node == "__interrupt__" else ("step", node))
            events.put(("done", None))
        except Exception as e:                    # shown in the chat; full trace in the terminal
            traceback.print_exc()
            events.put(("error", f"{type(e).__name__}: {e}"))

    asyncio.run_coroutine_threadsafe(go(), get_loop())
    ss.pending = {"events": events, "steps": [], "interrupt": None, "before": 0}


def send(text: str, shown: str | None = None) -> None:
    """Show the user's message and start or resume the graph with it."""
    ss.chat.append({"role": "user", "content": shown or text})
    ss.waiting_for = None
    paused = bool(get_graph().get_state(config()).next)       # waiting at a question or a review
    start_run(Command(resume=text) if paused else {"messages": [HumanMessage(text)]})
    st.rerun()


def follow_run() -> None:
    """Show progress until the run pauses or ends, then add the result to the chat."""
    p = ss.pending
    with st.chat_message("assistant"):
        with st.status("Working on your trip…", expanded=True) as status:
            for label in p["steps"]:                          # steps seen before a page rerun
                st.write(f"✓ {label}")
            while True:
                kind, value = p["events"].get()
                if kind == "before":
                    p["before"] = value
                elif kind == "step" and STEP_LABELS.get(value):
                    p["steps"].append(STEP_LABELS[value])
                    st.write(f"✓ {STEP_LABELS[value]}")
                elif kind == "interrupt":
                    p["interrupt"] = value
                elif kind == "error":
                    ss.pending = None
                    ss.chat.append({"role": "assistant", "content": f"Something went wrong: {value}"})
                    return
                elif kind == "done":
                    break
            status.update(label="Done", state="complete", expanded=False)
    show_result(get_graph().get_state(config()).values, p["interrupt"], p["before"])
    ss.pending = None


def show_result(values: dict, interrupt: dict | None, before: int) -> None:
    say = lambda text: ss.chat.append({"role": "assistant", "content": text})
    plain = lambda text: text.replace("\n", "  \n")   # keep line breaks in the graph's plain-text messages
    if interrupt and interrupt.get("type") == "approval":
        say(plan_markdown(values["spec"], values["itinerary"], values.get("budget_ok", False))
            + "\n\nApprove it, cancel, or type what you'd like to change.")
        ss.waiting_for = "approval"
        return
    if interrupt:                                             # a clarifying question from intake
        say(plain(interrupt["question"]))
        return
    # The run finished: show what the graph said (export summary, booking results, or a stop).
    path = values.get("export_path")
    for m in values.get("messages", [])[before:]:
        if isinstance(m, AIMessage) and m.text:
            text = m.text.replace(f"I saved the full itinerary to {path}.", "Download the spreadsheet below.") \
                if path else m.text
            say(plain(text))
    ss.export_path = path


# ─────────────────────────────────────────────── page

with st.sidebar:
    st.button("New trip", on_click=new_trip, disabled=ss.pending is not None, width="stretch")
    st.caption("You review the plan before anything is saved or booked. Bookings stop at checkout.")

st.title("Trip planner")
if not ss.chat:
    st.write("Tell me where you're going, when, who's coming, and your total budget. For example: "
             "*Toronto to Lisbon, December 7 to 12, two of us, 4,000 CAD. We love food and history.*")

for entry in ss.chat:
    with st.chat_message(entry["role"]):
        st.markdown(entry["content"])

# Rendered early so it's disabled while the agent works (Streamlit pins it to the bottom anyway).
prompt = st.chat_input("Describe a change, or use the buttons above" if ss.waiting_for == "approval"
                       else "Where are you going?", disabled=ss.pending is not None)

if ss.pending is not None:
    if prompt:
        st.toast("Still working on the last step. Send that again when it's done.")
    follow_run()
    st.rerun()

if ss.waiting_for == "approval":
    approve, cancel, _ = st.columns([1, 1, 2])
    if approve.button("Approve plan", type="primary", width="stretch"):
        send("approve", shown="Approve plan")
    if cancel.button("Cancel trip", width="stretch"):
        send("cancel", shown="Cancel trip")

if ss.export_path and Path(ss.export_path).exists():
    with st.chat_message("assistant"):
        st.download_button("Download spreadsheet", Path(ss.export_path).read_bytes(),
                           file_name=Path(ss.export_path).name, mime=XLSX)

if prompt:
    send(prompt)