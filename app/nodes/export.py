

import os
from pathlib import Path

from langchain.messages import AIMessage
from app.tools.excel import export_filename, write_itinerary_xlsx
from helper import logger

from app.state import Itinerary, TripSpec, TripState
from app.tools.present import plan_summary

EXPORT_DIR = Path(os.getenv("EXPORT_DIR", "exports"))

def export_itinerary(state: TripState):
    spec: TripSpec = state["spec"]
    it: Itinerary = state["itinerary"]
    summary = plan_summary(spec, it, state.get("budget_ok", False))
    alternatives = {k: state.get(k) or [] for k in ("transport", "lodging", "activities")}
    try:
        path = write_itinerary_xlsx(spec, it, alternatives, EXPORT_DIR / export_filename(spec))
    except OSError as e:
        logger.error(f"Excel export failed: {e!r}")
        return {"export_path": None,
                "messages": [AIMessage(summary + "\n\nI couldn't save the spreadsheet: " + str(e))]}
    logger.info(f"Saved itinerary to {path}")
    return {"export_path": str(path),
            "messages": [AIMessage(summary + f"\n\nI saved the full itinerary to {path}.")]}