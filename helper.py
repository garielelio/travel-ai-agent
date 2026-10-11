import os
import logging
import secrets
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)

def new_ref(prefix: str) -> str:
    return f"{prefix}-{secrets.token_urlsafe(6)}"


def fmt_minutes(minutes: int | None) -> str:
    if not minutes:
        return "?"
    return f"{minutes // 60}h {minutes % 60:02d}m"

