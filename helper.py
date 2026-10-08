import os

from dotenv import load_dotenv
load_dotenv()

def log(s: str):
    if os.getenv("LOGGING", "").lower() == "true":
        print(s)