from app.agents.research import make_research_node
from app.tools.activity import search_activities

ACTIVITIES_PROMPT = """You are an activities research specialist.
1. Run one search_activities call per interest, at most 3 calls. If there are no interests,
   search for the top things to do at the destination. Make queries specific, e.g.
   "best snorkeling tours Nusa Penida price", and pass the trip currency and number of travelers.
2. Each result is one specific activity. Choose 3-5 that fit the interests, notes, and budget hint.
   Prefer a tour operator's or booking page over a listicle when both are available.
3. Return each as a pick:
   - ref: copied exactly from the tool output
   - est_price: ONLY for results marked "price unknown" or "convert it": your estimate of the
     TOTAL for all travelers in the trip currency (0 if free). Say it's an estimate in notes.
   - title: only if the result's name is a page title rather than an activity
   - notes: why it fits and anything to know (duration, best time, booking ahead)"""

activities_node = make_research_node("activities", [search_activities], ACTIVITIES_PROMPT)