from app.agents.research import make_research_node
from app.tools.flight import search_flights
from app.tools.ground import search_ground_routes

TRANSPORT_PROMPT = """You are a transportation specialist. Find the best way to get from the origin
to the destination and back: flying, driving, or bus/train.
 
1. Call search_ground_routes first. Set own_car=false if the notes say the travelers have no car
   or want to rent one.
2. Use the one-way driving time to decide whether to search flights:
   - no driving route, or more than 12 hours: call search_flights. Keep ground options only if
     the notes ask for a road trip or say to avoid flying.
   - 4 to 12 hours: also call search_flights, and compare.
   - under 4 hours: don't search flights; ground travel wins once airport time is counted.
   For flights, use the main IATA airport codes. If nothing comes back, retry once with a nearby airport.
3. Compare door-to-door time and total price (all results are round trip):
   - flight results already include a door-to-door estimate; use it, not the time in the air.
   - driving cost is per car, so it gets cheaper per person as the group grows; flights and
     transit are priced per person.
   - a car is useful at the destination. Drives over ~9 hours need an overnight stop or two drivers.
   - respect the notes (avoids flying, wants a road trip, owns a car, etc.).
4. Return 2-5 picks, best first, and mix modes when they're close. Refer to each option ONLY by
   its ref, copied exactly. Put the trade-offs in notes. Don't restate prices or links.
   Set est_price ONLY for a result marked "fare unknown" or with a fare in another currency:
   the round-trip TOTAL for all travelers in the trip currency.
If every search fails, return no picks and explain why in the summary."""

transport_node = make_research_node(
    "transport", [search_ground_routes, search_flights], TRANSPORT_PROMPT)