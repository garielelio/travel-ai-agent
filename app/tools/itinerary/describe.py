from app.state import Option


def describe_option(o: Option) -> str:
    """One readable line of an option's details, for prompts and the spreadsheet."""
    d = o.details
    if d is None:
        return ""
    if d.type == "flight":
        stops = "nonstop" if d.stops == 0 else f"{d.stops} stop(s)"
        hours = f", {d.duration_minutes // 60}h {d.duration_minutes % 60:02d}m" if d.duration_minutes else ""
        return f"Departs {d.depart_at:%b %d %H:%M}, arrives {d.arrive_at:%b %d %H:%M}, {stops}{hours}"
    if d.type == "drive":
        return (f"{d.distance_km:.0f} km each way, {d.duration_minutes // 60}h {d.duration_minutes % 60:02d}m, "
                f"{d.cars} car(s), {'own car' if d.own_car else 'rental'}{', tolls' if d.has_tolls else ''}")
    if d.type == "transit":
        ops = ", ".join(d.operators) or "public transit"
        return f"{ops}, {d.duration_minutes // 60}h {d.duration_minutes % 60:02d}m each way, {d.transfers} transfer(s)"
    if d.type == "lodging":
        nightly = f"{d.nightly_rate:.0f}/night" if d.nightly_rate else ""
        stars = f"{d.hotel_class}-star" if d.hotel_class else ""
        return ", ".join(x for x in (nightly, stars) if x)
    if d.type == "activity":
        return ", ".join(x for x in (d.duration_text, d.description) if x)
    return ""