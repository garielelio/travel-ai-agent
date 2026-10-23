
from pathlib import Path
import re

from openpyxl import Workbook
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from app.tools.itinerary.describe import describe_option as option_details

from app.state import Itinerary, Option, TripSpec

FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="1F4E78")
SECTION_FILL = PatternFill("solid", start_color="DDEBF7")
INPUT_FONT_COLOR = "0000FF"          # blue = a value the user can change
THIN = Side(style="thin", color="BFBFBF")
CATEGORY = {"transport": "Transport", "lodging": "Lodging", "activity": "Activity"}

def _money(currency: str) -> str:
    return '#,##0;(#,##0);"-"'   # zero shows as "-"; the currency is named in the header

def _font(**kw) -> Font:
    return Font(name=FONT, size=kw.pop("size", 10), **kw)

def _header(ws, row: int, labels: list[str]) -> None:
    for col, label in enumerate(labels, 1):
        c = ws.cell(row=row, column=col, value=label)
        c.font = _font(bold=True, color="FFFFFF")
        c.fill = HEADER_FILL
        c.alignment = Alignment(vertical="center", wrap_text=True)

def _link(cell, url: str | None) -> None:
    if url:
        cell.value = "Open link"
        cell.hyperlink = url
        cell.font = _font(color="0563C1", underline="single")

def _widths(ws, widths: list[int]) -> None:
    for i, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(i)].width = w
 
 
def _price_type(o: Option) -> str:
    return "Estimate" if o.price_is_estimate else "Quoted"

# ─────────────────────────────────────────────── sheets

def _summary_sheet(wb: Workbook, spec: TripSpec, it: Itinerary) -> None:
    ws = wb.active
    ws.title = "Summary"
    cur = spec.currency
    nights = (spec.end_date - spec.start_date).days
 
    ws["A1"] = f"{spec.origin} → {spec.destination}"
    ws["A1"].font = _font(size=14, bold=True)
    ws["A2"] = f"{spec.start_date:%a %b %d, %Y} – {spec.end_date:%a %b %d, %Y} · {nights} nights"
    ws["A2"].font = _font(color="595959")
 
    # Inputs the user can change; formulas below refer to these cells.
    ws["A4"], ws["B4"] = "Budget", spec.budget
    ws["A5"], ws["B5"] = "Travelers", spec.travelers
    ws["A6"], ws["B6"] = "Days", nights + 1
    for r in (4, 5, 6):
        ws.cell(r, 1).font = _font(bold=True)
        ws.cell(r, 2).font = _font(color=INPUT_FONT_COLOR)
    ws["B4"].number_format = _money(cur)
    ws["C4"] = f"{cur}. Blue cells are inputs: change them and the totals update."
    ws["C4"].font = _font(italic=True, color="595959")
 
    start = 8
    _header(ws, start, ["Category", "Item", f"Price ({cur})", "Price type", "Details", "Link"])
    row = start + 1
    for o in it.chosen():
        ws.cell(row, 1, CATEGORY[o.kind])
        ws.cell(row, 2, o.title)
        price = ws.cell(row, 3, o.price)
        price.number_format = _money(cur)
        price.font = _font(color=INPUT_FONT_COLOR)
        ws.cell(row, 4, _price_type(o))
        ws.cell(row, 5, option_details(o))
        _link(ws.cell(row, 6), o.booking_url or o.url)
        row += 1
    last = row - 1
    first = start + 1
 
    row += 1
    total_row, remaining_row = row, row + 1
    rows = [
        ("Total", f"=SUM(C{first}:C{last})" if last >= first else 0),
        ("Remaining budget", f"=B4-C{total_row}"),
        ("Remaining per person per day", f'=IF(AND(B5>0,B6>0),C{remaining_row}/B5/B6,0)'),
        ("Status", f'=IF(C{remaining_row}>=0,"Within budget","Over budget")'),
    ]
    for label, formula in rows:
        ws.cell(row, 2, label).font = _font(bold=True)
        c = ws.cell(row, 3, formula)
        c.font = _font(bold=True)
        if label != "Status":
            c.number_format = _money(cur)
        for col in range(1, 7):
            ws.cell(row, col).fill = SECTION_FILL
        row += 1
 
    red, green = _font(bold=True, color="C00000"), _font(bold=True, color="00803C")
    ws.conditional_formatting.add(f"C{remaining_row}",
                                  CellIsRule(operator="lessThan", formula=["0"], font=red))
    ws.conditional_formatting.add(f"C{remaining_row}",
                                  CellIsRule(operator="greaterThanOrEqual", formula=["0"], font=green))
 
    row += 1
    notes = [
        "Remaining budget is what's left for meals, local transport, and extras.",
        "Quoted prices come from the search provider at the time below and can change before you book.",
        "Estimates: driving = fuel at a fixed rate per litre (plus rental if chosen); "
        "activity prices are read from web pages or estimated.",
        "Day by day: grey rows are suggestions (meals, walks, rest). They weren't researched and "
        "aren't in the budget; times between places are estimates.",
    ]
    if it.reasoning:
        notes.insert(0, f"Why this plan: {it.reasoning}")
    quoted = min((o.quoted_at for o in it.chosen()), default=None)
    if quoted:
        notes.append(f"Prices checked: {quoted:%Y-%m-%d %H:%M} UTC.")
    for n in notes:
        ws.cell(row, 1, n).font = _font(italic=True, color="595959")
        row += 1
 
    _widths(ws, [14, 46, 14, 12, 60, 12])
    ws.freeze_panes = ws.cell(start + 1, 1)

def _days_sheet(wb: Workbook, spec: TripSpec, it: Itinerary) -> None:
    ws = wb.create_sheet("Day by day")
    _header(ws, 1, ["Day", "Date", "Time", "Plan", "Type", "Notes", "Link"])
    by_id = {o.id: o for o in it.chosen()}
    grey = _font(italic=True, color="7F7F7F")
    row = 2
    for day in it.days:
        ws.cell(row, 1, f"Day {day.day}").font = _font(bold=True)
        ws.cell(row, 2, day.date).number_format = "ddd mmm d"
        ws.cell(row, 2).font = _font(bold=True)
        ws.cell(row, 4, day.title).font = _font(bold=True)
        for col in range(1, 8):
            ws.cell(row, col).fill = SECTION_FILL
        row += 1
        for item in day.items:
            ws.cell(row, 3, item.time)
            ws.cell(row, 4, item.title)
            ws.cell(row, 5, "Suggestion" if item.suggestion else "From research")
            ws.cell(row, 6, item.note).alignment = Alignment(wrap_text=True, vertical="top")
            opt = by_id.get(item.option_id)
            if opt is not None:
                _link(ws.cell(row, 7), opt.booking_url or opt.url)
            if item.suggestion:                  # not researched, not priced, not in the budget
                for col in (3, 4, 5):
                    ws.cell(row, col).font = grey
            row += 1
    if not it.days:
        ws.cell(row, 4, "No schedule this time: see the Summary sheet for the chosen options.").font = grey
    _widths(ws, [8, 12, 7, 48, 14, 60, 12])
    ws.freeze_panes = "A2"

def _options_sheet(wb: Workbook, spec: TripSpec, it: Itinerary, alternatives: dict[str, list[Option]]) -> None:
    ws = wb.create_sheet("All options")
    _header(ws, 1, ["Category", "Rank", "In plan", "Item", f"Price ({spec.currency})",
                    "Price type", "Rating", "Details", "Why it was picked", "Link"])
    chosen = {o.id for o in it.chosen()}
    row = 2
    for key, options in alternatives.items():
        for rank, o in enumerate(options, 1):
            ws.cell(row, 1, CATEGORY.get(o.kind, key))
            ws.cell(row, 2, rank)
            ws.cell(row, 3, "Yes" if o.id in chosen else "")
            ws.cell(row, 4, o.title)
            ws.cell(row, 5, o.price).number_format = _money(spec.currency)
            ws.cell(row, 6, _price_type(o))
            ws.cell(row, 7, o.rating)
            ws.cell(row, 8, option_details(o))
            ws.cell(row, 9, o.notes).alignment = Alignment(wrap_text=True, vertical="top")
            _link(ws.cell(row, 10), o.booking_url or o.url)
            if o.id in chosen:
                for col in range(1, 11):
                    ws.cell(row, col).fill = SECTION_FILL
            row += 1
    _widths(ws, [12, 7, 9, 44, 13, 11, 8, 50, 60, 12])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:J{max(row - 1, 1)}"

def _apply_default_font(wb: Workbook) -> None:
    """Arial everywhere, without overriding the bold/colour set above."""
    for ws in wb.worksheets:
        for row in ws.iter_rows():
            for c in row:
                if c.font.name != FONT:
                    f = c.font
                    c.font = Font(name=FONT, size=f.size or 10, bold=f.bold, italic=f.italic,
                                  color=f.color, underline=f.underline)
                if c.value is not None and c.row > 0:
                    c.border = Border(bottom=THIN)

# ─────────────────────────────────────────────── entry point

def export_filename(spec: TripSpec) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", spec.destination.lower()).strip("-") or "trip"
    return f"trip-{slug}-{spec.start_date:%Y-%m-%d}.xlsx"

                    
def write_itinerary_xlsx(spec: TripSpec, itinerary: Itinerary,
                         alternatives: dict[str, list[Option]], path: Path) -> Path:
    wb = Workbook()
    _summary_sheet(wb, spec, itinerary)
    _days_sheet(wb, spec, itinerary)
    _options_sheet(wb, spec, itinerary, alternatives)
    _apply_default_font(wb)
    for ws in wb.worksheets:              # print: landscape, one page wide
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth, ws.page_setup.fitToHeight = 1, 0
        ws.sheet_properties.pageSetUpPr.fitToPage = True
    path.parent.mkdir(parents=True, exist_ok=True)
    wb.save(path)
    return path