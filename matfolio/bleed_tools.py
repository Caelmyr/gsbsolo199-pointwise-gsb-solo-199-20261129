"""Frame-backed handlers for the wet-bleed work order and strip receipt tools."""

import numpy as np

from .bleed_plan import build_work_order
from .bleed_receipt import bleed_receipt, read_position, reading_positions
from .mat_stock import paper_spots
from .values import InputError, sequence, value_range


def _mark_rows(frame, options):
    dark_floor = value_range(options.get("dark_floor", .23), "Original upper dark mark light", 0., 1.)
    minimum = 6
    spot_report, _ = paper_spots(frame, {"dark_floor": dark_floor, "minimum_pixels": minimum,
                                         "points": options.get("points")})
    components = spot_report["components"]
    wanted = options.get("marks")
    if wanted:
        picked = sequence(wanted, "Selected original mark numbers", 4, 8)
        by_patch = {str(item.get("patch")): item for item in components}
        rows = []
        for number in picked:
            key = str(number)
            if key not in by_patch:
                raise InputError(f"Original mark {key} is not present in the Native mat stock marks table.")
            item = by_patch[key]
            rows.append({"spot": key, **item})
    else:
        rows = [{"spot": str(item["patch"]), **item} for item in components]
    if not 4 <= len(rows) <= 8:
        raise InputError("Select between four and eight original marks for the split-sample work order.")
    return rows


def bleed_work_order(frame, options):
    marks_payload = options.get("mark_table")
    if not marks_payload:
        marks_payload = _mark_rows(frame, options)
    sample_area = options.get("sample_area_mm2", 1.0)
    sheets_payload = options.get("initial_sheets")
    if not sheets_payload:
        raise InputError("Provide the three initial sheet formulas as original mark numbers.")
    report, marks, caps, sheets, usage, branches, policy = build_work_order(
        marks_payload, sheets_payload, sample_area
    )
    support = np.zeros(frame.shape, dtype=bool)
    for record in marks.values():
        x, y = record["centre"]
        support[int(round(y)), int(round(x))] = True
    plane = np.full(frame.shape, np.nan)
    plane[support] = 1.0
    report["captures"] = None  # filled in by compute()
    return report, {"main": plane, "support": support, "selection": support}


def bleed_strip_receipt(frame, options):
    report = bleed_receipt(frame, options)
    positions = reading_positions(frame, options)
    radius = int(value_range(options.get("read_radius", 3), "Read point radius (px)", 0, 30))
    support = np.zeros(frame.shape, dtype=bool)
    plane = np.full(frame.shape, np.nan)
    for index, (x, y) in enumerate(positions):
        reading = read_position(frame, x, y, radius)
        support[max(0, y - radius):y + radius + 1, max(0, x - radius):x + radius + 1] = True
        plane[y, x] = index + 1
    return report, {"main": plane, "support": support & frame.valid,
                    "selection": support & frame.valid, "uncertain": support & ~frame.valid}
