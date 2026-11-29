"""Read the mounted wet-test strip and resolve the bleed work order."""

import numpy as np

from .bleed_plan import (
    INITIAL_SHEET_COUNT, STRIP_POSITIONS, _all_truths, _initial_signature, _natural,
    parse_saved_work_order,
)
from .spatial import image_points
from .values import InputError, integer, mapping

RED_CHANNEL_MARGIN = 60
WHITE_CHANNEL_FLOOR = 200


def reading_positions(frame, options):
    endpoints = image_points(options.get("points"), frame.shape, "Strip first and last read points", 2, 2)
    start, end = endpoints
    if np.linalg.norm(end - start) < STRIP_POSITIONS:
        raise InputError("Mark first and last read points far enough apart for four positions.")
    return [(int(x), int(y)) for x, y in (
        np.rint(start + (end - start) * index / (STRIP_POSITIONS - 1))
        for index in range(STRIP_POSITIONS)
    )]


def classify_rgb(rgb):
    """Red: red leads green and blue by at least 60. White: every channel >= 200."""
    red, green, blue = (int(round(float(value))) for value in rgb)
    if red - green >= RED_CHANNEL_MARGIN and red - blue >= RED_CHANNEL_MARGIN:
        return "red", [red, green, blue]
    if red >= WHITE_CHANNEL_FLOOR and green >= WHITE_CHANNEL_FLOOR and blue >= WHITE_CHANNEL_FLOOR:
        return "white", [red, green, blue]
    return "unread", [red, green, blue]


def read_position(frame, x, y, radius):
    height, width = frame.shape
    rows = slice(max(0, y - radius), min(height, y + radius + 1))
    cols = slice(max(0, x - radius), min(width, x + radius + 1))
    pixels = frame.rgb[rows, cols][frame.valid[rows, cols]]
    if len(pixels) == 0:
        return {"x": x, "y": y, "status": "unread", "rgb": None, "sampled_pixels": 0}
    median = np.median(pixels, axis=0)
    status, rgb = classify_rgb(np.rint(median))
    return {"x": x, "y": y, "status": status, "rgb": rgb, "sampled_pixels": int(len(pixels))}


def _truths_for_signature(marks, sheets, signature):
    return [truth for truth in _all_truths(tuple(marks))
            if _initial_signature(truth, sheets) == signature]


def _policy_demand(order_policy, marks, sheets, signature):
    reserve = order_policy.get(signature)
    if reserve is None:
        raise InputError("The saved work order has no reserve entry for this initial reading.")
    for spot in reserve:
        if spot not in marks:
            raise InputError(f"The saved reserve references unknown mark {spot}.")
    return reserve


def bleed_receipt(frame, options):
    guide = mapping(options.get("bleed_order"), "Saved split-sample work order")
    marks, caps, sheets, usage, order_policy, sample_area = parse_saved_work_order(guide)
    positions = reading_positions(frame, options)
    radius = integer(options.get("read_radius", 3), "Read point radius (px)", 0, 30)
    readings = [read_position(frame, x, y, radius) for x, y in positions]
    for index, item in enumerate(readings):
        item["position"] = index + 1
        item["slot"] = ("initial-1", "initial-2", "initial-3", "reserve")[index]

    initial = tuple(1 if item["status"] == "red" else 0 if item["status"] == "white" else -1
                    for item in readings[:INITIAL_SHEET_COUNT])
    fourth = readings[3]
    report = {
        "title": "Wet bleed strip receipt",
        "sample_area_mm2": sample_area,
        "read_points": [[x, y] for x, y in positions],
        "readings": readings,
        "initial_reading": [item["status"] for item in readings[:INITIAL_SHEET_COUNT]],
        "legend": "Red needs a 60 channel lead over both green and blue; white needs all channels at or above 200.",
    }

    if -1 in initial:
        missing = [index + 1 for index, flag in enumerate(initial) if flag == -1]
        # Signatures still compatible with the red/white readings actually obtained.
        reachable = {_initial_signature(truth, sheets) for truth in _all_truths(tuple(marks))}
        possible = [signature for signature in reachable
                    if all(initial[i] == -1 or initial[i] == signature[i] for i in range(INITIAL_SHEET_COUNT))]
        demands = {_policy_demand(order_policy, marks, sheets, signature): signature for signature in possible}
        demand_sets = sorted(demands, key=lambda reserve: (len(reserve), sorted(reserve, key=_natural)))
        if len(demand_sets) == 1:
            demanded = demand_sets[0]
            report.update({
                "stage": "retake-initial",
                "required_reserve_marks": sorted(demanded, key=_natural),
                "retake_initial_papers": missing,
                "decision": {"usable": False, "reason":
                             "Initial paper(s) " + ", ".join(map(str, missing)) +
                             " are unread. The true readings already fix the reserve group"
                             + (" (no reserve needed)." if not demanded else
                                ": remaining portion of " + ", ".join(sorted(demanded, key=_natural)) + ".")
                             + " Complete the retake before handling samples."},
                "statistics": {"valid_initial_readings": INITIAL_SHEET_COUNT - len(missing),
                               "reserve_required": bool(demanded),
                               "candidate_truths": len(_truths_for_signature(marks, sheets, possible[0])),
                               "solutions": 0},
            })
        else:
            branches = [
                {"initial_reading": ["red" if flag else "white" for flag in signature],
                 "reserve_marks": sorted(reserve, key=_natural)}
                for reserve, signature in demands.items()
            ]
            report.update({
                "stage": "retake-initial-branch",
                "retake_initial_papers": missing,
                "possible_branches": branches,
                "decision": {"usable": False, "reason":
                             "Still-possible initial readings demand different reserves. Retake initial "
                             "paper(s) " + ", ".join(map(str, missing)) +
                             " before touching any reserve sample."},
                "statistics": {"valid_initial_readings": INITIAL_SHEET_COUNT - len(missing),
                               "reserve_required": True, "candidate_truths": 0, "solutions": 0},
            })
        return report

    candidates = _truths_for_signature(marks, sheets, initial)
    demanded = _policy_demand(order_policy, marks, sheets, initial)

    report["required_reserve_marks"] = sorted(demanded, key=_natural)
    if not demanded:
        report["stage"] = "initial-only"
        solutions = candidates
        report["reserve_reading"] = None
    else:
        for spot in demanded:
            if usage[spot] >= caps[spot]:
                raise InputError(f"No remaining portion of mark {spot}; the work order cannot be fulfilled.")
        if fourth["status"] == "unread":
            report.update({
                "stage": "await-reserve",
                "decision": {"usable": False, "reason":
                             "Use the remaining portion of " + ", ".join(sorted(demanded, key=_natural)) +
                             " on the reserve sheet; its reading is still missing."},
                "statistics": {"valid_initial_readings": INITIAL_SHEET_COUNT,
                               "reserve_required": True, "candidate_truths": len(candidates),
                               "solutions": 0},
            })
            return report
        reserve_red = fourth["status"] == "red"
        report["reserve_reading"] = fourth["status"]
        solutions = [truth for truth in candidates if bool(truth & demanded) == reserve_red]
        report["stage"] = "resolved" if len(solutions) == 1 else "ambiguous"
        if not solutions:
            report["stage"] = "contradiction"

    if report["stage"] == "contradiction":
        report["decision"] = {
            "usable": False,
            "reason": "The reserve reading contradicts every explanation of the initial readings. Return the strip for retake.",
        }
    elif len(solutions) == 1:
        truth = next(iter(solutions))
        report["bleeding_marks"] = sorted(truth, key=_natural)
        report["decision"] = {
            "usable": True,
            "reason": "No bleeding marks." if not truth else "Bleeding mark set is uniquely identified.",
        }
    else:
        report["remaining_candidates"] = [sorted(truth, key=_natural) for truth in solutions]
        report["decision"] = {
            "usable": False,
            "reason": "The readings still allow several bleed sets; these marks cannot be separated without rechecking the original.",
        }
    report["statistics"] = {
        "valid_initial_readings": INITIAL_SHEET_COUNT,
        "reserve_required": bool(demanded),
        "candidate_truths": len(candidates),
        "solutions": len(solutions),
        "unresolved_marks": len({spot for truth in solutions for spot in truth}) if len(solutions) > 1 else 0,
    }
    return report
