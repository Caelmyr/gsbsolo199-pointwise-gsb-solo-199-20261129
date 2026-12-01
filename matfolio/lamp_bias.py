"""Lamp-bias calibration for paired 8-bit mat stock greys on one original grid.

Two instrument-linearised photos share the same original pixel grid. At every
shared original position the observed raw difference ``new grey - old grey``
mixes genuine stock change with a lamp bias. On a control strip the stock is
assumed unchanged, so the median raw difference on that strip estimates the
lamp bias at its column. The lamp bias is constant inside one column and is a
straight line across the horizontal axis. Reported work-area positions use 0 at
the framed left edge and 3 at the right edge, converted from pixel columns.

All lamp-bias arithmetic is expressed in 8-bit grey levels (linear luminance
scaled by 255), matching the wording of the mat stock change worksheet.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import linprog

from .colour import rgb_luma
from .tab_receipt import same_grid
from .values import InputError, integer, mapping, rounded, sequence

FIT_TOLERANCE = 1.0
MAX_CORRECTION = 32.0
DARKENING_LEVELS = 17.0
LP_EPS = 1e-7
MINIMUM_STRIPS = 2


def grey_planes(first, second):
    """Return the two registered photos as 8-bit linear grey planes."""
    same_grid(first, second)
    old_grey = rgb_luma(first.rgb) * 255.0
    new_grey = rgb_luma(second.rgb) * 255.0
    return old_grey, new_grey, first.valid & second.valid


def _strip_spec(raw, index, shape):
    height, width = shape
    record = mapping(raw, f"Lamp control strip {index + 1}")
    column = integer(record.get("column"), f"Strip {index + 1} original column", 0, width - 1)
    top = integer(record.get("top"), f"Strip {index + 1} first row", 0, height - 1)
    bottom = integer(record.get("bottom"), f"Strip {index + 1} last row", top, height - 1)
    retained = record.get("retained", True)
    if not isinstance(retained, bool):
        raise InputError(f"Strip {index + 1} retained flag must be true or false.")
    return {"column": column, "top": top, "bottom": bottom, "retained": retained}


def parse_strips(payload, shape, workspace_x):
    rows = sequence(payload, "Lamp control strips", MINIMUM_STRIPS, 8)
    strips = [_strip_spec(item, index, shape) for index, item in enumerate(rows)]
    columns = [strip["column"] for strip in strips]
    if len(set(columns)) != len(columns):
        raise InputError("Each lamp control strip needs its own original column.")
    left, right = workspace_x
    for strip in strips:
        if not left <= strip["column"] <= right:
            raise InputError("Each lamp control strip column must lie within the framed work area.")
    return strips


def workspace_position(column, left, right):
    """Horizontal work-area position: 0 at the left edge, 3 at the right edge."""
    return (column - left) * 3.0 / (right - left)


def _check_spec(raw, index, shape):
    height, width = shape
    record = mapping(raw, f"Re-check point {index + 1}")
    x = integer(record.get("x"), f"Re-check point {index + 1} column", 0, width - 1)
    y = integer(record.get("y"), f"Re-check point {index + 1} row", 0, height - 1)
    radius = integer(record.get("radius", 0), f"Re-check point {index + 1} radius", 0, 30)
    label = str(record.get("label", f"Point {index + 1}"))[:60]
    return {"x": x, "y": y, "radius": radius, "label": label}


def parse_checks(payload, shape):
    if payload is None:
        return []
    rows = sequence(payload, "Re-check points", 0, 2)
    return [_check_spec(item, index, shape) for index, item in enumerate(rows)]


def _strip_reading(strip, old_grey, new_grey, shared):
    section = np.s_[strip["top"]:strip["bottom"] + 1, strip["column"]]
    measured = shared[section]
    count = int(measured.sum())
    median = rounded(float(np.median((new_grey[section] - old_grey[section])[measured])), 4) if count else None
    return {
        "column": strip["column"], "top_row": strip["top"], "bottom_row": strip["bottom"],
        "retained": strip["retained"], "shared_points": count,
        "median_raw_difference": median,
    }


def fit_line(points):
    """Least-squares line L(t)=a+b*t through (position, lamp bias) points."""
    positions = np.asarray([point[0] for point in points], dtype=float)
    values = np.asarray([point[1] for point in points], dtype=float)
    if len(points) == 1:
        return float(values[0]), 0.0
    design = np.column_stack([np.ones_like(positions), positions])
    (intercept, slope), *_ = np.linalg.lstsq(design, values, rcond=None)
    return float(intercept), float(slope)


def line_feasible(intercept, slope, anchors, workspace_x):
    """Check the ±1 grey-level fit and the ≤32 grey-level work-area limits."""
    for column, observed in anchors:
        if abs(intercept + slope * column - observed) > FIT_TOLERANCE + LP_EPS:
            return False
    left, right = workspace_x
    if max(abs(intercept + slope * left), abs(intercept + slope * right)) > MAX_CORRECTION + LP_EPS:
        return False
    return True


def _exact_line(first, second):
    (x0, v0), (x1, v1) = first, second
    if abs(x1 - x0) <= LP_EPS:
        return v0, 0.0
    slope = (v1 - v0) / (x1 - x0)
    return v0 - slope * x0, slope


def choose_lamp_line(strips, workspace_x):
    """Enumerate retained-strip subsets and pick the best admissible lamp line.

    Preference order: keep the most control strips, then disturb the original
    greys as little as possible (smallest maximum absolute lamp bias across the
    whole work area), then the smallest line slope.
    """
    usable = [strip for strip in strips if strip["retained"] and strip["median_raw_difference"] is not None]
    if len(usable) < MINIMUM_STRIPS:
        return None, usable
    best = None
    for size in range(len(usable), MINIMUM_STRIPS - 1, -1):
        contenders = []
        for subset in combinations(usable, size):
            anchors = [(strip["column"], strip["median_raw_difference"]) for strip in subset]
            if size == 2:
                intercept, slope = _exact_line(anchors[0], anchors[1])
            else:
                intercept, slope = fit_line(anchors)
            if not line_feasible(intercept, slope, anchors, workspace_x):
                continue
            left, right = workspace_x
            edge_values = [intercept + slope * left, intercept + slope * right]
            disturbance = max(abs(value) for value in edge_values)
            score = (size, -disturbance, -abs(slope))
            contenders.append((score, intercept, slope, disturbance, [strip["column"] for strip in subset]))
        if contenders:
            score, intercept, slope, disturbance, columns = max(contenders, key=lambda item: item[0])
            best = {
                "intercept": intercept, "slope": slope,
                "max_abs_correction": rounded(disturbance, 4),
                "fitted_columns": columns, "retained_count": size,
            }
            break
    return best, usable


def lamp_plane(shape, intercept, slope, left, right):
    y, x = np.indices(shape)
    return intercept + slope * x


def _disk_pixels(frame_shape, check):
    height, width = frame_shape
    x, y, radius = check["x"], check["y"], check["radius"]
    rows = np.s_[max(0, y - radius):min(height, y + radius + 1)]
    cols = np.s_[max(0, x - radius):min(width, x + radius + 1)]
    yy, xx = np.ogrid[rows.start:rows.stop, cols.start:cols.stop]
    disk = (yy - y) ** 2 + (xx - x) ** 2 <= radius ** 2
    return rows, cols, disk


def check_reading(check, old_grey, new_grey, first, second):
    """Observed grey levels at one re-check position, or an explicit gap."""
    rows, cols, disk = _disk_pixels(old_grey.shape, check)
    old_ok = first.valid[rows, cols][disk]
    new_ok = second.valid[rows, cols][disk]
    shared = old_ok & new_ok
    if not int(shared.sum()):
        return {
            "label": check["label"], "x": check["x"], "y": check["y"], "radius": check["radius"],
            "captured_in_both": False, "shared_points": 0,
            "old_grey": None, "new_grey": None, "raw_difference": None,
        }
    old_values = old_grey[rows, cols][disk][shared]
    new_values = new_grey[rows, cols][disk][shared]
    old_level = float(np.median(old_values))
    new_level = float(np.median(new_values))
    return {
        "label": check["label"], "x": check["x"], "y": check["y"], "radius": check["radius"],
        "captured_in_both": True, "shared_points": int(shared.sum()),
        "old_grey": rounded(old_level, 4), "new_grey": rounded(new_level, 4),
        "raw_difference": rounded(new_level - old_level, 4),
    }


def feasible_region(strips, left, right):
    """Linear inequalities A @ [a, b] <= c defining every admissible lamp line.

    The line is L(x) = a + b*x in original pixel columns over the work area.
    """
    matrix = []
    limit = []
    for strip in strips:
        if not strip["retained"] or strip["median_raw_difference"] is None:
            continue
        column = strip["column"]
        observed = strip["median_raw_difference"]
        for sign in (-1.0, 1.0):
            matrix.append([sign, sign * column])
            limit.append(sign * observed + FIT_TOLERANCE)
    for column in (left, right):
        for sign in (-1.0, 1.0):
            matrix.append([sign, sign * column])
            limit.append(MAX_CORRECTION)
    return np.asarray(matrix, dtype=float), np.asarray(limit, dtype=float)


def _linear_extreme(coefficients, matrix, bound):
    result = linprog(coefficients, matrix, bound, bounds=[(None, None), (None, None)], method="highs")
    if result.status != 0:
        raise InputError("The retained control strips admit no lamp-bias line within the stated limits.")
    return float(result.fun)


def evaluate_checks(checks, readings, strips, left, right, chosen):
    """Classify the two re-check points against every admissible lamp line.

    A point passes when even the most favourable admissible lamp line still
    leaves a corrected darkening of at least 17 grey levels. All lines passing
    confirms the finding, none passing retracts it, a mixed outcome stays open.
    """
    matrix, bound = feasible_region(strips, left, right)
    details = []
    all_pass = True
    any_pass = False
    for check, reading in zip(checks, readings, strict=True):
        item = dict(reading)
        item["workspace_position"] = rounded(workspace_position(check["x"], left, right), 4)
        if not reading["captured_in_both"]:
            item["status"] = "pending_capture"
            item["minimum_corrected_darkening"] = None
            item["maximum_corrected_darkening"] = None
            all_pass = False
            details.append(item)
            continue
        column = check["x"]
        raw = reading["raw_difference"]
        # Corrected difference d = raw - L(x); darkening = -d.
        # Best case for darkening: minimise L(x) = a + b*x.
        lamp_min = _linear_extreme([1.0, column], matrix, bound)
        lamp_max = _linear_extreme([-1.0, -column], matrix, bound)
        weakest_darkening = -(raw - lamp_min)
        strongest_darkening = -(raw - lamp_max)
        passes = weakest_darkening + LP_EPS >= DARKENING_LEVELS
        fails = strongest_darkening - LP_EPS < DARKENING_LEVELS
        if passes and not fails:
            status = "passes_on_every_line"
        elif fails and not passes:
            status = "fails_on_every_line"
        else:
            status = "mixed_across_lines"
        item.update({
            "status": status,
            "minimum_corrected_darkening": rounded(weakest_darkening, 4),
            "maximum_corrected_darkening": rounded(strongest_darkening, 4),
            "required_darkening": DARKENING_LEVELS,
        })
        all_pass &= passes
        any_pass |= passes
        details.append(item)
    if any(not reading["captured_in_both"] for reading in readings):
        outcome = "pending_capture"
    elif all_pass:
        outcome = "confirmed"
    elif not any_pass:
        outcome = "retracted"
    else:
        outcome = "undetermined"
    chosen_line = None
    if chosen is not None:
        chosen_line = {
            "intercept": rounded(chosen["intercept"], 5), "slope": rounded(chosen["slope"], 5),
            "max_abs_correction": chosen["max_abs_correction"],
        }
    return {
        "outcome": outcome,
        "points": details,
        "darkening_threshold_levels": DARKENING_LEVELS,
        "fit_tolerance_levels": FIT_TOLERANCE,
        "workspace_correction_limit_levels": MAX_CORRECTION,
        "admissible_line_region": {"constraints": len(bound)},
        "adopted_line": chosen_line,
        "legend": "Only lines fitting every retained control strip within one grey level and staying inside the "
                  "32 grey-level work-area correction limit count as evidence. The preview line alone is not proof.",
    }
