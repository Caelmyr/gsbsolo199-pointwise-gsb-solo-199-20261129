"""Transmission proofing station: tri-screen moire orientation ledger and re-press verification.

Physical model
--------------
Three paper cards are stacked.  Each screen n has single-screen transmittance
``t_n = (2 + cos(2*pi*phase_n)) / 3`` in (1/3, 1] and the stacked transmittance
is the product ``t_fixed * t_orange * t_blue``.

The three 16-cell rulers in the upper-left of the original worksheet start at
the recorded lower-left cell positions.  The vector from a ruler's lower-left
cell to its coloured dot, measured in ruler cells, gives the mother screen's
cycles per unit horizontal/vertical distance after applying the per-cell
screen scale (0.25 cycles/unit per cell).  Right and up are positive.

The fixed screen never moves.  Orange and blue keep their mother screen
spacing (wavevector magnitude) but their normal angle may be re-set inside the
allowed ranges.  The blue screen additionally gains ``2*y`` longitudinal
cycles per unit at normalized field height y in [-1, 1], i.e. its local
vertical wavevector component is ``q_blue_y + 2*y``.

Every non-constant fringe (the three self screens and the four inter-screen
harmonics) must keep a local cycle magnitude at or above the threshold
(0.8 cycles/unit) everywhere in the field; the weakest fringe counts.
"""

from math import hypot

import numpy as np

from .colour import rgb_luma
from .values import InputError, rounded, value_range

# --- Worksheet geometry (detector pixel coordinates; overridable per sheet) -
# The original worksheet specification places ruler lower-left cells at
# (8,8), (32,8), (56,8) and the side registration marks at (8,36), (8,42) in
# its y-up coordinate frame.  The procedural scan carries a 16-pixel top
# registration header, so the effective detector rows are shifted by 16.
TOP_HEADER = 16
RULER_ORIGINS = {"fixed": (8, 8 + TOP_HEADER), "orange": (32, 8 + TOP_HEADER),
                 "blue": (56, 8 + TOP_HEADER)}
RULER_CELLS = 16
SCREEN_SCALE = 0.25              # cycles per unit per ruler cell
MARK_CENTRES = {"orange": (8, 36 + TOP_HEADER), "blue": (8, 42 + TOP_HEADER)}
SEGMENT_OFFSETS = ((1, 0), (0, 1), (0.25, 0.5))
SEGMENT_NAMES = ("segment_1_0", "segment_0_1", "segment_quarter_half")
PATCH_HALF = 2                   # 5x5 pixel reading patches
PATCH_STRIDE = 8

ORANGE_RANGE = (25.0, 65.0)
BLUE_RANGE = (15.0, 48.0)
SLOW_LIMIT = 0.8
MARK_TOLERANCE_DEG = 2.0
GRID_STEP = 0.25
CANDIDATE_LIMIT = 400

# All distinct non-constant fringes of the three-screen product.
# Each entry is (report label, wavevector builder key, blue chirp).  The
# product of three (2 + cos) screens yields three self fringes, six pairwise
# sum/difference fringes and four triple-sign fringes = 13 classes.  A chirp
# of 1 marks every fringe containing the blue screen, whose local vertical
# wavevector gains the +2*y longitudinal term; the sign of the blue component
# does not change the minimum magnitude over the symmetric y in [-1, 1].
HARMONICS = (
    # self screens (no blue chirp except blue itself)
    ("fixed", "f", 0),
    ("orange", "o", 0),
    ("blue", "b", 1),
    # pairwise, no blue
    ("fixed-plus-orange", "f+o", 0),
    ("orange-minus-fixed", "o-f", 0),
    # pairwise with blue
    ("blue-plus-fixed", "b+f", 1),
    ("blue-minus-fixed", "b-f", 1),
    ("blue-plus-orange", "b+o", 1),
    ("blue-minus-orange", "b-o", 1),
    # triple-sign combinations, all containing blue
    ("blue-plus-orange-plus-fixed", "b+o+f", 1),
    ("blue-plus-orange-minus-fixed", "b+o-f", 1),
    ("blue-minus-orange-plus-fixed", "b-o+f", 1),
    ("blue-minus-orange-minus-fixed", "b-o-f", 1),
)


def angle_gap(a, b):
    """Smallest unsigned difference between two normal angles in degrees."""
    return abs((a - b + 90.0) % 180.0 - 90.0)


def _screen_scale(options):
    return value_range(options.get("screen_scale", SCREEN_SCALE), "Ruler cell screen scale", 0.001, 4.0)


def ruler_config(options):
    raw = options.get("ruler_origins") or RULER_ORIGINS
    if not isinstance(raw, dict) or set(raw) != {"fixed", "orange", "blue"}:
        raise InputError("Ruler origins must name fixed, orange and blue rulers.")
    origins = {}
    for name, pair in raw.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise InputError("Each ruler origin needs an x and y pixel coordinate.")
        origins[name] = (int(pair[0]), int(pair[1]))
    cells = int(options.get("ruler_cells", RULER_CELLS))
    if cells < 4 or cells > 64:
        raise InputError("The ruler cell count is outside the supported range.")
    return origins, cells


def detect_dots(frame, options):
    """Locate the fixed/orange/blue ruler dots and return mother wavevectors."""
    origins, cells = ruler_config(options)
    rgb = np.asarray(frame.rgb, dtype=int)
    scale = _screen_scale(options)
    mothers = {}
    dots = {}
    for name, (ox, oy) in origins.items():
        region = rgb[max(0, oy - cells + 1):oy + 1, ox:ox + cells]
        if region.shape[0] != cells or region.shape[1] != cells:
            raise InputError(f"The {name} ruler runs outside the worksheet image.")
        r, g, b = region[..., 0], region[..., 1], region[..., 2]
        if name == "fixed":
            coloured = (r <= 175) & (g <= 175) & (b <= 175) & (
                np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b]) <= 30)
        elif name == "orange":
            coloured = (r > g + 35) & (g > b + 20)
        else:
            coloured = (b > r + 35) & (g > r + 12)
        # Score every ruler cell by the dot-colour pixels in the 3x3 patch
        # around its centre.  This stays correct when an edge dot is clipped by
        # the ruler frame, while thin grid strokes never fill a centre patch.
        best_cell = None
        best_score = 0
        for cell_x in range(cells):
            for cell_y in range(cells):
                center_col = cell_x
                center_row = cells - 1 - cell_y
                row0 = max(0, center_row - 1)
                row1 = min(cells, center_row + 2)
                col0 = max(0, center_col - 1)
                col1 = min(cells, center_col + 2)
                score = int(coloured[row0:row1, col0:col1].sum())
                if score > best_score:
                    best_score, best_cell = score, (cell_x, cell_y)
        if best_cell is None or best_score < 4:
            raise InputError(f"No solid {name} ruler colour dot was detected inside its {cells}-cell square.")
        cell_x, cell_y = best_cell
        dots[name] = {"cell": [cell_x, cell_y], "pixel": [ox + cell_x, oy - cell_y]}
        mothers[name] = np.array([cell_x * scale, cell_y * scale], dtype=float)
    return mothers, dots, origins, cells


def _field_bounds(shape, options):
    height, width = shape
    default = [76, 24 + TOP_HEADER, width - 44, height - 24]
    bounds = options.get("field_bounds") or default
    if len(bounds) != 4:
        raise InputError("The main field bounds need left, top, right and bottom pixels.")
    left, top, right, bottom = (int(v) for v in bounds)
    if not (0 <= left < right < width and 0 <= top < bottom < height):
        raise InputError("The main field bounds must lie inside the worksheet image.")
    return left, top, right, bottom


def _field_grid(shape, bounds):
    height, width = shape
    left, top, right, bottom = bounds
    yy, xx = np.mgrid[top:bottom + 1, left:right + 1]
    x = 2.0 * (xx - left) / max(1, right - left) - 1.0
    y = 1.0 - 2.0 * (yy - top) / max(1, bottom - top)
    return yy, xx, x, y


def _check_angles(orange_angle, blue_angle):
    if not (ORANGE_RANGE[0] <= orange_angle <= ORANGE_RANGE[1]):
        raise InputError(f"Orange normal angle must stay within {ORANGE_RANGE[0]:g} to {ORANGE_RANGE[1]:g} degrees.")
    if not (BLUE_RANGE[0] <= blue_angle <= BLUE_RANGE[1]):
        raise InputError(f"Blue normal angle must stay within {BLUE_RANGE[0]:g} to {BLUE_RANGE[1]:g} degrees.")


def oriented(mother, final_angle_deg):
    """Re-aim a mother screen at its final normal angle, keeping its spacing.

    The adjustable angle is the final wavevector normal angle measured from
    the positive horizontal axis, not a relative rotation of the mother;
    the wavevector magnitude (screen spacing) is preserved.
    """
    magnitude = float(np.hypot(mother[0], mother[1]))
    rad = np.radians(final_angle_deg)
    return np.array([magnitude * np.cos(rad), magnitude * np.sin(rad)])


def _harmonic_vectors(qf, qo, qb):
    return {
        "f": qf, "o": qo, "b": qb,
        "f+o": qf + qo, "o-f": qo - qf,
        "b+f": qb + qf, "b-f": qb - qf,
        "b+o": qb + qo, "b-o": qb - qo,
        "b+o+f": qb + qo + qf, "b+o-f": qb + qo - qf,
        "b-o+f": qb - qo + qf, "b-o-f": qb - qo - qf,
    }


def minimum_magnitude(qx, qy, chirp):
    """Closed-form minimum over y in [-1,1] of |(qx, qy + chirp*2y)|."""
    if chirp == 0:
        return hypot(float(qx), float(qy))
    return hypot(float(qx), max(0.0, abs(float(qy)) - 2.0))


def evaluate_angles(mothers, orange_angle, blue_angle, limit):
    """Scalar evaluation of all seven fringes at one signed orientation pair."""
    _check_angles(orange_angle, blue_angle)
    return evaluate_unrestricted(mothers, orange_angle, blue_angle, limit)


def evaluate_unrestricted(mothers, orange_angle, blue_angle, limit):
    """Same fringe evaluation without the adjustable-range guard (for contrasts)."""
    qf, qo_mother, qb_mother = mothers["fixed"], mothers["orange"], mothers["blue"]
    qo = oriented(qo_mother, orange_angle)
    qb = oriented(qb_mother, blue_angle)
    vectors = _harmonic_vectors(qf, qo, qb)
    detail = {}
    for label, key, chirp in HARMONICS:
        qx, qy = vectors[key]
        detail[label] = minimum_magnitude(qx, qy, chirp)
    limiting = min(detail, key=detail.get)
    orange0 = float(np.degrees(np.arctan2(qo_mother[1], qo_mother[0])))
    blue0 = float(np.degrees(np.arctan2(qb_mother[1], qb_mother[0])))
    return {
        "orange_angle": rounded(orange_angle, 4),
        "blue_angle": rounded(blue_angle, 4),
        "orange_deviation": rounded(angle_gap(orange_angle, orange0), 4),
        "blue_deviation": rounded(angle_gap(blue_angle, blue0), 4),
        "limiting_fringe": limiting,
        "minimum_cycles_per_unit": rounded(detail[limiting], 5),
        "passes": bool(detail[limiting] >= limit),
        "fringes": {key: rounded(value, 5) for key, value in detail.items()},
    }


def search_orientations(mothers, options):
    """Vectorized grid search over every allowed final normal-angle pair."""
    limit = value_range(options.get("slow_fringe_limit", SLOW_LIMIT), "Slow fringe cycle limit", 0.0, 6.0)
    step = value_range(options.get("grid_step", GRID_STEP), "Orientation grid step", 0.01, 5.0)
    orange0 = float(np.degrees(np.arctan2(mothers["orange"][1], mothers["orange"][0])))
    blue0 = float(np.degrees(np.arctan2(mothers["blue"][1], mothers["blue"][0])))
    f_o = float(np.hypot(*mothers["orange"]))
    f_b = float(np.hypot(*mothers["blue"]))
    qf = mothers["fixed"]

    ao = np.radians(np.arange(ORANGE_RANGE[0], ORANGE_RANGE[1] + step * 0.5, step))
    ab = np.radians(np.arange(BLUE_RANGE[0], BLUE_RANGE[1] + step * 0.5, step))
    AO, AB = np.meshgrid(ao, ab, indexing="ij")
    co, so, cb, sb = np.cos(AO), np.sin(AO), np.cos(AB), np.sin(AB)
    ox, oy = f_o * co, f_o * so
    bx, by = f_b * cb, f_b * sb
    fx, fy = float(qf[0]), float(qf[1])

    parts = {
        "f": (np.full_like(ox, fx), np.full_like(ox, fy), 0),
        "o": (ox, oy, 0),
        "b": (bx, by, 1),
        "f+o": (fx + ox, fy + oy, 0),
        "o-f": (ox - fx, oy - fy, 0),
        "b+f": (bx + fx, by + fy, 1),
        "b-f": (bx - fx, by - fy, 1),
        "b+o": (bx + ox, by + oy, 1),
        "b-o": (bx - ox, by - oy, 1),
        "b+o+f": (bx + ox + fx, by + oy + fy, 1),
        "b+o-f": (bx + ox - fx, by + oy - fy, 1),
        "b-o+f": (bx - ox + fx, by - oy + fy, 1),
        "b-o-f": (bx - ox - fx, by - oy - fy, 1),
    }
    minimums = {}
    for label, key, chirp in HARMONICS:
        qx, qy, _ = parts[key]
        if chirp:
            minimums[label] = np.hypot(qx, np.maximum(0.0, np.abs(qy) - 2.0))
        else:
            minimums[label] = np.hypot(qx, qy)
    stacked = np.stack([minimums[label] for label, _, _ in HARMONICS], axis=-1)
    worst_index = stacked.argmin(axis=-1)
    worst_value = stacked.min(axis=-1)

    candidates = []
    ao_deg = np.degrees(AO)
    ab_deg = np.degrees(AB)
    d_o = np.abs((ao_deg - orange0 + 90.0) % 180.0 - 90.0)
    d_b = np.abs((ab_deg - blue0 + 90.0) % 180.0 - 90.0)
    labels = [label for label, _, _ in HARMONICS]
    for idx in np.ndindex(worst_value.shape):
        minimum = float(worst_value[idx])
        if minimum < limit:
            continue
        orange_angle = float(ao_deg[idx])
        blue_angle = float(ab_deg[idx])
        dev_o = float(d_o[idx])
        dev_b = float(d_b[idx])
        candidates.append({
            "orange_angle": rounded(orange_angle, 4),
            "blue_angle": rounded(blue_angle, 4),
            "orange_deviation": rounded(dev_o, 4),
            "blue_deviation": rounded(dev_b, 4),
            "orange_mark_kept": bool(dev_o <= MARK_TOLERANCE_DEG + 1e-9),
            "blue_mark_kept": bool(dev_b <= MARK_TOLERANCE_DEG + 1e-9),
            "limiting_fringe": labels[int(worst_index[idx])],
            "minimum_cycles_per_unit": rounded(minimum, 5),
        })
    candidates.sort(key=lambda item: (item["orange_deviation"] + item["blue_deviation"],
                                      item["orange_deviation"], item["blue_deviation"]))
    return candidates, limit, orange0, blue0, int(AO.size)


def render_composite(frame, mothers, bounds, orange_angle, blue_angle):
    """Stacked transmission plane and the per-pixel weakest-fringe cycle map."""
    _check_angles(orange_angle, blue_angle)
    qf = mothers["fixed"]
    qo = oriented(mothers["orange"], orange_angle)
    qb = oriented(mothers["blue"], blue_angle)
    _, _, x, y = _field_grid(frame.shape, bounds)
    phase_f = qf[0] * x + qf[1] * y
    phase_o = qo[0] * x + qo[1] * y
    # Blue local longitudinal frequency is qb_y + 2y, so its phase carries y**2.
    phase_b = qb[0] * x + qb[1] * y + y * y
    composite = 1.0
    for phase in (phase_f, phase_o, phase_b):
        composite = composite * (2.0 + np.cos(2.0 * np.pi * phase)) / 3.0

    vectors = _harmonic_vectors(qf, qo, qb)
    weakest = np.full_like(x, np.inf, dtype=float)
    for _, key, chirp in HARMONICS:
        qx, qy = vectors[key]
        local_y = qy + (chirp * 2.0 * y)
        magnitude = np.hypot(np.full_like(x, qx), local_y)
        weakest = np.minimum(weakest, magnitude)

    main = np.full(frame.shape, np.nan, dtype=float)
    slow = np.zeros(frame.shape, dtype=bool)
    support = np.zeros(frame.shape, dtype=bool)
    left, top, right, bottom = bounds
    main[top:bottom + 1, left:right + 1] = composite
    support[top:bottom + 1, left:right + 1] = True
    slow[top:bottom + 1, left:right + 1] = weakest < SLOW_LIMIT
    return main, support, slow


def proofing_station(frame, options):
    """Read the rulers, search signable orientations and render the stack."""
    mothers, dots, origins, cells = detect_dots(frame, options)
    bounds = _field_bounds(frame.shape, options)
    candidates, limit, orange0, blue0, grid_total = search_orientations(mothers, options)
    if not candidates:
        raise InputError("No orientation pair inside the allowed ranges keeps every fringe above the limit.")
    recommended = candidates[0]
    signed = None
    if options.get("orange_angle") is not None and options.get("blue_angle") is not None:
        signed = evaluate_angles(
            mothers,
            value_range(options.get("orange_angle"), "Signed orange normal angle", *ORANGE_RANGE),
            value_range(options.get("blue_angle"), "Signed blue normal angle", *BLUE_RANGE),
            limit,
        )
    chosen = signed or recommended
    main, support, slow = render_composite(frame, mothers, bounds, chosen["orange_angle"], chosen["blue_angle"])

    mother_rows = []
    for name in ("fixed", "orange", "blue"):
        qx, qy = mothers[name]
        mother_rows.append({
            "screen": name, "ruler_origin": list(origins[name]), "dot_cell": dots[name]["cell"],
            "cycles_x_per_unit": rounded(qx, 5), "cycles_y_per_unit": rounded(qy, 5),
            "spacing_cycles_per_unit": rounded(float(np.hypot(qx, qy)), 5),
            "mother_normal_angle": rounded(float(np.degrees(np.arctan2(qy, qx))), 4),
        })
    guidance = {
        "ruler_origins": {name: list(value) for name, value in origins.items()},
        "ruler_cells": cells, "screen_scale": _screen_scale(options),
        "field_bounds": list(bounds), "slow_fringe_limit": limit,
        "mothers": {name: [rounded(float(mothers[name][0]), 7), rounded(float(mothers[name][1]), 7)]
                    for name in mothers},
        "mother_normal_angles": {"orange": rounded(orange0, 5), "blue": rounded(blue0, 5)},
        "mark_centres": {name: list(value) for name, value in MARK_CENTRES.items()},
        "segment_offsets": [list(value) for value in SEGMENT_OFFSETS],
    }
    kept_orange = sum(1 for item in candidates if item["orange_mark_kept"])
    kept_blue = sum(1 for item in candidates if item["blue_mark_kept"])
    kept_both = sum(1 for item in candidates if item["orange_mark_kept"] and item["blue_mark_kept"])
    shown = candidates[:CANDIDATE_LIMIT]
    truncated = len(candidates) - len(shown)
    mother_pair = evaluate_unrestricted(mothers, orange0, blue0, limit)
    statistics = {
        "feasible_orientation_pairs": len(candidates),
        "orientation_candidates_listed": len(shown),
        "orientation_candidates_truncated": truncated,
        "grid_pairs_checked": grid_total,
        "mother_direction_pair_passes": mother_pair["passes"],
        "mother_pair_minimum_cycles_per_unit": mother_pair["minimum_cycles_per_unit"],
        "mother_pair_limiting_fringe": mother_pair["limiting_fringe"],
        "pairs_keeping_orange_mark": kept_orange,
        "pairs_keeping_blue_mark": kept_blue,
        "pairs_keeping_both_marks": kept_both,
        "recommended_orange_angle": recommended["orange_angle"],
        "recommended_blue_angle": recommended["blue_angle"],
        "recommended_keeps_orange_mark": recommended["orange_mark_kept"],
        "recommended_keeps_blue_mark": recommended["blue_mark_kept"],
        "signed_choice_passes": None if signed is None else signed["passes"],
    }
    return {
        "title": "Transmission proofing station",
        "annotation": [[bounds[0], bounds[1]], [bounds[2], bounds[1]], [bounds[2], bounds[3]], [bounds[0], bounds[3]]],
        "guidance": guidance,
        "mother_screens": mother_rows,
        "mother_direction_check": mother_pair,
        "orientation_candidates": shown,
        "recommended_orientation": recommended,
        "signed_orientation": signed,
        "statistics": statistics,
        "legend": ("Three cards stack multiplicatively; every self and inter-screen fringe is checked locally. "
                   "A fringe below the slow-fringe cycle limit rejects the orientation pair, weak fringes included."),
    }, {"main": main, "support": support, "slow_fringe": slow}


# --- Re-press registration receipt -----------------------------------------

def wrap_unit(value):
    """Wrap a phase difference in cycles to the (-0.5, 0.5] principal range."""
    wrapped = (float(value) + 0.5) % 1.0 - 0.5
    if wrapped == -0.5:
        wrapped = 0.5
    return wrapped


def decode_gray(gray):
    """Quantize a grey level to sixteenths of a cycle, half steps carrying upward.

    Level 16k is the centre of sixteenths-bin k.  A level at a bin boundary,
    e.g. 8 = 16(k+1/2), is equidistant from two bins and is carried toward the
    larger phase, so the rule is floor((gray + 8) / 16); level 0 wraps back to
    a full cycle represented by bin 0 (phase 0).
    """
    if gray is None or not np.isfinite(gray):
        return None, None
    if gray < 0 or gray > 255:
        raise InputError("Registration grey levels must lie within 0 to 255.")
    units = min(15, int(np.floor((float(gray) + 8.0) / 16.0)))
    return units, units / 16.0


def _patch_reading(frame, cx, cy):
    """Median sRGB grey code over a supported reading patch (None if unsupported)."""
    height, width = frame.shape
    x0, x1 = cx - PATCH_HALF, cx + PATCH_HALF + 1
    y0, y1 = cy - PATCH_HALF, cy + PATCH_HALF + 1
    if x0 < 0 or y0 < 0 or x1 > width or y1 > height:
        raise InputError("A registration reading patch runs outside the re-press image.")
    support = frame.valid[y0:y1, x0:x1]
    if not support.any():
        return None
    region = frame.rgb[y0:y1, x0:x1][support].astype(float)
    return float(np.median(region.mean(axis=1)))


def _segment_verdict(observed, expected):
    if observed is None:
        return "unknown"
    return "confirmed" if abs(wrap_unit(observed - expected)) <= 1.0 / 16.0 + 1e-12 else "contradicted"


def proof_receipt(store, sheet, proof, options):
    """Verify a separately photographed re-press against the signed proofing sheet."""
    if sheet.shape != proof.shape or sheet.metadata.orientation != proof.metadata.orientation:
        raise InputError("Use the same detector grid and orientation as the original proofing sheet.")
    guide = options.get("proofing_guidance")
    result_id = options.get("proofing_result")
    if guide is None and result_id:
        if store is None:
            raise InputError("A saved proofing finding needs the workbench store to be re-opened.")
        result = store.find_result(result_id)
        if result.operation != "proofing-station":
            raise InputError("Choose a saved transmission proofing station finding.")
        guide = result.report.get("guidance")
    if not isinstance(guide, dict) or "mothers" not in guide:
        raise InputError("Provide the saved proofing station finding or its guidance block.")
    mothers = {name: np.array(value, dtype=float) for name, value in guide["mothers"].items()}
    centres = guide.get("mark_centres", MARK_CENTRES)
    offsets = guide.get("segment_offsets", [list(value) for value in SEGMENT_OFFSETS])

    mark_rows = []
    all_readings = []
    confirmed_mask = np.zeros(proof.shape, dtype=bool)
    contradicted_mask = np.zeros(proof.shape, dtype=bool)
    for name in ("orange", "blue"):
        anchor_x, anchor_y = centres[name]
        readings = []
        for segment, (dx, dy) in zip(SEGMENT_NAMES, offsets, strict=True):
            cx, cy = anchor_x + PATCH_STRIDE * len(readings), anchor_y
            light = _patch_reading(proof, cx, cy)
            units, fraction = decode_gray(None if light is None else light)
            expected = float(np.dot(mothers[name], np.array([dx, dy], dtype=float))) % 1.0
            verdict = _segment_verdict(fraction, expected)
            reading = {
                "screen": name, "segment": segment, "patch_centre": [cx, cy],
                "segment_offset": [dx, dy], "grey_level": None if light is None else rounded(light, 3),
                "quantized_sixteenths": units, "observed_phase_cycles": fraction,
                "mother_phase_cycles": rounded(expected, 6), "verdict": verdict,
            }
            readings.append(reading)
            all_readings.append(reading)
            block = np.s_[cy - PATCH_HALF:cy + PATCH_HALF + 1, cx - PATCH_HALF:cx + PATCH_HALF + 1]
            if verdict == "confirmed":
                confirmed_mask[block] = True
            elif verdict == "contradicted":
                contradicted_mask[block] = True
        segment_verdicts = [row["verdict"] for row in readings]
        if "contradicted" in segment_verdicts:
            mark_verdict = "contradicted"
        elif all(value == "confirmed" for value in segment_verdicts):
            mark_verdict = "confirmed"
        else:
            mark_verdict = "pending"
        mark_rows.append({
            "screen": name, "mark_centre": list(centres[name]), "verdict": mark_verdict,
            "confirmed_segments": segment_verdicts.count("confirmed"),
            "contradicted_segments": segment_verdicts.count("contradicted"),
            "unknown_segments": segment_verdicts.count("unknown"),
        })

    verdicts = {row["screen"]: row["verdict"] for row in mark_rows}
    if all(value == "confirmed" for value in verdicts.values()):
        joint = "confirmed"
    elif any(value == "contradicted" for value in verdicts.values()):
        joint = "excluded"
    else:
        joint = "pending"
    # The side marks retain the mother screens, so they confirm or exclude the
    # shared implementation directions.  The signed main-field orientations and
    # the full-field slow-fringe check can only be jointly confirmed once every
    # mother-screen reading is confirmed; any unknown reading leaves them pending.
    if joint == "confirmed":
        field_status = "confirmed"
        field_reason = "Both mother-screen marks confirm; the signed field directions share these implemented screens."
    elif joint == "excluded":
        field_status = "excluded"
        field_reason = "A mother-screen mark is contradicted, so the signed field directions cannot be jointly confirmed."
    else:
        field_status = "pending"
        field_reason = "An unsupported reading leaves a mother screen unproven; the full-field claim stays pending."
    light, valid = rgb_luma(proof.rgb), proof.valid
    main = np.where(valid, light, np.nan)
    statistics = {
        "confirmed_segments": sum(row["confirmed_segments"] for row in mark_rows),
        "contradicted_segments": sum(row["contradicted_segments"] for row in mark_rows),
        "unknown_segments": sum(row["unknown_segments"] for row in mark_rows),
        "orange_mark": verdicts["orange"], "blue_mark": verdicts["blue"],
        "joint_verdict": joint,
        "slow_fringe_and_signed_directions": field_status,
    }
    return {
        "title": "Transmission re-press receipt",
        "mark_readings": all_readings,
        "registration_marks": mark_rows,
        "field_verdict_reason": field_reason,
        "statistics": statistics,
        "legend": ("Grey patches retain only the sub-cycle phase difference, quantized to sixteenths with half "
                   "steps carrying upward; unsupported patches are unknown. Mother screens at the two side marks "
                   "are confirmed, excluded or kept pending before the signed main-field directions are judged."),
    }, {"main": main, "support": valid, "confirmed": confirmed_mask, "contradicted": contradicted_mask}
