"""Native paper-mat opening ledgers and labelled mount-strip observations."""

from collections import deque

import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import rectangle
from .values import InputError, integer, mapping, sequence, text_value


LABELS = ("A_start", "A_end", "B_start", "B_end")


def box_for(frame, options):
    height, width = frame.shape
    points = options.get("points") or [[width * .17, height * .18], [width * .83, height * .82]]
    ys, xs = rectangle(points, frame.shape)
    return [int(xs.start), int(ys.start), int(xs.stop) - 1, int(ys.stop) - 1]


def box_members(shape, bounds):
    left, top, right, bottom = bounds
    mask = np.zeros(shape, dtype=bool)
    mask[top:bottom + 1, left:right + 1] = True
    return mask, [[left, top], [right, top], [right, bottom], [left, bottom]]


def checked_box(frame, raw):
    left, top, right, bottom = sequence(raw, "Saved detector bounds", 4, 4)
    height, width = frame.shape
    left = integer(left, "Original left", 0, width - 1)
    top = integer(top, "Original top", 0, height - 1)
    right = integer(right, "Original right", left, width - 1)
    bottom = integer(bottom, "Original bottom", top, height - 1)
    return [left, top, right, bottom]


def same_grid(current, reference):
    if current.shape != reference.shape or current.metadata.orientation != reference.metadata.orientation:
        raise InputError("Use the same mat detector grid and orientation.")
    if abs(current.metadata.mm_per_pixel / reference.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use the original spacing of the paper mat.")


def scope_planes(frame, bounds):
    scope, outline = box_members(frame.shape, bounds)
    light, valid = luminance_from_frame(frame)
    return scope, outline, light, scope & valid


def native_pixel(frame, light, x, y):
    valid = bool(frame.valid[y, x])
    return {
        "x": x, "y": y, "original": valid,
        "rgb": frame.rgb[y, x].astype(int).tolist() if valid else None,
        "linear_light": float(light[y, x]) if valid else None,
    }


def colored(mark, channel, threshold):
    data = mark["rgb"]
    if data is None:
        return None
    return data[channel] - max(value for i, value in enumerate(data) if i != channel) >= threshold


def grid_config(bounds, options):
    left, top, right, bottom = bounds
    columns = integer(options.get("grid_columns", 8), "Paper columns", 3, 21)
    rows = integer(options.get("grid_rows", 5), "Paper rows", 3, 21)
    x0 = integer(options.get("grid_left", round(left + .15 * (right - left))), "First original column", left, right)
    y0 = integer(options.get("grid_top", round(top + .14 * (bottom - top))), "First original row", top, bottom)
    sx = integer(options.get("grid_step_x", max(4, (right - x0 - 4) // (columns - 1))), "Column spacing", 2, 160)
    sy = integer(options.get("grid_step_y", max(4, (bottom - y0) // (rows - 1))), "Row spacing", 2, 160)
    if x0 + sx * (columns - 1) + 2 > right or y0 + sy * (rows - 1) > bottom:
        raise InputError("Keep the paper grid and coloured terminal tags inside its original window.")
    gap = integer(options.get("mark_green_gap", 60), "Green coating separation", 1, 240)
    fields = ("grid_columns", "grid_rows", "grid_left", "grid_top", "grid_step_x", "grid_step_y", "mark_green_gap")
    return dict(zip(fields, (columns, rows, x0, y0, sx, sy, gap)))


def cell_value(raw, grid, label):
    x, y = sequence(raw, label, 2, 2)
    return (integer(x, label + " column", 0, grid["grid_columns"] - 1),
            integer(y, label + " row", 0, grid["grid_rows"] - 1))


def sites_config(grid, options):
    x, y = grid["grid_columns"] - 1, grid["grid_rows"] - 1
    outer = min(x, 4)
    default = {"A_start": [0, 0], "A_end": [outer, 0], "B_start": [outer, y], "B_end": [0, y]}
    supplied = mapping(options.get("terminal_cells", default), "Labelled strip ends")
    if set(supplied) != set(LABELS):
        raise InputError("Use both named ends of each strip.")
    terminals = {name: cell_value(supplied[name], grid, name) for name in LABELS}
    if len(set(terminals.values())) != 4:
        raise InputError("Use four different terminal cells.")
    stamp = cell_value(options.get("signed_mat_cell", [x, y - 1]), grid, "Original signature cell")
    if stamp in terminals.values():
        raise InputError("Separate the signature cell from the labelled terminals.")
    return terminals, stamp


def window_options(grid, options):
    x, y = grid["grid_columns"] - 1, grid["grid_rows"] - 1
    side = max(1, x - 2)
    defaults = {"Wide": [[1, 0], [min(3, x - 1), y - 1]], "Display": [[side, 1], [x, y - 1]],
                "Signed": [[side, 1], [x - 1, max(1, y - 2)]]}
    raw = mapping(options.get("openings", defaults), "Candidate mat openings")
    if not raw or len(raw) > 12:
        raise InputError("Provide one to twelve measured opening windows.")
    output = {}
    for label, corners in raw.items():
        name = text_value(label, "Opening name", 40)
        first, last = sequence(corners, "Opening opposite cells", 2, 2)
        a, b = cell_value(first, grid, name), cell_value(last, grid, name)
        left, right = sorted((a[0], b[0]))
        top, bottom = sorted((a[1], b[1]))
        output[name] = [[left, top], [right, bottom]]
    return output


def pixels_for(cell, grid):
    x, y = cell
    return grid["grid_left"] + x * grid["grid_step_x"], grid["grid_top"] + y * grid["grid_step_y"]


def scan(frame, light, grid, terminals, stamp):
    rows = []
    for y in range(grid["grid_rows"]):
        for x in range(grid["grid_columns"]):
            reading = native_pixel(frame, light, *pixels_for((x, y), grid))
            rows.append({**reading, "cell": [x, y], "free": colored(reading, 1, grid["mark_green_gap"])})
    tags = {}
    for label, cell in terminals.items():
        x, y = pixels_for(cell, grid)
        witness = native_pixel(frame, light, x + 2, y)
        tags[label] = {**witness, "cell": list(cell),
                       "label_color_observed": colored(witness, 0 if label.startswith("A") else 2, 60)}
    check = native_pixel(frame, light, *pixels_for(stamp, grid))
    signature = {**check, "cell": list(stamp), "signature_observed": colored(check, 2, 60)}
    return rows, tags, signature


def reach(start, open_cells):
    if start not in open_cells:
        return set()
    seen = {start}
    todo = deque([start])
    while todo:
        x, y = todo.popleft()
        for cell in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
            if cell in open_cells and cell not in seen:
                seen.add(cell)
                todo.append(cell)
    return seen


def measurements(scope, measured, rows, terminals, tags):
    open_cells = {tuple(row["cell"]) for row in rows if row["free"] is True}
    pending = open_cells.copy()
    components = 0
    while pending:
        pending.difference_update(reach(next(iter(pending)), open_cells))
        components += 1
    pairs = {side: terminals[side + "_end"] in reach(terminals[side + "_start"], open_cells) for side in ("A", "B")}
    return {
        "window_pixels": int(scope.sum()), "observed_pixels": int(measured.sum()),
        "original_coverage": share(measured.sum(), scope.sum()), "grid_cells": len(rows),
        "grid_cells_read": sum(row["original"] for row in rows), "actual_free_cells": len(open_cells),
        "free_components": components, "separately_reachable_pairs": sum(pairs.values()),
        "original_labels_read": sum(tag["original"] for tag in tags.values()),
    }, pairs


def opening_parts(openings, rows, stamp):
    result = []
    for name, ((left, top), (right, bottom)) in openings.items():
        cut = [row for row in rows if left <= row["cell"][0] <= right and top <= row["cell"][1] <= bottom]
        result.append({
            "name": name, "corners": openings[name], "grid_area": len(cut),
            "read_grid_area": sum(row["original"] for row in cut),
            "marked_free_cells_cut": sum(row["free"] is True for row in cut),
            "cuts_signed_cell": left <= stamp[0] <= right and top <= stamp[1] <= bottom,
        })
    return result


def planes(scope, measured, light, rows):
    selection = np.zeros(scope.shape, dtype=bool)
    for row in rows:
        if row["free"] is True:
            selection[row["y"], row["x"]] = True
    return {"main": np.where(measured, light, np.nan), "support": measured, "selection": selection,
            "uncertain": scope & ~measured}


def mat_ledger(frame, options):
    bounds = box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    grid = grid_config(bounds, options)
    terminals, stamp = sites_config(grid, options)
    windows = window_options(grid, options)
    rows, tags, sign = scan(frame, light, grid, terminals, stamp)
    statistics, pairs = measurements(scope, measured, rows, terminals, tags)
    label = text_value(options.get("worksheet_label", "Mat reference"), "Opening note", 60)
    guide = {
        "worksheet_label": label, "bounds_xyxy": bounds, "grid": list(frame.shape),
        "orientation": frame.metadata.orientation, "source_scale_mm": frame.metadata.mm_per_pixel, **grid,
        "terminal_cells": {name: list(value) for name, value in terminals.items()}, "signed_mat_cell": list(stamp),
        "openings": windows,
    }
    return {
        "title": "Mat opening ledger", "annotation": outline, "guidance": guide,
        "native_cells": rows, "terminal_tags": tags, "signed_mat_mark": sign,
        "registered_openings": opening_parts(windows, rows, stamp), "separate_terminal_reach": pairs,
        "statistics": statistics,
        "legend": "Records marked paper cells, measured openings and paired terminal labels from the original.",
    }, planes(scope, measured, light, rows)


def mounted_receipt(frame, options):
    guide = options.get("mat_finding")
    if guide:
        if guide.get("grid") != list(frame.shape) or guide.get("orientation") != frame.metadata.orientation:
            raise InputError("Use the same original detector grid as the saved mat.")
        if abs(float(guide.get("source_scale_mm", 0)) / frame.metadata.mm_per_pixel - 1) > .005:
            raise InputError("Use the recorded detector spacing of the original mat.")
    bounds = checked_box(frame, guide["bounds_xyxy"]) if guide else box_for(frame, options)
    scope, outline, light, measured = scope_planes(frame, bounds)
    config = guide or options
    grid = grid_config(bounds, config)
    terminals, stamp = sites_config(grid, config)
    rows, tags, sign = scan(frame, light, grid, terminals, stamp)
    statistics, pairs = measurements(scope, measured, rows, terminals, tags)
    return {
        "title": "Mounted strip receipt", "annotation": outline,
        "native_cells": rows, "terminal_tags": tags, "signed_mat_mark": sign,
        "separate_terminal_reach": pairs, "statistics": statistics,
        "legend": "Reads the separately acquired paper mat and each labelled pair at original locations.",
    }, planes(scope, measured, light, rows)


def native_tab_row(frame, options):
    left, top, right, bottom = box_for(frame, options)
    y = integer(options.get("row", (top + bottom) // 2), "Original tab row", top, bottom)
    scope, outline, light, measured = scope_planes(frame, [left, y, right, y])
    stats = {"window_pixels": int(scope.sum()), "observed_pixels": int(measured.sum()),
             "original_coverage": share(measured.sum(), scope.sum())}
    return {"title": "Native tab sample row", "annotation": outline, "statistics": stats,
            "profile": [native_pixel(frame, light, x, y) for x in range(left, right + 1)],
            "legend": "Shows the actual detector measurements without filling missing cells."}, {
                "main": np.where(measured, light, np.nan), "support": measured, "selection": measured,
                "uncertain": scope & ~measured,
            }
