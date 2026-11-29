"""Split-sample wet-bleed work orders for native mat stock ink marks.

An ink mark (a "spot") may or may not bleed when dampened. At most two marks
bleed. Each trial sheet is made from one or two spot portions; it turns red if
any of its marks bleeds and stays white otherwise. Three initial sheets are
prepared first. One reserve sheet, chosen only after the initial readings, can
use the remaining portion of any mark that originally yielded two portions.
"""

from itertools import combinations

from .values import InputError, integer, mapping, rounded, sequence, value_range

MAX_SHEET_SPOTS = 2
INITIAL_SHEET_COUNT = 3
STRIP_POSITIONS = 4  # initial sheets 1-3 from the left, reserve sheet at the right.
MAX_BLEED_MARKS = 2
MAX_PORTIONS = 2


def _natural(key):
    text = str(key)
    digits = "".join(ch for ch in text if ch.isdigit())
    return (0, int(digits), text) if digits else (1, 0, text)


def spot_table(payload):
    """Validate the Native mat stock marks table and attach portion capacities."""
    rows = sequence(payload, "Original mark table", 4, 8)
    marks = {}
    seen_centres = set()
    for raw in rows:
        record = mapping(raw, "Original mark")
        spot = str(record.get("spot", "")).strip()
        if not spot:
            raise InputError("Every original mark needs its original number.")
        if spot in marks:
            raise InputError(f"Original mark {spot} is listed twice.")
        area = value_range(record.get("area_mm2"), f"Mark {spot} measured area", 0.0001, 100000.0)
        position = record.get("centre")
        centre = sequence(position, f"Mark {spot} position", 2, 2)
        centre = (rounded(centre[0], 3), rounded(centre[1], 3))
        if centre in seen_centres:
            raise InputError(f"Mark {spot} shares its measured centre with another mark.")
        seen_centres.add(centre)
        bounds = record.get("bounds")
        if bounds is not None:
            sequence(bounds, f"Mark {spot} bounds", 4, 4)
        marks[spot] = {"spot": spot, "area_mm2": rounded(area, 5), "centre": list(centre),
                       "bounds": list(bounds) if bounds is not None else None,
                       "patch": record.get("patch")}
    return marks


def capacities(marks, sample_area):
    portion = value_range(sample_area, "Split-sample portion area (mm²)", 0.001, 100000.0)
    result = {}
    for spot, record in marks.items():
        available = min(MAX_PORTIONS, int(record["area_mm2"] // portion))
        if available < 1:
            raise InputError(
                f"Mark {spot} only measures {record['area_mm2']:g} mm², which cannot yield one "
                f"{portion:g} mm² portion. Reduce the portion area or remove this mark."
            )
        result[spot] = available
    return result, portion


def _as_spot_set(value, marks, label):
    items = sequence(value, label, 1, MAX_SHEET_SPOTS)
    chosen = []
    for item in items:
        spot = str(item)
        if spot not in marks:
            raise InputError(f"{label} references unknown original mark {spot}.")
        chosen.append(spot)
    if len(set(chosen)) != len(chosen):
        raise InputError(f"{label} cannot list the same original mark twice.")
    return frozenset(chosen)


def validate_sheets(payload, marks, caps):
    """Validate the three initial trial sheets against measured material."""
    rows = sequence(payload, "Initial split-sample sheets", INITIAL_SHEET_COUNT, INITIAL_SHEET_COUNT)
    sheets = []
    usage = {spot: 0 for spot in marks}
    for index, raw in enumerate(rows, start=1):
        sheet = _as_spot_set(raw, marks, f"Initial sheet {index}")
        if sheet in sheets:
            raise InputError("The three initial sheet formulas must not repeat.")
        sheets.append(sheet)
        for spot in sheet:
            usage[spot] += 1
            if usage[spot] > caps[spot]:
                raise InputError(
                    f"Mark {spot} has only {caps[spot]} portion(s); the initial sheets request more."
                )
    covered = set().union(*sheets)
    if covered != set(marks):
        missing = sorted(set(marks) - covered, key=_natural)
        raise InputError("Every selected mark must be sampled; missing: " + ", ".join(missing))
    return sheets, usage


def _initial_signature(truth, sheets):
    return tuple(bool(truth & sheet) for sheet in sheets)


def _all_truths(spots):
    yield frozenset()
    for spot in spots:
        yield frozenset([spot])
    for pair in combinations(spots, 2):
        yield frozenset(pair)


def reserve_options(spots, usage, caps):
    """Reserve sheets (1-2 marks) that only consume leftover material."""
    options = [None]
    for size in (1, 2):
        for combo in combinations(spots, size):
            if all(usage[spot] < caps[spot] for spot in combo):
                options.append(frozenset(combo))
    return options


def _refinement(members, reserve):
    cells = {}
    for truth in members:
        key = None if reserve is None else bool(truth & reserve)
        cells.setdefault(key, set()).add(truth)
    zero = single = pair = 0
    named = []
    for cell in cells.values():
        if len(cell) == 1:
            truth = next(iter(cell))
            named.append(truth)
            if len(truth) == 0:
                zero += 1
            elif len(truth) == 1:
                single += 1
            else:
                pair += 1
    return zero, single, pair, named


def _pareto(options):
    front = []
    for candidate in options:
        score = candidate[:3]
        dominated = any(
            other is not candidate
            and all(other[i] >= score[i] for i in range(3))
            and any(other[i] > score[i] for i in range(3))
            for other in options
        )
        if not dominated:
            front.append(candidate)
    return front


def analyze(marks, caps, sheets, usage):
    """Return every reachable initial reading and the Pareto reserve choices."""
    spots = tuple(marks)
    groups = {}
    for truth in _all_truths(spots):
        groups.setdefault(_initial_signature(truth, sheets), set()).add(truth)
    reserves = reserve_options(spots, usage, caps)
    branches = {}
    frontier = {(0, 0, 0): {}}
    for signature in sorted(groups, key=lambda value: (sum(value), value)):
        members = groups[signature]
        choices = []
        for reserve in reserves:
            zero, single, pair, named = _refinement(members, reserve)
            choices.append((zero, single, pair, reserve, named))
        local_front = _pareto(choices)
        branches[signature] = {
            "initial_reading": list(signature),
            "candidate_marks": [sorted(truth, key=_natural) for truth in
                                sorted(members, key=lambda value: (len(value), sorted(value, key=_natural)))],
            "reserve_choices": [
                {"reserve_marks": sorted(reserve, key=_natural) if reserve else [],
                 "identifies_none": zero, "identifies_single": single, "identifies_pair": pair,
                 "identified_marks": [sorted(truth, key=_natural) for truth in named]}
                for zero, single, pair, reserve, named in local_front
            ],
        }
        combined = {}
        for (total_z, total_s, total_p), policy in frontier.items():
            for zero, single, pair, reserve, _ in local_front:
                key = (total_z + zero, total_s + single, total_p + pair)
                updated = dict(policy)
                updated[signature] = reserve
                previous = combined.get(key)
                if previous is None:
                    combined[key] = updated
        frontier = {
            key: policy for key, policy in combined.items()
            if not any(other != key and all(other[i] >= key[i] for i in range(3))
                            and any(other[i] > key[i] for i in range(3))
                       for other in combined)
        }
    return branches, frontier


def recommended_policies(frontier):
    """Policies on the plan-level Pareto frontier, richest score first."""
    policies = []
    for (zero, single, pair), policy in sorted(
        frontier.items(), key=lambda item: (item[0][1], item[0][2], item[0][0]), reverse=True
    ):
        policies.append({
            "identifies_none": zero, "identifies_single": single, "identifies_pair": pair,
            "reserve_by_reading": {
                ",".join("red" if flag else "white" for flag in signature):
                    (sorted(reserve, key=_natural) if reserve else [])
                for signature, reserve in policy.items()
            },
        })
    return policies


def _feasible_sheet_designs(spots, caps):
    """All distinct triples of one/two-spot sheets that fit the material and cover every mark."""
    formulas = [frozenset(combo) for size in (1, 2) for combo in combinations(spots, size)]
    designs = []
    for triple in combinations(formulas, INITIAL_SHEET_COUNT):
        used = {spot: 0 for spot in spots}
        for sheet in triple:
            for spot in sheet:
                used[spot] += 1
        if all(used[spot] <= caps[spot] for spot in spots) and set().union(*triple) == set(spots):
            designs.append(list(triple))
    return designs


def build_work_order(marks_payload, sheets_payload, sample_area):
    marks = spot_table(marks_payload)
    caps, portion = capacities(marks, sample_area)
    sheets, usage = validate_sheets(sheets_payload, marks, caps)
    branches, frontier = analyze(marks, caps, sheets, usage)
    best = max(frontier, key=lambda key: (key[1], key[2], key[0]))
    policy = frontier[best]
    reserves = reserve_options(tuple(marks), usage, caps)
    # A work order is rejected if another feasible sheet design raises one of the
    # two identification counts without lowering the other.
    alternative_sheets = [
        candidate for candidate in _feasible_sheet_designs(tuple(marks), caps)
        if candidate != sheets
    ]
    best_alt = None
    for candidate in alternative_sheets:
        candidate_usage = {spot: 0 for spot in marks}
        for sheet in candidate:
            for spot in sheet:
                candidate_usage[spot] += 1
        _, candidate_frontier = analyze(marks, caps, candidate, candidate_usage)
        candidate_best = max(candidate_frontier, key=lambda key: (key[1], key[2], key[0]))
        if best_alt is None or (candidate_best[1], candidate_best[2]) > (best_alt[1], best_alt[2]):
            best_alt = candidate_best
    dominated = best_alt is not None and (
        (best_alt[1] > best[1] and best_alt[2] >= best[2])
        or (best_alt[2] > best[2] and best_alt[1] >= best[1])
    )
    report = {
        "title": "Split-sample wet bleed work order",
        "sample_area_mm2": rounded(portion, 5),
        "marks": [
            {**marks[spot], "available_portions": caps[spot],
             "initial_portions_used": usage[spot], "remaining_portions": caps[spot] - usage[spot]}
            for spot in sorted(marks, key=_natural)
        ],
        "initial_sheets": [sorted(sheet, key=_natural) for sheet in sheets],
        "reserve_options": [sorted(option, key=_natural) for option in reserves if option is not None],
        "branches": [branches[signature] for signature in
                     sorted(branches, key=lambda value: (sum(value), value))],
        "reserve_policy": {
            ",".join("red" if flag else "white" for flag in signature):
                (sorted(reserve, key=_natural) if reserve else [])
            for signature, reserve in policy.items()
        },
        "recommended_policies": recommended_policies(frontier),
        "statistics": {
            "selected_marks": len(marks),
            "identifiable_single_marks": best[1],
            "identifiable_pairs": best[2],
            "identifies_no_bleed": bool(best[0]),
            "pareto_optimal": not dominated,
            "best_alternative_single_marks": best_alt[1] if best_alt else best[1],
            "best_alternative_pairs": best_alt[2] if best_alt else best[2],
            "reserve_strip_options": len([option for option in reserves if option is not None]),
        },
        "legend": "Portion capacity is the measured mark area divided by the portion area, floored and capped at two.",
    }
    return report, marks, caps, sheets, usage, branches, policy


def _policy_lookup(policy_payload):
    raw = mapping(policy_payload, "Conditional reserve policy")
    policy = {}
    for key, reserve in raw.items():
        words = sequence(key.split(","), "Initial reading key", 1, 8)
        if any(word.strip() not in ("red", "white") for word in words):
            raise InputError("Initial reading keys must be red/white words separated by commas.")
        signature = tuple(1 if word.strip() == "red" else 0 for word in words)
        spots = sequence(reserve, f"Reserve for {key}", 0, 2)
        policy[signature] = frozenset(str(spot) for spot in spots)
    return policy

def parse_saved_work_order(report):
    """Read back a saved work order for the strip receipt step."""
    data = mapping(report, "Saved work order")
    marks = spot_table(data.get("marks"))
    raw_marks = {str(record.get("spot")): record for record in
                 sequence(data.get("marks"), "Saved mark table", 4, 8)}
    sheets = [frozenset(row) for row in sequence(
        data.get("initial_sheets"), "Saved initial sheets", INITIAL_SHEET_COUNT, INITIAL_SHEET_COUNT)]
    caps = {
        spot: integer(raw_marks[spot].get("available_portions"), f"Mark {spot} portions", 1, MAX_PORTIONS)
        for spot in marks
    }
    usage = {
        spot: integer(raw_marks[spot].get("initial_portions_used", 0), f"Mark {spot} used portions", 0, MAX_PORTIONS)
        for spot in marks
    }
    policy = _policy_lookup(data.get("reserve_policy", {}))
    reachable = {_initial_signature(truth, sheets) for truth in _all_truths(tuple(marks))}
    missing_policy = reachable - set(policy)
    if missing_policy:
        raise InputError("The saved work order is missing reserve instructions for an initial reading.")
    for spot in marks:
        if usage[spot] < 0 or usage[spot] > caps[spot]:
            raise InputError(f"The saved portion counts for mark {spot} are inconsistent.")
    for signature, reserve in policy.items():
        if len(signature) != INITIAL_SHEET_COUNT or any(spot not in marks for spot in reserve):
            raise InputError("The saved reserve policy references unknown marks or readings.")
        if any(usage[spot] >= caps[spot] for spot in reserve):
            raise InputError("A saved reserve strip has no remaining material for one of its marks.")
    return marks, caps, sheets, usage, policy, value_range(
        data.get("sample_area_mm2"), "Saved portion area", 0.001, 100000.0)
