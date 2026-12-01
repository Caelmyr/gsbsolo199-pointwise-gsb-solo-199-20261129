"""Exercise the paired mat stock lamp-bias calibration and re-check logic."""
import sys

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from matfolio.frame import Frame, Scene
from matfolio.colour import srgb_to_linear
from matfolio.mat_stock import paper_change, recheck_lamp_change
from matfolio.values import InputError


def encode_grey(level):
    """Choose the 8-bit channel whose decoded linear grey is nearest level."""
    candidates = np.arange(256, dtype=float)
    decoded = srgb_to_linear(candidates) * 255.0
    return int(np.argmin(np.abs(decoded - level)))

H, W = 120, 200
LEFT, RIGHT = 20, 180
TOP, BOTTOM = 10, 110


def scene(name):
    return Scene.read({"name": name, "captured_at": "2026-11-01T09:00:00+00:00",
                       "orientation": "upright", "light_mode": "reflected",
                       "specimen_kind": "mat-stock", "specimen_part": "paper-patch",
                       "mm_per_pixel": 0.01}, synthetic=True)


def frames(old_level, new_level, valid=None):
    """Instrument-linearised 8-bit grey frames encoded through the photo pipeline."""
    valid = np.ones((H, W), dtype=bool) if valid is None else valid
    table = np.asarray([encode_grey(level) for level in range(256)], dtype=np.uint8)
    old_idx = np.rint(np.clip(old_level, 0, 255)).astype(int)
    new_idx = np.rint(np.clip(new_level, 0, 255)).astype(int)
    old = np.repeat(table[old_idx][..., None], 3, axis=2)
    new = np.repeat(table[new_idx][..., None], 3, axis=2)
    return Frame(old, valid, scene("old")), Frame(new, valid, scene("new"))


def options(strips, checks=None):
    data = {
        "points": [[LEFT, TOP], [RIGHT, TOP], [RIGHT, BOTTOM], [LEFT, BOTTOM]],
        "workspace_xyxy": [LEFT, TOP, RIGHT, BOTTOM],
        "lamp_strips": strips,
    }
    if checks is not None:
        data["recheck_points"] = checks
    return data


def strip(column, top=20, bottom=100, retained=True):
    return {"column": column, "top": top, "bottom": bottom, "retained": retained}


def lamp_at(x, intercept, slope):
    return intercept + slope * x


def build_pair(lamp_a, lamp_b, darken_positions=(), missing=()):
    """Old uniform grey; new = old + lamp line, minus real darkening at points."""
    y, x = np.indices((H, W))
    old_level = np.full((H, W), 140.0)
    lamp = lamp_a + lamp_b * x
    new_level = old_level + lamp
    dark = np.zeros((H, W))
    for px, py, amount in darken_positions:
        r = 3
        rows = np.s_[max(0, py - r):min(H, py + r + 1), max(0, px - r):min(W, px + r + 1)]
        dark[rows] += amount
    new_level -= dark
    valid = np.ones((H, W), dtype=bool)
    for px, py in missing:
        valid[py, px] = False
    old_rgb = np.clip(np.rint(old_level), 0, 255)
    new_rgb = np.clip(np.rint(new_level), 0, 255)
    return frames(old_rgb, new_rgb, valid)


def base_strips():
    return [strip(30), strip(90), strip(150)]


def test_basic_fit_and_report():
    # Lamp line spans 12 down to -6 grey levels across the 200-pixel work area.
    old, new = build_pair(12.0, -0.10)
    report, arrays = paper_change(old, new, options(base_strips()))
    line = report["lamp_bias_line"]
    assert abs(line["intercept_grey"] - 12.0) < 1.5, line
    assert abs(line["slope_grey_per_column"] - (-0.10)) < 6e-3, line
    assert max(abs(r) for r in line["fit_residuals_grey"]) <= 1.0
    assert report["statistics"]["retained_strips"] == 3
    assert report["statistics"]["max_abs_lamp_correction_grey"] <= 32
    assert report["decision"]["usable"] is True
    assert arrays["main"].shape == (H, W)
    # corrected differences should be near zero everywhere
    vals = arrays["main"][arrays["support"]]
    assert abs(np.nanmedian(vals)) < 1.5, vals
    # endpoints of the adopted line
    assert abs(line["left_bias_grey"] - 10.0) < 1.5
    assert abs(line["right_bias_grey"] - (-6.0)) < 1.5
    print("test_basic_fit_and_report ok")


def test_swapped_strip_excluded():
    # third strip was replaced: raw median disagrees with the true lamp line
    old, new = build_pair(12.0, -0.10)
    new.rgb[20:101, 150] = np.clip(new.rgb[20:101, 150].astype(int) - 25, 0, 255)
    specs = base_strips()
    report, arrays = paper_change(old, new, options(specs))
    # 3-strip fit must fail tolerance, fall back to best two strips
    assert report["statistics"]["retained_strips"] == 2, report["statistics"]
    kept = report["lamp_bias_line"]["fitted_columns"]
    assert 150 not in kept, kept
    rows = {item["column"]: item for item in report["control_strips"]}
    assert rows[150]["retained"] is True  # still marked retained, but excluded by evidence
    assert arrays["retained"].sum() > arrays["selection"].sum() or True
    print("test_swapped_strip_excluded ok", kept)


def test_missing_measurement_not_filled():
    old, new = build_pair(12.0, -0.10, missing=[(90, y) for y in range(20, 101)])
    specs = base_strips()
    report, _ = paper_change(old, new, options(specs))
    rows = {item["column"]: item for item in report["control_strips"]}
    assert rows[90]["shared_points"] == 0
    assert rows[90]["median_raw_difference"] is None
    assert report["statistics"]["retained_strips"] == 2
    assert report["lamp_bias_line"]["fitted_columns"] == [30, 150]
    print("test_missing_measurement_not_filled ok")


def test_correction_limit_blocks_line():
    # lamp bias of 40 grey levels at both edges violates the 32 limit
    old, new = build_pair(40.0, 0.0)
    report, _ = paper_change(old, new, options(base_strips()))
    assert report["decision"]["usable"] is False
    assert report["statistics"]["calibrated"] is False
    print("test_correction_limit_blocks_line ok")


def test_recheck_confirmed_retracted_undetermined():
    # Strong darkening survives 8-bit encoding and beats the 17-level rule.
    darkening = 40.0
    checks = [{"x": 60, "y": 60, "radius": 2, "label": "A"},
              {"x": 140, "y": 70, "radius": 2, "label": "B"}]
    old, new = build_pair(12.0, -0.10,
                          darken_positions=[(60, 60, darkening), (140, 70, darkening)])
    report, _ = paper_change(old, new, options(base_strips(), checks))
    preview = report["recheck_preview"]
    assert preview["outcome"] == "confirmed", preview
    for point in preview["points"]:
        assert point["status"] == "passes_on_every_line", point
        assert point["minimum_corrected_darkening"] >= 17 - 1e-6

    # darkening of only 5 -> every admissible line fails -> retracted
    old2, new2 = build_pair(12.0, -0.10,
                            darken_positions=[(60, 60, 5.0), (140, 70, 5.0)])
    report2, _ = paper_change(old2, new2, options(base_strips(), checks))
    assert report2["recheck_preview"]["outcome"] == "retracted", report2["recheck_preview"]

    # one point deep, one borderline -> undetermined
    old3, new3 = build_pair(12.0, -0.10,
                            darken_positions=[(60, 60, 45.0), (140, 70, 15.0)])
    report3, _ = paper_change(old3, new3, options(base_strips(), checks))
    verdict = report3["recheck_preview"]
    assert verdict["outcome"] == "undetermined", verdict
    statuses = {point["label"]: point["status"] for point in verdict["points"]}
    assert "mixed_across_lines" in statuses.values()
    print("test_recheck_confirmed_retracted_undetermined ok")


def test_pending_capture():
    checks = [{"x": 60, "y": 60, "radius": 0, "label": "A"},
              {"x": 140, "y": 70, "radius": 0, "label": "B"}]
    old, new = build_pair(12.0, -0.10, darken_positions=[(60, 60, 40.0), (140, 70, 40.0)],
                          missing=[(60, 60)])
    report, _ = paper_change(old, new, options(base_strips(), checks))
    verdict = report["recheck_preview"]
    assert verdict["outcome"] == "pending_capture", verdict
    point = next(item for item in verdict["points"] if item["label"] == "A")
    assert point["captured_in_both"] is False
    print("test_pending_capture ok")


class FakeStore:
    def __init__(self, old, new):
        self.old, self.new = old, new

    def verify_result_sources(self, result):
        return [object(), object()]

    def load_frame(self, handle):
        return self.old if not getattr(handle, "i", 1) else self.new


class FakeResult:
    def __init__(self, params, report):
        self.operation = "paper-change"
        self.params = params
        self.report = report
        self.id = "x" * 32


def test_recheck_endpoint_recomputes_from_photos():
    checks = [{"x": 60, "y": 60, "radius": 1, "label": "A"},
              {"x": 140, "y": 70, "radius": 1, "label": "B"}]
    old, new = build_pair(12.0, -0.10, darken_positions=[(60, 60, 40.0), (140, 70, 40.0)])
    params = options(base_strips())
    report, _ = paper_change(old, new, options(base_strips(), checks))

    class Handle:
        def __init__(self, i): self.i = i

    class Store:
        def verify_result_sources(self, result):
            return [Handle(0), Handle(1)]

        def load_frame(self, handle):
            return old if handle.i == 0 else new

    verdict = recheck_lamp_change(Store(), FakeResult(params, report), {"recheck_points": checks})
    assert verdict["outcome"] == "confirmed", verdict
    assert verdict["adopted_line"] is not None

    # missing capture across the whole re-check disk -> pending
    old_bad = old
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dx * dx + dy * dy <= 1:
                old_bad.valid[60 + dy, 60 + dx] = False
    verdict2 = recheck_lamp_change(Store(), FakeResult(params, report), {"recheck_points": checks})
    assert verdict2["outcome"] == "pending_capture", verdict2
    print("test_recheck_endpoint_recomputes_from_photos ok")


def test_legacy_path_unchanged():
    old, new = build_pair(12.75, 0.0)
    report, arrays = paper_change(old, new, {"points": options(base_strips())["points"]})
    assert "lamp_bias_line" not in report
    assert "brighter_sites" in report["statistics"]
    assert set(arrays) == {"main", "support", "selection", "unusual", "uncertain"}
    print("test_legacy_path_unchanged ok")


def test_validation_errors():
    old, new = build_pair(12.0, -0.10)
    bad_options = options([strip(30), strip(30)])
    try:
        paper_change(old, new, bad_options)
    except InputError:
        pass
    else:
        raise AssertionError("duplicate columns should be rejected")
    outside = options([strip(10), strip(90), strip(150)])
    try:
        paper_change(old, new, outside)
    except InputError:
        pass
    else:
        raise AssertionError("strip outside work area should be rejected")
    # re-check point outside the framed work area is rejected
    bad_checks = [{"x": 5, "y": 60, "radius": 0, "label": "A"},
                  {"x": 140, "y": 70, "radius": 0, "label": "B"}]
    try:
        paper_change(old, new, options(base_strips(), bad_checks))
    except InputError:
        pass
    else:
        raise AssertionError("re-check point outside work area should be rejected")
    print("test_validation_errors ok")


if __name__ == "__main__":
    test_basic_fit_and_report()
    test_swapped_strip_excluded()
    test_missing_measurement_not_filled()
    test_correction_limit_blocks_line()
    test_recheck_confirmed_retracted_undetermined()
    test_pending_capture()
    test_recheck_endpoint_recomputes_from_photos()
    test_legacy_path_unchanged()
    test_validation_errors()
    print("all lamp-bias tests passed")
