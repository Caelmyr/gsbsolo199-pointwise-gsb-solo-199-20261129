"""End-to-end checks for the transmission proofing station (isolated, no installed package)."""
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

import numpy as np

from matfolio.proofing import (
    decode_gray, detect_dots, evaluate_unrestricted, proof_receipt, proofing_station, search_orientations,
    wrap_unit,
)
from matfolio.proofing_demo import proof_frames
from matfolio.store import WorkspaceStore

sheet, passing, retake = proof_frames()

# 1. Ruler dot detection -> mother wavevectors
mothers, dots, origins, cells = detect_dots(sheet, {})
expected = {
    "fixed": np.array([3.0, 0.0]),
    "orange": np.array([1.25, 2.5]),
    "blue": np.array([0.25, 2.25]),
}
for name, want in expected.items():
    got = mothers[name]
    assert np.allclose(got, want), (name, got, want)
print("mothers:", {k: v.tolist() for k, v in mothers.items()})
print("dots:", dots)

# 2. Orientation search
candidates, limit, orange0, blue0, grid_total = search_orientations(mothers, {})
assert grid_total == 161 * 133, grid_total
assert candidates, "expected feasible candidates"
both = [c for c in candidates if c["orange_mark_kept"] and c["blue_mark_kept"]]
orange_kept = [c for c in candidates if c["orange_mark_kept"]]
blue_kept = [c for c in candidates if c["blue_mark_kept"]]
print("feasible:", len(candidates), "orange-mark kept:", len(orange_kept),
      "blue-mark kept:", len(blue_kept), "both:", len(both))
assert orange_kept and not blue_kept and not both
rec = candidates[0]
print("recommended:", rec)
assert rec["orange_mark_kept"] and not rec["blue_mark_kept"]
assert rec["minimum_cycles_per_unit"] >= 0.8

# original mother angle pair must fail the slow fringe rule (the blue mother
# angle even lies outside the adjustable 15-48 degree range)
at_origin = evaluate_unrestricted(mothers, orange0, blue0, 0.8)
print("at mother angles:", at_origin["minimum_cycles_per_unit"], at_origin["limiting_fringe"], at_origin["passes"])
assert not at_origin["passes"] and at_origin["minimum_cycles_per_unit"] < 0.8

# 3. Full station report + rendered planes
report, arrays = proofing_station(sheet, {})
assert arrays["main"].shape == sheet.shape and arrays["support"].shape == sheet.shape
assert arrays["slow_fringe"].dtype == bool
assert not arrays["slow_fringe"].any(), "a feasible signed choice must show no sub-limit fringe pixels"
assert np.isfinite(arrays["main"][arrays["support"]]).all()
print("station stats:", report["statistics"])
assert report["statistics"]["pairs_keeping_blue_mark"] == 0
assert report["statistics"]["pairs_keeping_orange_mark"] > 0
assert report["statistics"]["mother_direction_pair_passes"] is False

# explicit signed angle inside the ranges must be honored
signed_report, signed_arrays = proofing_station(
    sheet, {"orange_angle": rec["orange_angle"], "blue_angle": rec["blue_angle"]})
assert signed_report["signed_orientation"]["passes"]

# 4. Grey quantization incl. half-step carrying upward and wrap to a cycle
cases = [(0, 0), (8, 1), (16, 1), (24, 2), (240, 15), (248, 15), (120, 8), (128, 8)]
for grey, units in cases:
    got_units, fraction = decode_gray(grey)
    assert got_units == units, (grey, got_units, units)
    assert fraction == units / 16.0
print("quantization ok; wrap(0.5):", wrap_unit(0.5), "wrap(-0.5):", wrap_unit(-0.5))
assert wrap_unit(0.5) == 0.5 and wrap_unit(-0.5) == 0.5
assert decode_gray(None) == (None, None)

# 5. Re-press receipt: confirming press fully confirmed, using a real store binding
with tempfile.TemporaryDirectory() as tmp:
    store = WorkspaceStore(tmp)
    ws = store.create_workspace("proof test", "")
    sheet_handle = store.add_capture(ws["id"], sheet)
    pass_handle = store.add_capture(ws["id"], passing)
    retake_handle = store.add_capture(ws["id"], retake)
    saved = store.create_result(ws["id"], "proofing-station", [sheet_handle], {}, report, arrays)
    options = {"proofing_result": saved.id}

    pass_report, pass_arrays = proof_receipt(store, sheet, passing, options)
    print("pass press:", pass_report["statistics"])
    assert pass_report["statistics"]["joint_verdict"] == "confirmed"
    assert pass_report["statistics"]["confirmed_segments"] == 6
    assert pass_arrays["confirmed"].sum() > 0 and not pass_arrays["contradicted"].any()
    for row in pass_report["mark_readings"]:
        assert row["verdict"] == "confirmed", row

    retake_report, retake_arrays = proof_receipt(store, sheet, retake, options)
    print("retake press:", retake_report["statistics"])
    stats = retake_report["statistics"]
    assert stats["unknown_segments"] == 1 and stats["contradicted_segments"] == 1
    assert stats["orange_mark"] == "pending" and stats["blue_mark"] == "contradicted"
    assert stats["joint_verdict"] == "excluded"
    assert retake_arrays["contradicted"].sum() > 0
    for row in retake_report["mark_readings"]:
        print(" ", row["screen"], row["segment"], row["grey_level"], row["quantized_sixteenths"], row["verdict"])

# 6. Guidance-only path (no store id) still works
guide_report, _ = proof_receipt(None, sheet, passing, {"proofing_guidance": report["guidance"]})
assert guide_report["statistics"]["joint_verdict"] == "confirmed"
print("ALL CHECKS PASSED")
