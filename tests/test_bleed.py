"""Unittest cases for the wet-bleed split-sample planning and strip receipt.

Run with: python -m unittest discover -s tests
"""

import unittest
from io import BytesIO
import tempfile

import numpy as np
from PIL import Image

from matfolio.bleed_plan import build_work_order
from matfolio.bleed_receipt import classify_rgb, bleed_receipt
from matfolio.demo import INK_MARK_SCOPE, INK_MARKS
from matfolio.frame import Frame, Scene
from matfolio.values import InputError
from matfolio.web import create_app

FIVE_MARKS = [
    {"spot": "1", "area_mm2": 2.53, "centre": [100.0, 172.0]},
    {"spot": "2", "area_mm2": 2.53, "centre": [170.0, 172.0]},
    {"spot": "3", "area_mm2": 2.53, "centre": [240.0, 172.0]},
    {"spot": "4", "area_mm2": 2.53, "centre": [310.0, 172.0]},
    {"spot": "5", "area_mm2": 1.49, "centre": [380.0, 172.0]},
]
PLAN_A = [["1", "2"], ["1", "3"], ["4", "5"]]
PLAN_B = [["1"], ["2", "3"], ["4", "5"]]
STRIP_LINE = [[60, 160], [414, 160]]
SLOT_X = [60, 178, 296, 414]
ROW_Y = 160


class ColourRuleTests(unittest.TestCase):
    def test_red_needs_sixty_channel_lead(self):
        self.assertEqual(classify_rgb([210, 150, 150])[0], "red")
        self.assertEqual(classify_rgb([180, 120, 119])[0], "red")
        self.assertEqual(classify_rgb([180, 121, 120])[0], "unread")

    def test_white_needs_every_channel_above_two_hundred(self):
        self.assertEqual(classify_rgb([200, 210, 230])[0], "white")
        self.assertEqual(classify_rgb([199, 230, 230])[0], "unread")

    def test_red_takes_precedence_over_white(self):
        # Meets neither rule cleanly; a strong red lead still wins over white.
        self.assertEqual(classify_rgb([220, 150, 150])[0], "red")


class PlanningTests(unittest.TestCase):
    def test_capacity_floor_and_cap(self):
        report, *_ = build_work_order(FIVE_MARKS, PLAN_A, 1.0)
        by_spot = {row["spot"]: row for row in report["marks"]}
        self.assertEqual([by_spot[str(i)]["available_portions"] for i in range(1, 6)], [2, 2, 2, 2, 1])

    def test_material_shortage_is_rejected(self):
        with self.assertRaises(InputError):
            build_work_order(FIVE_MARKS, PLAN_A, 1.5)

    def test_chosen_plan_is_pareto_optimal_four_singles_six_pairs(self):
        report, *_ = build_work_order(FIVE_MARKS, PLAN_A, 1.0)
        stats = report["statistics"]
        self.assertTrue(stats["pareto_optimal"])
        self.assertEqual((stats["identifiable_single_marks"], stats["identifiable_pairs"]), (4, 6))
        self.assertTrue(stats["identifies_no_bleed"])

    def test_alternative_plan_is_dominated(self):
        report, *_ = build_work_order(FIVE_MARKS, PLAN_B, 1.0)
        stats = report["statistics"]
        self.assertFalse(stats["pareto_optimal"])
        self.assertEqual((stats["identifiable_single_marks"], stats["identifiable_pairs"]), (3, 5))
        self.assertEqual((stats["best_alternative_single_marks"],
                          stats["best_alternative_pairs"]), (4, 6))

    def test_sheet_validation(self):
        with self.assertRaises(InputError):  # mark 5 never sampled
            build_work_order(FIVE_MARKS, [["1", "2"], ["1", "3"], ["4", "2"]], 1.0)
        with self.assertRaises(InputError):  # mark 1 would need three portions
            build_work_order(FIVE_MARKS, [["1", "2"], ["1", "3"], ["1", "4"]], 1.0)
        with self.assertRaises(InputError):  # repeated formula
            build_work_order(FIVE_MARKS, [["1", "2"], ["1", "2"], ["4", "5"]], 1.0)


def strip_frame(statuses):
    rgb = np.full((288, 466, 3), [235, 232, 226], dtype=np.uint8)
    for x, status in zip(SLOT_X, statuses):
        if status == "red":
            rgb[ROW_Y - 4:ROW_Y + 5, x - 4:x + 5] = [210, 90, 80]
        elif status == "white":
            rgb[ROW_Y - 4:ROW_Y + 5, x - 4:x + 5] = [232, 230, 225]
        else:
            rgb[ROW_Y - 4:ROW_Y + 5, x - 4:x + 5] = [120, 150, 125]
    scene = Scene.read({"name": "strip", "orientation": "upright", "light_mode": "reflected",
                        "instrument": "t", "specimen_kind": "strip-receipt",
                        "specimen_part": "mat-field", "mm_per_pixel": .1}, synthetic=True)
    return Frame(rgb, np.ones(rgb.shape[:2], dtype=bool), scene)


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.order, *_ = build_work_order(FIVE_MARKS, PLAN_A, 1.0)

    def read(self, statuses, order=None):
        return bleed_receipt(strip_frame(statuses),
                             {"points": STRIP_LINE, "read_radius": 3,
                              "bleed_order": order or self.order})

    def test_all_white_means_no_bleed_without_reserve(self):
        report = self.read(["white", "white", "white", "unread"])
        self.assertEqual(report["stage"], "initial-only")
        self.assertEqual(report["bleeding_marks"], [])
        self.assertTrue(report["decision"]["usable"])

    def test_reserve_white_names_single_mark(self):
        report = self.read(["white", "white", "red", "white"])
        self.assertEqual(report["stage"], "resolved")
        self.assertEqual(report["bleeding_marks"], ["5"])

    def test_reserve_red_leaves_pair_ambiguity(self):
        report = self.read(["white", "white", "red", "red"])
        self.assertEqual(report["stage"], "ambiguous")
        self.assertFalse(report["decision"]["usable"])
        self.assertEqual(report["remaining_candidates"], [["4"], ["4", "5"]])

    def test_two_mark_branch_resolved_by_reserve_white(self):
        report = self.read(["red", "red", "white", "white"])
        self.assertEqual(report["bleeding_marks"], ["1"])

    def test_two_mark_branch_ambiguous_on_reserve_red(self):
        report = self.read(["red", "red", "white", "red"])
        self.assertEqual(report["stage"], "ambiguous")
        self.assertEqual(report["remaining_candidates"], [["1", "2"], ["1", "3"], ["2", "3"]])

    def test_missing_initial_with_one_shared_reserve_tells_the_group(self):
        report = self.read(["white", "unread", "red", "unread"])
        self.assertEqual(report["stage"], "retake-initial")
        self.assertEqual(report["required_reserve_marks"], ["4"])
        self.assertEqual(report["retake_initial_papers"], [2])

    def test_missing_initial_with_competing_reserves_requires_branch_retake(self):
        report = self.read(["red", "unread", "white", "unread"])
        self.assertEqual(report["stage"], "retake-initial-branch")
        self.assertEqual(report["retake_initial_papers"], [2])
        reserves = {tuple(branch["reserve_marks"]) for branch in report["possible_branches"]}
        self.assertIn((), reserves)
        self.assertIn(("2", "3"), reserves)

    def test_unused_reserve_slot_is_not_read(self):
        report = self.read(["red", "white", "white", "red"])
        self.assertEqual(report["stage"], "initial-only")
        self.assertIsNone(report["reserve_reading"])
        self.assertEqual(report["bleeding_marks"], ["2"])

    def test_contradictory_strip_is_returned(self):
        broken = dict(self.order)
        broken["reserve_policy"] = dict(self.order["reserve_policy"])
        # Reserve {2,3} is disjoint from every white-white-red explanation.
        broken["reserve_policy"]["white,white,red"] = ["2", "3"]
        report = self.read(["white", "white", "red", "red"], order=broken)
        self.assertEqual(report["stage"], "contradiction")
        self.assertEqual(report["statistics"]["solutions"], 0)
        self.assertFalse(report["decision"]["usable"])


class ApiFlowTests(unittest.TestCase):
    def setUp(self):
        self.client = create_app(tempfile.mkdtemp()).test_client()
        self.ws = self.client.post("/api/workspaces/demo", json={}).get_json()["id"]
        captures = self.client.get(f"/api/workspaces/{self.ws}").get_json()["captures"]
        self.stock = next(c["id"] for c in captures
                          if c["measurement"]["specimen_kind"] == "mat-stock")

    def measure(self, body):
        return self.client.post(f"/api/workspaces/{self.ws}/measure", json=body)

    def test_demo_carries_five_marks_with_expected_capacities(self):
        self.assertEqual(len(INK_MARKS), 5)
        order = self.measure({
            "operation": "bleed-work-order", "captures": [self.stock], "save": True,
            "params": {"sample_area_mm2": 1.0, "dark_floor": 0.23, "points": INK_MARK_SCOPE,
                       "initial_sheets": PLAN_A},
        }).get_json()
        self.assertEqual(order["report"]["statistics"]["identifiable_single_marks"], 4)
        self.assertEqual(order["report"]["statistics"]["identifiable_pairs"], 6)

    def _strip_capture(self, statuses):
        rgb = np.full((288, 466, 3), [235, 232, 226], dtype=np.uint8)
        for x, status in zip(SLOT_X, statuses):
            colour = {"red": [210, 90, 80], "white": [232, 230, 225]}.get(status, [120, 150, 125])
            rgb[ROW_Y - 4:ROW_Y + 5, x - 4:x + 5] = colour
        buf = BytesIO()
        Image.fromarray(rgb).save(buf, "PNG")
        buf.seek(0)
        response = self.client.post(
            f"/api/workspaces/{self.ws}/captures",
            data={"photo": (buf, "strip.png"), "name": "wet strip", "mm_per_pixel": "0.1",
                  "orientation": "upright", "light_mode": "reflected",
                  "specimen_kind": "strip-receipt", "specimen_part": "mat-field"},
            content_type="multipart/form-data")
        self.assertEqual(response.status_code, 201)
        return response.get_json()["id"]

    def test_verify_only_unlocks_for_a_unique_solution(self):
        order = self.measure({
            "operation": "bleed-work-order", "captures": [self.stock], "save": True,
            "params": {"sample_area_mm2": 1.0, "dark_floor": 0.23, "points": INK_MARK_SCOPE,
                       "initial_sheets": PLAN_A},
        }).get_json()["report"]
        ambiguous = self.measure({
            "operation": "bleed-receipt", "captures": [self._strip_capture(
                ["white", "white", "red", "red"])], "save": True,
            "params": {"points": STRIP_LINE, "read_radius": 3, "bleed_order": order},
        }).get_json()
        detail = self.client.get(f"/api/results/{ambiguous['id']}").get_json()
        self.assertFalse(detail["review"]["eligibility"]["eligible"])
        blocked = self.client.post(f"/api/results/{ambiguous['id']}/review",
                                   json={"status": "verified", "reviewer": "AB", "revision": 0})
        self.assertEqual(blocked.status_code, 400)

        resolved = self.measure({
            "operation": "bleed-receipt", "captures": [self._strip_capture(
                ["white", "white", "red", "white"])], "save": True,
            "params": {"points": STRIP_LINE, "read_radius": 3, "bleed_order": order},
        }).get_json()
        allowed = self.client.post(f"/api/results/{resolved['id']}/review",
                                   json={"status": "verified", "reviewer": "AB", "revision": 0})
        self.assertEqual(allowed.status_code, 201)
        self.assertTrue(allowed.get_json()["eligibility"]["eligible"])


if __name__ == "__main__":
    unittest.main()
