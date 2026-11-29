"""Flask test-client integration for the proofing station."""
import sys
import tempfile

sys.path.insert(0, "/opt/pointwise-env/site-packages")
sys.path.insert(0, "/workspace")

from matfolio.proofing_demo import proof_frames
from matfolio.store import WorkspaceStore
from matfolio.web import create_app


def main():
    with tempfile.TemporaryDirectory() as tmp:
        store = WorkspaceStore(tmp)
        ws = store.create_workspace("proof api", "")
        handles = [store.add_capture(ws["id"], frame) for frame in proof_frames()]
        sheet_id, pass_id, retake_id = (h.id for h in handles)

        app = create_app(tmp)
        client = app.test_client()

        tools = client.get("/api/tools").get_json()["tools"]
        assert "proofing-station" in tools and "proof-receipt" in tools
        assert tools["proof-receipt"]["maximum"] == 2

        # Station preview (unsaved)
        resp = client.post(f"/api/workspaces/{ws['id']}/measure", json={
            "operation": "proofing-station", "captures": [sheet_id],
            "params": {"slow_fringe_limit": 0.8, "grid_step": 0.25},
        })
        assert resp.status_code == 200, resp.get_json()
        report = resp.get_json()["report"]
        assert report["statistics"]["mother_direction_pair_passes"] is False
        assert report["statistics"]["pairs_keeping_blue_mark"] == 0
        assert report["statistics"]["pairs_keeping_orange_mark"] > 0
        assert len(report["orientation_candidates"]) > 100
        rec = report["recommended_orientation"]
        print("recommended:", rec["orange_angle"], rec["blue_angle"], rec["limiting_fringe"])

        # Save the station finding
        resp = client.post(f"/api/workspaces/{ws['id']}/measure", json={
            "operation": "proofing-station", "captures": [sheet_id], "save": True,
            "params": {"slow_fringe_limit": 0.8, "grid_step": 0.25},
        })
        assert resp.status_code == 201, resp.get_json()
        saved = resp.get_json()
        result_id = saved["id"]

        # Re-press receipt against the saved finding (confirming press)
        resp = client.post(f"/api/workspaces/{ws['id']}/measure", json={
            "operation": "proof-receipt", "captures": [sheet_id, pass_id],
            "params": {"proofing_result": result_id},
        })
        assert resp.status_code == 200, resp.get_json()
        receipt = resp.get_json()["report"]
        assert receipt["statistics"]["joint_verdict"] == "confirmed"
        assert receipt["statistics"]["slow_fringe_and_signed_directions"] == "confirmed"

        # Retake press: excluded with one unknown and one contradiction
        resp = client.post(f"/api/workspaces/{ws['id']}/measure", json={
            "operation": "proof-receipt", "captures": [sheet_id, retake_id],
            "params": {"proofing_result": result_id},
        })
        assert resp.status_code == 200, resp.get_json()
        retake_report = resp.get_json()["report"]
        assert retake_report["statistics"]["joint_verdict"] == "excluded"
        assert retake_report["statistics"]["unknown_segments"] == 1
        assert retake_report["statistics"]["contradicted_segments"] == 1
        print("retake:", retake_report["statistics"])

        # Result view renders the new boolean layer
        resp = client.get(f"/api/results/{result_id}/view.png?layer=slow_fringe")
        assert resp.status_code == 200 and resp.mimetype == "image/png"

        # Invalid angle outside the adjustable range is rejected
        resp = client.post(f"/api/workspaces/{ws['id']}/measure", json={
            "operation": "proofing-station", "captures": [sheet_id],
            "params": {"orange_angle": 70.0, "blue_angle": 30.0},
        })
        assert resp.status_code == 400

        # Demo endpoint
        resp = client.post("/api/workspaces/proof-demo", json={})
        assert resp.status_code == 200
        print("API INTEGRATION PASSED")


if __name__ == "__main__":
    main()
