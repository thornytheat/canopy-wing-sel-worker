"""Integration tests for CLI commands and pure stdlib HTTP JSON API."""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from canopy_wing_sel.cli import main as cli_main
from canopy_wing_sel.flare_replay.service import BASE_WINDOW_END, BASE_WINDOW_START
from canopy_wing_sel.http_api import create_server


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if body is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


class TestApiAndCli(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self._db_path = str(Path(self._tmpdir.name) / "api_test.sqlite3")
        self._server = create_server("127.0.0.1", 0, db_path=self._db_path)
        self._port = self._server.server_address[1]
        self._base = f"http://127.0.0.1:{self._port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self._thread.start()

    def tearDown(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._server.pipeline.close()
        self._thread.join(timeout=2)
        self._tmpdir.cleanup()

    def test_healthz_and_routes_endpoints(self) -> None:
        code_h, health = _http_json(f"{self._base}/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["service"], "canopy_wing_sel")

        code_r, routes = _http_json(f"{self._base}/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/dropzone/canopies/rank", paths)
        self.assertIn("/dropzone/rigging", paths)
        self.assertIn("/dropzone/shards/retract", paths)
        self.assertIn("/dropzone/rules", paths)

    def test_rank_endpoint_idempotency_and_rigging_inspection(self) -> None:
        payload = {
            "batch_id": "http-batch-01",
            "window_start_sec": BASE_WINDOW_START,
            "window_end_sec": BASE_WINDOW_END,
            "microbatch_size": 2,
            "apply_training_step": True,
            "records": [
                {
                    "sortie_id": "HTTP-1",
                    "dropzone_code": "DZ-NORTH",
                    "shard_id": "SHARD-HTTP-1",
                    "slot_seq": 1,
                    "timestamp_sec": BASE_WINDOW_START + 25,
                    "canopy_sku": "SAB-150",
                    "jumper_tier": "LICENSE_B",
                    "jump_count": 210,
                    "exit_weight_lb": 198.0,
                    "canopy_area_sqft": 150.0,
                    "aspect_ratio": 2.48,
                    "surface_wind_kt": 8.0,
                    "surface_gust_kt": 12.0,
                    "aloft_shear_kt": 5.0,
                    "target_preference": 0.85,
                },
                {
                    "sortie_id": "HTTP-2",
                    "dropzone_code": "DZ-NORTH",
                    "shard_id": "SHARD-HTTP-1",
                    "slot_seq": 2,
                    "timestamp_sec": BASE_WINDOW_START + 30,
                    "canopy_sku": "VLX-096",
                    "jumper_tier": "PRO_SWOOP",
                    "jump_count": 900,
                    "exit_weight_lb": 212.0,
                    "canopy_area_sqft": 96.0,
                    "aspect_ratio": 2.84,
                    "surface_wind_kt": 11.0,
                    "surface_gust_kt": 18.0,
                    "aloft_shear_kt": 7.0,
                    "target_preference": 1.0,
                },
            ],
        }
        code1, res1 = _http_json(f"{self._base}/dropzone/canopies/rank", method="POST", body=payload)
        self.assertEqual(code1, 200)
        self.assertFalse(res1["idempotent_replay"])
        self.assertEqual(len(res1["ranked_candidates"]), 2)

        code2, res2 = _http_json(f"{self._base}/dropzone/canopies/rank", method="POST", body=payload)
        self.assertEqual(code2, 200)
        self.assertTrue(res2["idempotent_replay"])
        self.assertEqual(res2["checkpoint_version"], res1["checkpoint_version"])

        code_g, rigging = _http_json(f"{self._base}/dropzone/rigging")
        self.assertEqual(code_g, 200)
        self.assertEqual(rigging["overview"]["total_receipts"], 1)
        self.assertIn("SHARD-HTTP-1", rigging["overview"]["active_shards"])

    def test_rank_retry_with_changed_sensor_fault_returns_409(self) -> None:
        payload = {
            "batch_id": "http-conflict-01",
            "records": [
                {
                    "sortie_id": "CF-1", "dropzone_code": "DZ-NORTH", "shard_id": "SHARD-CF",
                    "slot_seq": 1, "timestamp_sec": BASE_WINDOW_START + 20, "canopy_sku": "SAB-150",
                    "jumper_tier": "LICENSE_B", "jump_count": 210, "exit_weight_lb": 198.0,
                    "canopy_area_sqft": 150.0, "aspect_ratio": 2.48, "surface_wind_kt": 8.0,
                    "surface_gust_kt": 12.0, "aloft_shear_kt": 5.0, "sensor_fault": False,
                }
            ],
        }
        code1, _ = _http_json(f"{self._base}/dropzone/canopies/rank", method="POST", body=payload)
        self.assertEqual(code1, 200)

        changed = json.loads(json.dumps(payload))
        changed["records"][0]["sensor_fault"] = True
        code2, err = _http_json(f"{self._base}/dropzone/canopies/rank", method="POST", body=changed)
        self.assertEqual(code2, 409)
        self.assertEqual(err["error"], "optimistic_lock_conflict")

    def test_receipt_audit_endpoint_and_404(self) -> None:
        payload = {
            "batch_id": "http-audit-01",
            "records": [
                {
                    "sortie_id": "AU-1", "dropzone_code": "DZ-NORTH", "shard_id": "SHARD-AU",
                    "slot_seq": 1, "timestamp_sec": BASE_WINDOW_START + 20, "canopy_sku": "NAV-260",
                    "jumper_tier": "STUDENT", "jump_count": 10, "exit_weight_lb": 190.0,
                    "canopy_area_sqft": 260.0, "aspect_ratio": 2.05, "surface_wind_kt": 6.0,
                    "surface_gust_kt": 9.0, "aloft_shear_kt": 4.0,
                }
            ],
        }
        code1, created = _http_json(f"{self._base}/dropzone/canopies/rank", method="POST", body=payload)
        self.assertEqual(code1, 200)

        code2, audit = _http_json(f"{self._base}/dropzone/receipts/http-audit-01")
        self.assertEqual(code2, 200)
        self.assertTrue(audit["usable_as_current_release"])
        self.assertEqual(audit["receipt_rule_gen"], created["rule_gen"])
        self.assertIn("stored_leaderboard", audit)

        code3, missing = _http_json(f"{self._base}/dropzone/receipts/no-such-batch")
        self.assertEqual(code3, 404)
        self.assertEqual(missing["error"], "not_found")

    def test_audit_endpoint_diff_after_rule_upgrade(self) -> None:
        payload = {
            "batch_id": "http-audit-02",
            "records": [
                {
                    "sortie_id": "AD-1", "dropzone_code": "DZ-NORTH", "shard_id": "SHARD-AD",
                    "slot_seq": 1, "timestamp_sec": BASE_WINDOW_START + 20, "canopy_sku": "NAV-260",
                    "jumper_tier": "STUDENT", "jump_count": 10, "exit_weight_lb": 190.0,
                    "canopy_area_sqft": 260.0, "aspect_ratio": 2.05, "surface_wind_kt": 6.0,
                    "surface_gust_kt": 13.0, "aloft_shear_kt": 4.0,
                }
            ],
        }
        _http_json(f"{self._base}/dropzone/canopies/rank", method="POST", body=payload)
        _http_json(
            f"{self._base}/dropzone/rules", method="POST",
            body={"rule_gen": "dz-safety-2026-r2", "expected_version": 1,
                  "student_max_gust_kt": 9.0, "licensed_max_gust_kt": 15.0, "pro_swoop_max_gust_kt": 20.0},
        )
        code, audit = _http_json(f"{self._base}/dropzone/receipts/http-audit-02")
        self.assertEqual(code, 200)
        self.assertFalse(audit["usable_as_current_release"])
        self.assertEqual(audit["active_rule_gen"], "dz-safety-2026-r2")
        diff = audit["leaderboard_diff"]
        self.assertIsNotNone(diff)
        self.assertEqual(diff["baseline_rule_gen"], "dz-safety-2026-r1")
        self.assertEqual(diff["comparison_rule_gen"], "dz-safety-2026-r2")
        # The tighter student ceiling changes the single candidate's clearance/score.
        self.assertTrue(
            any(d.get("clearance_before") != d.get("clearance_after") for d in diff["candidate_deltas"])
        )

    def test_rules_upgrade_and_optimistic_lock_409(self) -> None:
        code_ok, upgraded = _http_json(
            f"{self._base}/dropzone/rules",
            method="POST",
            body={
                "rule_gen": "dz-safety-2026-r2",
                "expected_version": 1,
                "student_max_gust_kt": 12.5,
                "licensed_max_gust_kt": 22.0,
                "pro_swoop_max_gust_kt": 26.0,
            },
        )
        self.assertEqual(code_ok, 200)
        self.assertEqual(upgraded["active_rule"]["lock_version"], 2)

        code_conflict, err = _http_json(
            f"{self._base}/dropzone/rules",
            method="POST",
            body={
                "rule_gen": "dz-safety-2026-r3",
                "expected_version": 1,
                "student_max_gust_kt": 11.0,
            },
        )
        self.assertEqual(code_conflict, 409)
        self.assertEqual(err["error"], "optimistic_lock_conflict")

    def test_shard_retract_endpoint_restores_checkpoint(self) -> None:
        _http_json(
            f"{self._base}/dropzone/canopies/rank",
            method="POST",
            body={
                "batch_id": "http-retract-batch",
                "apply_training_step": True,
                "records": [
                    {
                        "sortie_id": "RET-1",
                        "dropzone_code": "DZ-COAST",
                        "shard_id": "SHARD-RETRACT-9",
                        "slot_seq": 1,
                        "timestamp_sec": BASE_WINDOW_START + 10,
                        "canopy_sku": "NAV-260",
                        "jumper_tier": "STUDENT",
                        "jump_count": 20,
                        "exit_weight_lb": 190.0,
                        "canopy_area_sqft": 260.0,
                        "aspect_ratio": 2.05,
                        "surface_wind_kt": 6.0,
                        "surface_gust_kt": 9.0,
                        "aloft_shear_kt": 4.0,
                        "target_preference": 2.0,
                    }
                ],
            },
        )
        code, payload = _http_json(
            f"{self._base}/dropzone/shards/retract",
            method="POST",
            body={"shard_id": "SHARD-RETRACT-9", "reason": "sensor_recalibration"},
        )
        self.assertEqual(code, 200)
        self.assertEqual(payload["retraction"]["retracted_entries"], 1)
        self.assertEqual(payload["retraction"]["restored_from_checkpoint_id"], 1)

    def test_cli_demo_and_bench_subcommands(self) -> None:
        buf_demo = io.StringIO()
        with contextlib.redirect_stdout(buf_demo):
            rc_demo = cli_main(["demo", "--records", "12", "--batch-size", "4"])
        self.assertEqual(rc_demo, 0)
        demo_out = json.loads(buf_demo.getvalue())
        self.assertEqual(demo_out["command"], "demo")
        self.assertGreater(len(demo_out["ranked_candidates"]), 0)

        buf_bench = io.StringIO()
        with contextlib.redirect_stdout(buf_bench):
            rc_bench = cli_main(["bench", "--loads", "80", "--batch-size", "20"])
        self.assertEqual(rc_bench, 0)
        bench_out = json.loads(buf_bench.getvalue())
        self.assertEqual(bench_out["records_processed"], 80)
        self.assertGreater(bench_out["throughput_rps"], 0.0)

    def test_cli_fault_replay_exits_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["fault-replay"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertTrue(data["all_passed"])


if __name__ == "__main__":
    unittest.main()
