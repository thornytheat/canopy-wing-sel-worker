"""Pure stdlib HTTP JSON server exposing dropzone canopy ranking and ledger routes."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Callable, Tuple
from urllib.parse import parse_qs, urlparse

from canopy_wing_sel.pipeline import DropzoneSelectionPipeline
from canopy_wing_sel.rigging_store.contracts import OptimisticLockConflict
from canopy_wing_sel.wind_rescale.contracts import ProfileRevisionError
from canopy_wing_sel.wing_ranker.contracts import RuleGenerationMismatchError

REGISTERED_ROUTES: Tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active rule version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP endpoints"},
    {"method": "POST", "path": "/dropzone/canopies/rank", "summary": "Rank canopy micro-batch"},
    {"method": "GET", "path": "/dropzone/rigging", "summary": "Inspect persisted rigging ledger"},
    {"method": "GET", "path": "/dropzone/receipts/{batch_id}", "summary": "Audit a stored receipt and diff rule-era leaderboards"},
    {"method": "POST", "path": "/dropzone/shards/retract", "summary": "Retract late airspace shard"},
    {"method": "POST", "path": "/dropzone/rules", "summary": "Upgrade safety rule with lock check"},
)


class CanopyHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer bound to a DropzoneSelectionPipeline instance."""

    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        pipeline: DropzoneSelectionPipeline,
    ) -> None:
        self.pipeline = pipeline
        super().__init__(server_address, DropzoneRequestHandler)


class DropzoneRequestHandler(BaseHTTPRequestHandler):
    """JSON request dispatcher for dropzone canopy ranking and ledger endpoints."""

    server: CanopyHTTPServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: Any) -> None:
        body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header") from exc
        if length <= 0:
            return {}
        raw_bytes = self.rfile.read(length)
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON body: {exc.msg}") from exc
        if not isinstance(decoded, dict):
            raise ValueError("Request JSON payload must be an object")
        return decoded

    def _dispatch(self, handler: Callable[[], Tuple[int, Any]]) -> None:
        try:
            status, payload = handler()
            self._send_json(status, payload)
        except OptimisticLockConflict as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": "optimistic_lock_conflict", "detail": str(exc)})
        except KeyError as exc:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "detail": str(exc)})
        except (ValueError, ProfileRevisionError, RuleGenerationMismatchError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "bad_request", "detail": str(exc)})
        except Exception as exc:  # pragma: no cover - defensive fallback
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal_error", "detail": str(exc)})

    def do_GET(self) -> None:
        parsed_url = urlparse(self.path)
        path = parsed_url.path.rstrip("/") or "/"
        if path == "/healthz":
            self._dispatch(lambda: (HTTPStatus.OK, self.server.pipeline.health_payload()))
        elif path == "/routes":
            self._dispatch(lambda: (HTTPStatus.OK, {"routes": list(REGISTERED_ROUTES)}))
        elif path == "/dropzone/rigging":
            self._dispatch(lambda: (HTTPStatus.OK, self.server.pipeline.get_rigging_status()))
        elif path.startswith("/dropzone/receipts/"):
            batch_id = path[len("/dropzone/receipts/"):].strip()
            compare = parse_qs(parsed_url.query).get("compare_rule_gen", [None])[0]
            self._dispatch(
                lambda: (HTTPStatus.OK, self.server.pipeline.audit_receipt(batch_id, compare_rule_gen=compare))
            )
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path})

    def do_POST(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/dropzone/canopies/rank":
            self._dispatch(self._handle_rank)
        elif path == "/dropzone/shards/retract":
            self._dispatch(self._handle_retract)
        elif path == "/dropzone/rules":
            self._dispatch(self._handle_rules)
        else:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "not_found", "path": path})

    def _handle_rank(self) -> Tuple[int, Any]:
        body = self._read_json_body()
        records = body.get("records")
        if not isinstance(records, list):
            raise ValueError("Field 'records' must be a JSON list")
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("Field 'batch_id' is required")
        result = self.server.pipeline.rank_batch(
            records=records,
            batch_id=batch_id,
            window_start_sec=body.get("window_start_sec"),
            window_end_sec=body.get("window_end_sec"),
            rule_gen=body.get("rule_gen"),
            microbatch_size=int(body.get("microbatch_size", 8)),
            apply_training_step=bool(body.get("apply_training_step", False)),
        )
        return HTTPStatus.OK, result

    def _handle_retract(self) -> Tuple[int, Any]:
        body = self._read_json_body()
        shard_id = str(body.get("shard_id", "")).strip()
        if not shard_id:
            raise ValueError("Field 'shard_id' is required")
        reason = str(body.get("reason", "late_retraction")).strip()
        return HTTPStatus.OK, self.server.pipeline.retract_shard(shard_id=shard_id, reason=reason)

    def _handle_rules(self) -> Tuple[int, Any]:
        body = self._read_json_body()
        rule_gen = str(body.get("rule_gen", "")).strip()
        if not rule_gen:
            raise ValueError("Field 'rule_gen' is required")
        if "expected_version" not in body:
            raise ValueError("Field 'expected_version' is required for optimistic locking")
        result = self.server.pipeline.upgrade_safety_rule(
            rule_gen=rule_gen,
            student_max_gust_kt=float(body.get("student_max_gust_kt", 14.0)),
            licensed_max_gust_kt=float(body.get("licensed_max_gust_kt", 24.0)),
            pro_swoop_max_gust_kt=float(body.get("pro_swoop_max_gust_kt", 28.0)),
            expected_version=int(body["expected_version"]),
        )
        return HTTPStatus.OK, result


def create_server(host: str, port: int, db_path: str = ":memory:") -> CanopyHTTPServer:
    """Instantiate a CanopyHTTPServer with its backing DropzoneSelectionPipeline."""
    pipeline = DropzoneSelectionPipeline(db_path=db_path)
    return CanopyHTTPServer((host, port), pipeline)


def run_http_server(host: str = "0.0.0.0", port: int = 8080, db_path: str = ":memory:") -> None:
    """Start the blocking HTTP server until interrupted."""
    server = create_server(host=host, port=port, db_path=db_path)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.pipeline.close()
