"""Stdlib ThreadingHTTPServer REST interface for zinc_leach."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from zinc_leach.electrowin_store.contracts import (
    ConcurrentVersionError,
    PolicyAbsentError,
    PublishedPolicyImmutableError,
    PurifyPolicy,
)
from zinc_leach.leach_intake.contracts import LeachAssay
from zinc_leach.pipeline import ZincPurifyOrchestrator
from zinc_leach.retraction import RollbackDrainTimeoutError

ZINC_API_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "route": "/healthz", "purpose": "Liveness probe and active policy version"},
    {"method": "GET", "route": "/routes", "purpose": "Registered route table"},
    {"method": "POST", "route": "/zinc/v1/policies", "purpose": "Register zinc purification policy"},
    {"method": "POST", "route": "/zinc/v1/leach/execute", "purpose": "Execute purification shift batch"},
    {"method": "GET", "route": "/zinc/v1/leach/watermarks", "purpose": "Inspect watermarks and flagged vessels"},
    {"method": "POST", "route": "/zinc/v1/leach/retract-shard", "purpose": "Rewind watermark and replay without withdrawn vessels"},
    {"method": "POST", "route": "/zinc/v1/leach/equivalence", "purpose": "Verify five-mode fixed-point equivalence"},
)


class ZincLeachRouter:
    """In-process HTTP dispatcher wrapping ZincPurifyOrchestrator."""

    def __init__(self, orchestrator: ZincPurifyOrchestrator) -> None:
        self._orch = orchestrator

    def dispatch(self, method: str, target_url: str, body_bytes: bytes = b"") -> tuple[int, dict[str, Any]]:
        http_method = method.upper()
        route = urlsplit(target_url).path

        try:
            if http_method == "GET":
                return self._route_get(route)
            if http_method == "POST":
                body = self._read_json_object(body_bytes)
                return self._route_post(route, body)
            return 405, {"error": f"Method not allowed: {http_method}"}
        except ConcurrentVersionError as exc:
            return 409, {"error": str(exc), "kind": "concurrent_version_error"}
        except PublishedPolicyImmutableError as exc:
            return 409, {"error": str(exc), "kind": "published_policy_immutable"}
        except RollbackDrainTimeoutError as exc:
            return 503, {"error": str(exc), "kind": "rollback_drain_timeout"}
        except PolicyAbsentError as exc:
            return 404, {"error": str(exc), "kind": "policy_absent"}
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return 400, {"error": str(exc), "kind": "malformed_request"}

    def _route_get(self, route: str) -> tuple[int, dict[str, Any]]:
        if route == "/healthz":
            ver_no, latest_wm, cur_pol = self._orch.registry.state_head()
            return 200, {
                "ok": True,
                "component": "zinc_leach",
                "current_policy_tag": cur_pol,
                "latest_watermark_id": latest_wm,
                "version_no": ver_no,
            }
        if route == "/routes":
            return 200, {"routes": list(ZINC_API_ROUTES)}
        if route == "/zinc/v1/leach/watermarks":
            return 200, self._orch.registry_overview()
        return 404, {"error": f"Unknown GET route: {route}"}

    def _route_post(self, route: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if route == "/zinc/v1/policies":
            saved = self._orch.save_policy(PurifyPolicy.deserialize(body))
            return 201, {"policy": saved.serialize()}

        if route == "/zinc/v1/leach/execute":
            assays = [LeachAssay.from_dict(r) for r in body.get("assays", [])]
            res = self._orch.execute_shift_batch(
                policy_tag=str(body["policy_tag"]),
                assays=assays,
                shift_batch_id=str(body.get("shift_batch_id", "api-shift")),
                batch_limit=int(body.get("batch_limit", 4)),
                replay_key=body.get("replay_key"),
                expected_version=body.get("expected_version"),
            )
            return 200, res

        if route == "/zinc/v1/leach/retract-shard":
            assays = [LeachAssay.from_dict(r) for r in body.get("assays", [])]
            retract_kwargs: dict[str, Any] = dict(
                policy_tag=str(body["policy_tag"]),
                rewind_to_watermark=int(body.get("rewind_to_watermark", 0)),
                assays=assays,
                withdrawn_vessels=set(body.get("withdrawn_vessels", [])),
                withdrawn_assays=set(body.get("withdrawn_assays", [])),
                shift_batch_id=str(body.get("shift_batch_id", "api-retract")),
                batch_limit=int(body.get("batch_limit", 4)),
            )
            if "drain_timeout_s" in body:
                retract_kwargs["drain_timeout_s"] = float(body["drain_timeout_s"])
            res = self._orch.retract_shard_and_replay(**retract_kwargs)
            return 200, res

        if route == "/zinc/v1/leach/equivalence":
            assays = [LeachAssay.from_dict(r) for r in body.get("assays", [])]
            res = self._orch.check_equivalence(
                policy_tag=str(body["policy_tag"]),
                assays=assays,
                micro_limit=int(body.get("micro_limit", 3)),
            )
            return 200, res

        return 404, {"error": f"Unknown POST route: {route}"}

    @staticmethod
    def _read_json_object(body_bytes: bytes) -> dict[str, Any]:
        if not body_bytes:
            return {}
        data = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object payload")
        return data


def start_zinc_http_server(
    orchestrator: ZincPurifyOrchestrator,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
) -> ThreadingHTTPServer:
    """Instantiate a ThreadingHTTPServer backed by ZincLeachRouter."""
    router = ZincLeachRouter(orchestrator)

    class _ZincHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, payload = router.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:
            raw_len = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(raw_len) if raw_len > 0 else b""
            status, payload = router.dispatch("POST", self.path, raw_body)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _write_json(self, status: int, payload: dict[str, Any]) -> None:
            encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ThreadingHTTPServer((host, port), _ZincHandler)
