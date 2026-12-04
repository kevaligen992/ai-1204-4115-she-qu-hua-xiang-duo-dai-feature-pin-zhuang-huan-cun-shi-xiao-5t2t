"""Pure standard-library HTTP API server for user_profile_fallback."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from user_profile_fallback.batch_disposition.contracts import BatchDispositionRequest
from user_profile_fallback.batch_disposition.service import batch_response_from_dict
from user_profile_fallback.cache_ttl_invalidator.contracts import InvalidationRule
from user_profile_fallback.cli import ProfileEngineRuntime
from user_profile_fallback.core.profile_db import (
    ProfileFallbackError,
    StaleGenerationConflictError,
)
from user_profile_fallback.generation_compat_map.contracts import GenerationPublishRequest
from user_profile_fallback.persona_bundle_merger.contracts import UserBundleRequest

ROUTE_CATALOG = (
    {"method": "GET", "path": "/healthz", "summary": "Service liveness and active generation state"},
    {"method": "GET", "path": "/routes", "summary": "List available JSON API endpoints"},
    {"method": "POST", "path": "/api/profile/assemble", "summary": "Assemble single or batch user profile bundles"},
    {"method": "POST", "path": "/api/batches/dispose", "summary": "Adjudicate an in-flight batch across a generation switch and issue a disposition order"},
    {"method": "GET", "path": "/api/batches/{batch_id}", "summary": "Fetch a persisted batch disposition order (retry-safe)"},
    {"method": "POST", "path": "/api/generations/publish", "summary": "Publish generation with optimistic lock and evict cache"},
    {"method": "POST", "path": "/api/cache/evict", "summary": "Evict cached profile bundles by rule or epoch bump"},
    {"method": "GET", "path": "/api/telemetry", "summary": "Read aggregated degradation, cache eviction, and checksum telemetry"},
)


class ProfileAPIServer(ThreadingHTTPServer):
    """ThreadingHTTPServer holding a bootstrapped ProfileEngineRuntime."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        runtime: ProfileEngineRuntime,
    ) -> None:
        self.runtime = runtime
        super().__init__(server_address, ProfileAPIHandler)


class ProfileAPIHandler(BaseHTTPRequestHandler):
    """JSON-only request handler exposing profile assembly, generation publish, eviction, and telemetry."""

    server: ProfileAPIServer

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        parsed = json.loads(raw.decode("utf-8"))
        if not isinstance(parsed, dict):
            raise ValueError("JSON request body must be an object")
        return parsed

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        runtime = self.server.runtime

        if path == "/healthz":
            active = runtime.generation_map.get_active_state()
            epoch = runtime.cache_invalidator.get_epoch_state()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "service": "user_profile_fallback",
                    "active_generation": active.active_generation,
                    "lock_version": active.lock_version,
                    "cache_epoch": epoch.cache_epoch,
                    "config_checksum": epoch.config_checksum,
                },
            )
            return

        if path == "/routes":
            self._send_json(HTTPStatus.OK, {"routes": list(ROUTE_CATALOG)})
            return

        if path == "/api/telemetry":
            now_ts = int(time.time())
            rollup = runtime.telemetry_db.build_rollup()
            active = runtime.generation_map.get_active_state()
            epoch = runtime.cache_invalidator.get_epoch_state()
            audits = runtime.telemetry_db.list_generation_audits(limit=25)
            cache_health = runtime.cache_invalidator.inspect_cache_health(now_ts=now_ts)
            self._send_json(
                HTTPStatus.OK,
                {
                    "rollup": rollup.to_dict(),
                    "active_generation": active.to_dict(),
                    "cache_epoch": epoch.to_dict(),
                    "cache_health": cache_health,
                    "recent_audits": [audit.to_dict() for audit in audits],
                },
            )
            return

        if path.startswith("/api/batches/"):
            batch_id = path[len("/api/batches/") :].strip("/")
            order = runtime.batch_disposition.get_order(batch_id) if batch_id else None
            if order is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": f"Batch disposition order not found: {batch_id}",
                     "code": "batch_disposition_not_found"},
                )
            else:
                self._send_json(HTTPStatus.OK, order.to_dict())
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"
        runtime = self.server.runtime

        try:
            body = self._read_json_body()
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON payload: {exc}"})
            return

        try:
            if path == "/api/profile/assemble":
                self._handle_assemble(runtime, body)
                return
            if path == "/api/batches/dispose":
                self._handle_batch_dispose(runtime, body)
                return
            if path == "/api/generations/publish":
                self._handle_publish_generation(runtime, body)
                return
            if path == "/api/cache/evict":
                self._handle_cache_evict(runtime, body)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})
        except StaleGenerationConflictError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": str(exc), "code": "stale_generation_conflict"})
        except ProfileFallbackError as exc:
            self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
        except (KeyError, TypeError, ValueError) as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid request fields: {exc}"})

    def _handle_assemble(self, runtime: ProfileEngineRuntime, body: dict[str, Any]) -> None:
        now_ts = int(body.get("now_ts", 1733300000))
        bypass_cache = bool(body.get("bypass_cache", False))
        cohort_hints = body.get("cohort_hints") or {}
        if "user_ids" in body:
            user_ids = [str(uid) for uid in body["user_ids"]]
        elif "user_id" in body:
            user_ids = [str(body["user_id"])]
        else:
            raise ValueError("Missing 'user_id' or 'user_ids'")
        if not user_ids:
            raise ValueError("'user_ids' must be non-empty")

        requests = [
            UserBundleRequest(
                user_id=uid,
                now_ts=now_ts,
                cohort_hint=str(cohort_hints.get(uid, body.get("cohort_hint", "unknown_cohort"))),
                bypass_cache=bypass_cache,
            )
            for uid in user_ids
        ]
        batch = runtime.bundle_merger.assemble_batch(requests)
        runtime.telemetry_db.record_batch_assemblies(batch.bundles, recorded_at=now_ts)
        self._send_json(HTTPStatus.OK, batch.to_dict())

    def _handle_batch_dispose(self, runtime: ProfileEngineRuntime, body: dict[str, Any]) -> None:
        """Adjudicate an in-flight batch and return its batch disposition order (批次处置单)."""
        batch_id = str(body.get("batch_id", "")).strip()
        if not batch_id:
            raise ValueError("Missing required 'batch_id'")
        if "user_ids" in body:
            user_ids = tuple(str(uid) for uid in body["user_ids"])
        elif "user_id" in body:
            user_ids = (str(body["user_id"]),)
        else:
            user_ids = ()
        cohort_hints = {str(k): str(v) for k, v in (body.get("cohort_hints") or {}).items()}
        default_hint = str(body.get("cohort_hint", "unknown_cohort"))
        if default_hint != "unknown_cohort":
            for uid in user_ids:
                cohort_hints.setdefault(uid, default_hint)

        computed_raw = body.get("computed_batch")
        computed_batch = batch_response_from_dict(computed_raw) if isinstance(computed_raw, dict) else None

        decision_hint = body.get("decision") or body.get("decision_hint")
        if decision_hint is not None:
            decision_hint = str(decision_hint)
        require_latest = body.get("require_latest")
        release_burst = body.get("release_burst")
        switches = body.get("switches_during_batch")
        request = BatchDispositionRequest(
            batch_id=batch_id,
            user_ids=user_ids,
            now_ts=int(body.get("now_ts", 1733300000)),
            cohort_hints=cohort_hints,
            computed_batch=computed_batch,
            batch_started_at=(int(body["batch_started_at"]) if body.get("batch_started_at") is not None else None),
            decision_hint=decision_hint,
            require_latest=(bool(require_latest) if require_latest is not None else None),
            release_burst=(bool(release_burst) if release_burst is not None else None),
            switches_during_batch=(int(switches) if switches is not None else None),
            record_telemetry=bool(body.get("record_telemetry", True)),
            source="http_api",
        )
        order = runtime.batch_disposition.dispose_batch(request)
        self._send_json(HTTPStatus.OK, order.to_dict())

    def _handle_publish_generation(self, runtime: ProfileEngineRuntime, body: dict[str, Any]) -> None:
        raw_matrix = body.get("matrix") or []
        matrix = tuple(tuple(float(v) for v in row) for row in raw_matrix)
        pub_ts = int(body.get("published_at", time.time()))
        req = GenerationPublishRequest(
            generation_id=str(body["generation_id"]),
            version_rank=int(body["version_rank"]),
            vector_dim=int(body.get("vector_dim", 8)),
            schema_fingerprint=str(body["schema_fingerprint"]),
            expected_lock_version=int(body["expected_lock_version"]),
            description=str(body.get("description", "")),
            source_gen=str(body["source_gen"]) if body.get("source_gen") else None,
            matrix=matrix,
            tag_aliases={str(k): str(v) for k, v in (body.get("tag_aliases") or {}).items()},
            published_at=pub_ts,
        )
        result = runtime.publish_and_evict(req, now_ts=pub_ts)
        self._send_json(HTTPStatus.OK, result)

    def _handle_cache_evict(self, runtime: ProfileEngineRuntime, body: dict[str, Any]) -> None:
        now_ts = int(body.get("now_ts", time.time()))
        user_ids = tuple(str(uid) for uid in (body.get("user_ids") or ()))
        rule = InvalidationRule(
            reason=str(body.get("reason", "api_manual_eviction")),
            user_ids=user_ids,
            bump_epoch=bool(body.get("bump_epoch", True)),
            evict_expired_before_ts=(
                int(body["evict_expired_before_ts"])
                if body.get("evict_expired_before_ts") is not None
                else None
            ),
        )
        report = runtime.cache_invalidator.evict_entries(rule, now_ts=now_ts)
        active = runtime.generation_map.get_active_state()
        runtime.telemetry_db.record_eviction_audit(report, lock_version=active.lock_version)
        self._send_json(HTTPStatus.OK, report.to_dict())


def create_profile_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    db_path: str | Path | None = None,
    config_path: str | Path | None = None,
    sample_dir: str | Path | None = None,
    bootstrap_degraded: bool = False,
) -> ProfileAPIServer:
    """Create and bootstrap a ThreadingHTTPServer instance ready to serve requests."""
    resolved_db = Path(db_path or os.environ.get("PROFILE_DB_PATH", "/tmp/user_profile_fallback.sqlite3"))
    runtime = ProfileEngineRuntime(
        db_path=resolved_db,
        config_path=config_path or os.environ.get("PROFILE_CONFIG_PATH") or None,
        sample_dir=sample_dir or os.environ.get("PROFILE_SAMPLE_DIR") or None,
    )
    runtime.bootstrap_defaults(include_degraded_fixture=bootstrap_degraded)
    return ProfileAPIServer((host, int(port)), runtime=runtime)


def serve_profile_api(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
    config_path: str | Path | None = None,
    sample_dir: str | Path | None = None,
) -> None:
    """Run the blocking stdlib HTTP server until interrupted."""
    server = create_profile_server(
        host=host,
        port=port,
        db_path=db_path,
        config_path=config_path,
        sample_dir=sample_dir,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run user_profile_fallback stdlib HTTP API")
    parser.add_argument("--host", default=os.environ.get("PROFILE_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PROFILE_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("PROFILE_DB_PATH", "/tmp/user_profile_fallback.sqlite3"))
    parser.add_argument("--config", default=os.environ.get("PROFILE_CONFIG_PATH", ""))
    parser.add_argument("--sample-dir", default=os.environ.get("PROFILE_SAMPLE_DIR", ""))
    args = parser.parse_args()
    serve_profile_api(
        host=args.host,
        port=args.port,
        db_path=args.db,
        config_path=args.config or None,
        sample_dir=args.sample_dir or None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
