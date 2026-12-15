"""Manual E4 structured logging and monitoring verification.

Sends exactly 100 ETA and 100 cancellation-risk requests through FastAPI's
TestClient lifespan. Error and bounded-window checks use a separate temporary
MonitoringState so they cannot alter the 200-request record set.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.main import OrderFeatures, app  # noqa: E402
from mlops.monitoring import (  # noqa: E402
    CANCEL_ENDPOINT,
    ETA_ENDPOINT,
    LOG_FIELD_ALLOWLIST,
    MonitoringState,
)
from src.features import RAW_FEATURE_COLUMNS  # noqa: E402

WEATHER_VALUES = ("clear", "rain", "heavy_rain")
LOG_PATH = ROOT / "logs" / "predictions.jsonl"


def _plain_value(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    return value


def _eligible_payloads() -> list[dict[str, Any]]:
    test = pd.read_csv(ROOT / "data" / "test.csv")
    required = list(RAW_FEATURE_COLUMNS)
    candidates = test.dropna(subset=required).copy()
    candidates = candidates[candidates["weather"].isin(WEATHER_VALUES)]
    if len(candidates) < 100:
        raise AssertionError(f"Only {len(candidates)} complete eligible test rows are available.")
    sample = candidates.sample(n=100, random_state=42).loc[:, required].copy()

    payloads: list[dict[str, Any]] = []
    for row in sample.to_dict(orient="records"):
        payload = {key: _plain_value(value) for key, value in row.items()}
        # Match and precheck the E1 request schema without sending extra source columns.
        payloads.append(OrderFeatures.model_validate(payload).model_dump())
    if len(payloads) != 100:
        raise AssertionError(f"Expected 100 eligible payloads; obtained {len(payloads)}.")
    return payloads


def _new_json_records(start_offset: int) -> tuple[list[str], list[dict[str, Any]]]:
    if not LOG_PATH.is_file():
        raise AssertionError(f"Prediction log was not created: {LOG_PATH}")
    appended = LOG_PATH.read_bytes()[start_offset:]
    lines = [line for line in appended.decode("utf-8").splitlines() if line.strip()]
    records: list[dict[str, Any]] = []
    for index, line in enumerate(lines, start=1):
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise AssertionError(f"New log line {index} is not valid JSON: {exc}") from exc
        records.append(record)
    return lines, records


class _FailingEtaPipeline:
    """In-memory error probe; never saved or fitted."""

    def predict(self, _raw: pd.DataFrame) -> np.ndarray:
        raise RuntimeError("isolated E4 inference-error probe")


def _verify_isolated_errors_and_eviction(client: TestClient, payload: dict[str, Any]) -> None:
    with tempfile.TemporaryDirectory(prefix="partE_e4_probe_") as temp_dir:
        probe = MonitoringState(Path(temp_dir) / "probe.jsonl")
        original_state = client.app.state.monitoring_state
        original_eta = client.app.state.eta_pipeline
        client.app.state.monitoring_state = probe

        invalid_payload = dict(payload)
        invalid_payload["items"] = 0
        validation_response = client.post(ETA_ENDPOINT, json=invalid_payload)

        client.app.state.eta_pipeline = _FailingEtaPipeline()
        inference_response = client.post(ETA_ENDPOINT, json=payload)
        client.app.state.eta_pipeline = original_eta

        error_snapshot = probe.snapshot()
        if validation_response.status_code != 422:
            raise AssertionError(f"Validation error probe returned {validation_response.status_code}, expected 422.")
        if inference_response.status_code != 500:
            raise AssertionError(f"Inference error probe returned {inference_response.status_code}, expected 500.")
        if (
            error_snapshot["total_prediction_requests"] != 2
            or error_snapshot["total_errors"] != 2
            or error_snapshot["records_written"] != 2
        ):
            raise AssertionError(f"Validation/inference errors were not counted exactly once: {error_snapshot}")

        probe_lines, probe_records = _new_probe_records(Path(temp_dir) / "probe.jsonl")
        if len(probe_records) != 2 or any(set(item) != set(LOG_FIELD_ALLOWLIST) for item in probe_records):
            raise AssertionError("Isolated error probes did not produce two allow-listed JSONL records.")

        flags = [index % 2 for index in range(105)]
        for index, flag in enumerate(flags):
            confidence = 0.20 if flag else 0.05
            probe.record_http_request(
                endpoint=CANCEL_ENDPOINT,
                fallback_model_version="probe-model",
                event={
                    "endpoint": CANCEL_ENDPOINT,
                    "model_version": "probe-model",
                    "prediction": flag,
                    "confidence": confidence,
                },
                latency_ms=float(index + 1),
                status_code=200,
            )

        eviction_snapshot = probe.snapshot()
        expected_recent_share = float(sum(flags[-100:]) / 100)
        if (
            eviction_snapshot["total_prediction_requests"] != 107
            or eviction_snapshot["total_errors"] != 2
            or eviction_snapshot["cancellation_window_count"] != 100
            or not math.isclose(
                eviction_snapshot["cancellation_flagged_share"],
                expected_recent_share,
                rel_tol=0.0,
                abs_tol=1e-12,
            )
        ):
            raise AssertionError(f"Bounded cancellation-window eviction failed: {eviction_snapshot}")

        # The isolated checks must not change the main 200-request simulation state.
        if client.app.state.monitoring_state is not probe:
            raise AssertionError("Main monitoring state was not restored after the isolated checks.")
        client.app.state.monitoring_state = original_state
        if client.app.state.monitoring_state.snapshot()["total_prediction_requests"] != 200:
            raise AssertionError("Isolated error/window probes contaminated the 200-request simulation.")

        print(
            "Isolated error check: validation 422 + inference 500 counted as "
            "2 requests / 2 errors; two allow-listed error records written."
        )
        print(
            "Isolated rolling-window check: 105 cancellation events retained exactly "
            f"100; independently expected and observed flagged share={expected_recent_share:.6f}."
        )


def _new_probe_records(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return lines, [json.loads(line) for line in lines]


def run() -> None:
    payloads = _eligible_payloads()
    initial_offset = LOG_PATH.stat().st_size if LOG_PATH.exists() else 0

    with TestClient(app, raise_server_exceptions=False) as client:
        state = client.app.state.monitoring_state
        initial = state.snapshot()
        if client.app.state.startup_pipeline_artifact_loads != 2:
            raise AssertionError("TestClient lifespan did not load exactly two saved pipelines once each.")
        if initial["total_prediction_requests"] != 0 or initial["total_errors"] != 0:
            raise AssertionError(f"Monitoring counters were not fresh at lifespan start: {initial}")

        responses: list[tuple[str, dict[str, Any]]] = []
        statuses: list[int] = []
        for endpoint in (ETA_ENDPOINT, CANCEL_ENDPOINT):
            for payload in payloads:
                response = client.post(endpoint, json=payload)
                statuses.append(response.status_code)
                try:
                    body = response.json()
                except ValueError:
                    body = {}
                responses.append((endpoint, body))

        lines, records = _new_json_records(initial_offset)
        after = state.snapshot()

        if len(statuses) != 200 or statuses.count(200) != 200:
            raise AssertionError(f"Expected exactly 200 HTTP 200 responses, got statuses={statuses}.")
        if len(records) != 200 or len(lines) != 200:
            raise AssertionError(f"Expected exactly 200 new JSONL records, got {len(records)}.")
        if after["total_prediction_requests"] - initial["total_prediction_requests"] != 200:
            raise AssertionError(f"Prediction request counter delta is not 200: {after}")
        if after["total_errors"] - initial["total_errors"] != 0:
            raise AssertionError(f"Valid simulation unexpectedly counted errors: {after}")
        if after["latency_sample_count"] != 200:
            raise AssertionError("Expected 200 measured latencies; got " + str(after.get("latency_sample_count")))
        if after["records_written"] != 200:
            raise AssertionError(f"Expected 200 successful log writes, got {after['records_written']}.")

        allowed = set(LOG_FIELD_ALLOWLIST)
        if any(set(record) != allowed for record in records):
            raise AssertionError("A log record contains missing or non-allow-listed fields.")

        for index, (endpoint, body) in enumerate(responses):
            record = records[index]
            if record["endpoint"] != endpoint:
                raise AssertionError(f"Record {index} endpoint mismatch.")
            if not isinstance(record["model_version"], str) or not record["model_version"].startswith("sha256:"):
                raise AssertionError(f"Record {index} lacks the actual artifact SHA-256 version.")
            timestamp = record["timestamp"]
            parsed = datetime.fromisoformat(timestamp.replace("Z", "+00:00"))
            if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
                raise AssertionError(f"Record {index} timestamp is not UTC ISO 8601.")
            latency = record["latency_ms"]
            if not isinstance(latency, (int, float)) or not math.isfinite(latency) or latency < 0:
                raise AssertionError(f"Record {index} latency is invalid.")

            if endpoint == ETA_ENDPOINT:
                if record["prediction"] != body.get("eta_minutes") or record["confidence"] is not None:
                    raise AssertionError(f"ETA record {index} prediction/confidence mismatch.")
                if record["model_version"] != body.get("model_version"):
                    raise AssertionError(f"ETA record {index} model version mismatch.")
            else:
                probability = body.get("cancel_probability")
                flag = body.get("flag")
                if record["prediction"] != flag or not math.isclose(
                    float(record["confidence"]), float(probability), rel_tol=0.0, abs_tol=1e-15
                ):
                    raise AssertionError(f"Cancellation record {index} prediction/confidence mismatch.")
                if record["model_version"] != body.get("model_version"):
                    raise AssertionError(f"Cancellation record {index} model version mismatch.")
                if flag != int(float(probability) >= float(body.get("threshold"))):
                    raise AssertionError(f"Cancellation response {index} flag disagrees with its threshold.")

        cancellation_responses = [body for endpoint, body in responses if endpoint == CANCEL_ENDPOINT]
        flags = [int(body["flag"]) for body in cancellation_responses]
        expected_flagged_share = float(sum(flags) / len(flags))
        if after["cancellation_window_count"] != 100:
            raise AssertionError(f"Expected 100 cancellation flags in gauge window: {after}")
        if not math.isclose(
            after["cancellation_flagged_share"],
            expected_flagged_share,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise AssertionError(
                f"Cancellation gauge mismatch: monitor={after['cancellation_flagged_share']}, "
                f"independent={expected_flagged_share}."
            )

        latencies = np.asarray([float(record["latency_ms"]) for record in records], dtype=float)
        independent_percentiles = np.percentile(latencies, [50, 95, 99], method="linear")
        monitor_percentiles = after["latency_percentiles_ms"]
        for key, value in zip(("p50", "p95", "p99"), independent_percentiles):
            if not math.isclose(
                monitor_percentiles[key], float(value), rel_tol=0.0, abs_tol=1e-9
            ):
                raise AssertionError(f"{key} latency percentile disagrees with independent calculation.")

        gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if "logs/predictions.jsonl" not in gitignore:
            raise AssertionError("Prediction JSONL path is not explicitly gitignored.")

        print("Valid simulated requests: ETA=100, cancellation-risk=100; HTTP 200=200/200.")
        print("Prediction requests=200; errors=0; new valid JSONL records=200.")
        print(
            "Cancellation gauge: "
            f"{sum(flags)}/{len(flags)} flagged; share={expected_flagged_share:.6f}; "
            f"denominator={len(flags)}."
        )
        print(
            "Latency percentiles (NumPy linear interpolation, milliseconds): "
            f"P50={independent_percentiles[0]:.6f}, "
            f"P95={independent_percentiles[1]:.6f}, "
            f"P99={independent_percentiles[2]:.6f}."
        )
        print(
            "Latency sample definition: most recent up to 10,000 prediction attempts, "
            "including errors; percentile method=linear interpolation."
        )
        print("ETA confidence: null (no calibrated per-request estimate).")
        print(
            "Cancellation confidence: predicted positive-class cancellation probability; "
            "estimated risk, not calibrated certainty."
        )
        print("Prediction log ignored by Git: PASS.")
        print("First 20 actual new JSONL records:")
        for line in lines[:20]:
            print(line)

        _verify_isolated_errors_and_eviction(client, payloads[0])

        print("E4 validation: PASS")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print(f"E4 validation: FAIL ({type(exc).__name__}: {exc})", flush=True)
        raise SystemExit(1) from exc
