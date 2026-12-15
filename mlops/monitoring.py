"""Thread-safe structured prediction logging and in-memory monitoring metrics."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import deque
from datetime import datetime, timezone
from numbers import Real
from pathlib import Path
from typing import Any, Mapping

import numpy as np

ETA_ENDPOINT = "/predict/eta"
CANCEL_ENDPOINT = "/predict/cancel-risk"
PREDICTION_ENDPOINTS = frozenset({ETA_ENDPOINT, CANCEL_ENDPOINT})
LOG_FIELD_ALLOWLIST = (
    "timestamp",
    "model_version",
    "endpoint",
    "prediction",
    "confidence",
    "latency_ms",
)
MAX_CANCELLATION_FLAGS = 100
MAX_LATENCY_SAMPLES = 10_000


def _finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))


def sanitize_prediction_event(event: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only approved prediction metadata; reject malformed values."""
    endpoint = event.get("endpoint")
    model_version = event.get("model_version")
    prediction = event.get("prediction")
    confidence = event.get("confidence")

    if endpoint not in PREDICTION_ENDPOINTS:
        raise ValueError("Unsupported prediction endpoint.")
    if not isinstance(model_version, str) or not model_version:
        raise ValueError("A nonempty model version is required.")
    if not _finite_number(prediction):
        raise ValueError("Prediction must be a finite numeric value.")

    if endpoint == ETA_ENDPOINT:
        if confidence is not None:
            raise ValueError("ETA confidence is unavailable and must be null.")
        clean_prediction: int | float = float(prediction)
        clean_confidence = None
    else:
        if isinstance(prediction, bool) or prediction not in (0, 1):
            raise ValueError("Cancellation prediction must be a binary label.")
        if not _finite_number(confidence) or not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("Cancellation confidence must be its probability in [0, 1].")
        clean_prediction = int(prediction)
        clean_confidence = float(confidence)

    return {
        "endpoint": endpoint,
        "model_version": model_version,
        "prediction": clean_prediction,
        "confidence": clean_confidence,
    }


class MonitoringState:
    """Per-application counters, bounded recent metrics, and JSONL writer.

    A prediction request is counted once by the API middleware. Any status
    other than HTTP 200, missing/invalid prediction metadata, or invalid
    measured latency increments total_errors. Validation failures (422) and
    inference failures (5xx) therefore count as one request and one error.
    Latency percentiles cover the most recent 10,000 measured prediction
    requests, including failed requests. Cancellation flagged share covers
    only successful cancellation predictions in a maxlen=100 deque.
    """

    def __init__(self, log_path: str | Path) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.total_prediction_requests = 0
        self.total_errors = 0
        self.log_write_errors = 0
        self._cancellation_flags: deque[int] = deque(maxlen=MAX_CANCELLATION_FLAGS)
        self._latencies_ms: deque[float] = deque(maxlen=MAX_LATENCY_SAMPLES)
        self.records_written = 0

    def record_http_request(
        self,
        *,
        endpoint: str,
        fallback_model_version: str | None,
        event: Mapping[str, Any] | None,
        latency_ms: float,
        status_code: int,
    ) -> None:
        """Record exactly one prediction-endpoint request after its response."""
        clean_event: dict[str, Any] | None = None
        try:
            if event is not None:
                clean_event = sanitize_prediction_event(event)
        except (TypeError, ValueError):
            clean_event = None

        latency_valid = _finite_number(latency_ms) and float(latency_ms) >= 0.0
        event_valid = (
            clean_event is not None
            and clean_event["endpoint"] == endpoint
            and (
                fallback_model_version is None
                or clean_event["model_version"] == fallback_model_version
            )
        )
        successful = status_code == 200 and event_valid and latency_valid
        is_error = not successful

        model_version = (
            clean_event["model_version"]
            if event_valid
            else fallback_model_version
        )
        prediction = clean_event["prediction"] if successful and clean_event else None
        confidence = clean_event["confidence"] if successful and clean_event else None
        logged_latency = float(latency_ms) if latency_valid else None

        timestamp = (
            datetime.now(timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z")
        )
        raw_record = {
            "timestamp": timestamp,
            "model_version": model_version,
            "endpoint": endpoint,
            "prediction": prediction,
            "confidence": confidence,
            "latency_ms": logged_latency,
        }
        # Construct from the fixed allow-list; request data is never accepted here.
        record = {key: raw_record[key] for key in LOG_FIELD_ALLOWLIST}
        encoded = (
            json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            + "\n"
        ).encode("utf-8")

        with self._lock:
            self.total_prediction_requests += 1
            if is_error:
                self.total_errors += 1
            if latency_valid:
                self._latencies_ms.append(float(latency_ms))
            if successful and endpoint == CANCEL_ENDPOINT:
                self._cancellation_flags.append(int(prediction))

            try:
                self._append_encoded_line(encoded)
                self.records_written += 1
            except OSError:
                # Do not change the API response due to logging I/O; expose the
                # failure separately so monitoring loss cannot be mistaken for success.
                self.log_write_errors += 1
                logging.getLogger(__name__).exception(
                    "Could not append a structured prediction record."
                )

    def _append_encoded_line(self, encoded: bytes) -> None:
        with self.log_path.open("a+b") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            if size:
                stream.seek(-1, os.SEEK_END)
                last_byte = stream.read(1)
                if last_byte not in (b"\n", b"\r"):
                    stream.write(b"\n")
            stream.write(encoded)
            stream.flush()

    def snapshot(self) -> dict[str, Any]:
        """Return a consistent, JSON-friendly copy of current metrics."""
        with self._lock:
            latency_values = np.asarray(tuple(self._latencies_ms), dtype=float)
            if latency_values.size:
                p50, p95, p99 = np.percentile(
                    latency_values, [50, 95, 99], method="linear"
                ).tolist()
                percentiles: dict[str, float | None] = {
                    "p50": float(p50),
                    "p95": float(p95),
                    "p99": float(p99),
                }
            else:
                percentiles = {"p50": None, "p95": None, "p99": None}

            flag_count = len(self._cancellation_flags)
            flagged_share = (
                float(sum(self._cancellation_flags) / flag_count)
                if flag_count
                else None
            )
            return {
                "total_prediction_requests": self.total_prediction_requests,
                "total_errors": self.total_errors,
                "log_write_errors": self.log_write_errors,
                "cancellation_flagged_share": flagged_share,
                "cancellation_window_count": flag_count,
                "cancellation_window_capacity": MAX_CANCELLATION_FLAGS,
                "latency_sample_count": int(latency_values.size),
                "latency_window_capacity": MAX_LATENCY_SAMPLES,
                "latency_percentiles_ms": percentiles,
                "records_written": self.records_written,
            }