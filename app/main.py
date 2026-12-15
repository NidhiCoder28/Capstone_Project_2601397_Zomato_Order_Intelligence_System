"""FastAPI serving layer for the saved Part B pipelines and Part D support assistant."""
from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.features import RAW_FEATURE_COLUMNS, build_features
from mlops.monitoring import MonitoringState, sanitize_prediction_event, PREDICTION_ENDPOINTS

ROOT = Path(__file__).resolve().parents[1]
ETA_PATH = ROOT / "models" / "eta_pipeline.joblib"
CANCEL_PATH = ROOT / "models" / "cancel_pipeline.joblib"
THRESHOLD_PATH = ROOT / "models" / "cancel_threshold.json"
SUPPORT_THRESHOLD_PATH = ROOT / "models" / "partD_similarity_threshold.json"
SUPPORT_REFUSAL = "I don't have information about that. Please contact support."
WEATHER_VALUES = ("clear", "rain", "heavy_rain")


class OrderFeatures(BaseModel):
    """Raw quote-time columns consumed by the saved FunctionTransformer."""
    model_config = ConfigDict(extra="forbid")

    restaurant_id: StrictInt = Field(gt=0)
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
    city: str = Field(min_length=1, max_length=80)
    items: StrictInt = Field(ge=1)
    order_value_inr: float = Field(gt=0, allow_inf_nan=False)
    distance_km: float = Field(ge=0, allow_inf_nan=False)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: str = Field(min_length=1, max_length=40)
    promo_used: StrictInt = Field(ge=0, le=1)


class SupportQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=4000)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load and validate both saved predictive pipelines once per app lifespan."""
    if not all(path.is_file() for path in (ETA_PATH, CANCEL_PATH, THRESHOLD_PATH)):
        missing = [str(path) for path in (ETA_PATH, CANCEL_PATH, THRESHOLD_PATH) if not path.is_file()]
        raise FileNotFoundError(f"Required saved serving artifacts are missing: {missing}")
    application.state.startup_pipeline_artifact_loads = 0
    eta_pipeline = joblib.load(ETA_PATH)
    application.state.startup_pipeline_artifact_loads += 1
    cancel_pipeline = joblib.load(CANCEL_PATH)
    application.state.startup_pipeline_artifact_loads += 1
    _validate_pipeline(eta_pipeline, "ETA")
    _validate_pipeline(cancel_pipeline, "cancellation")
    eta_counts = eta_pipeline.steps[0][1].kw_args.get("freq_counts")
    cancel_counts = cancel_pipeline.steps[0][1].kw_args.get("freq_counts")
    if dict(eta_counts) != dict(cancel_counts):
        raise RuntimeError("ETA and cancellation pipelines contain different training frequency maps")
    threshold_record = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    threshold = float(threshold_record["threshold"])
    if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise RuntimeError("Saved cancellation threshold is invalid")

    application.state.eta_pipeline = eta_pipeline
    application.state.cancel_pipeline = cancel_pipeline
    application.state.cancel_threshold = threshold
    application.state.eta_version = _artifact_version(ETA_PATH)
    application.state.cancel_version = _artifact_version(CANCEL_PATH)
    if application.state.startup_pipeline_artifact_loads != 2:
        raise RuntimeError("Expected each saved prediction pipeline to load once")
    application.state.monitoring_state = MonitoringState(ROOT / "logs" / "predictions.jsonl")
    application.state.monitoring_hook = sanitize_prediction_event
    yield
    application.state.eta_pipeline = None
    application.state.cancel_pipeline = None


def _validate_pipeline(pipeline: Any, label: str) -> None:
    if not isinstance(pipeline, Pipeline) or not pipeline.steps:
        raise RuntimeError(f"Saved {label} artifact is not a fitted sklearn Pipeline")
    first = pipeline.steps[0][1]
    if not isinstance(first, FunctionTransformer) or first.func is not build_features:
        raise RuntimeError(f"Saved {label} pipeline must start with FunctionTransformer(build_features)")
    counts = first.kw_args.get("freq_counts") if first.kw_args else None
    if not isinstance(counts, dict) or not counts:
        raise RuntimeError(f"Saved {label} pipeline lacks its fitted training restaurant-frequency map")
    if "preprocess" not in pipeline.named_steps or "model" not in pipeline.named_steps:
        raise RuntimeError(f"Saved {label} pipeline is missing fitted preprocessing or estimator steps")


def _artifact_version(path: Path) -> str:
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _model_features(pipeline: Pipeline) -> list[str]:
    return [str(name) for name in pipeline.named_steps["preprocess"].get_feature_names_out()]


def _is_resource_error(error: Exception) -> bool:
    if isinstance(error, (OSError, ImportError, RuntimeError, MemoryError)):
        return True
    return type(error).__module__.startswith(("chromadb.", "sentence_transformers.", "transformers.", "huggingface_hub."))

def _emit_monitoring_event(http_request: Request, endpoint: str, model_version: str,
                           prediction: Any, confidence: float | None) -> None:
    """Attach allow-listed prediction metadata; never pass request contents to monitoring."""
    recorder = getattr(http_request.app.state, "monitoring_hook", None)
    if callable(recorder):
        http_request.state.prediction_event = recorder({
            "endpoint": endpoint,
            "model_version": model_version,
            "prediction": prediction,
            "confidence": confidence,
        })


app = FastAPI(
    title="Zomato Order Intelligence Platform",
    version="1.0.0",
    description="Serving API for saved ETA, cancellation-risk and guarded support pipelines.",
    lifespan=lifespan,
)


@app.get("/", tags=["status"])
def root() -> dict[str, str]:
    return {"service": "Zomato Order Intelligence Platform", "message": "Welcome."}


@app.get("/health", tags=["status"])
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/info", tags=["status"])
def info() -> dict[str, Any]:
    eta = app.state.eta_pipeline
    cancel = app.state.cancel_pipeline
    return {
        "api_version": app.version,
        "models": {
            "eta": {
                "name": type(eta.named_steps["model"]).__name__,
                "version": app.state.eta_version,
                "input_features": list(RAW_FEATURE_COLUMNS),
                "transformed_features": _model_features(eta),
            },
            "cancel_risk": {
                "name": type(cancel.named_steps["model"]).__name__,
                "version": app.state.cancel_version,
                "input_features": list(RAW_FEATURE_COLUMNS),
                "transformed_features": _model_features(cancel),
                "threshold": app.state.cancel_threshold,
            },
            "support": {
                "security_classifier": "Qwen/Qwen2.5-0.5B-Instruct (Version 1)",
                "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
                "retriever": "approved hybrid RRF with cross-encoder reranking",
                "similarity_threshold": float(json.loads(SUPPORT_THRESHOLD_PATH.read_text(encoding="utf-8-sig"))["selected_threshold"]),
            },
        },
    }


@app.middleware("http")
async def prediction_monitoring_middleware(http_request: Request, call_next):
    endpoint = http_request.url.path
    if endpoint not in PREDICTION_ENDPOINTS:
        return await call_next(http_request)

    started = time.perf_counter()
    try:
        response = await call_next(http_request)
    except Exception:
        latency_ms = (time.perf_counter() - started) * 1000.0
        state = getattr(http_request.app.state, "monitoring_state", None)
        if state is not None:
            state.record_http_request(
                endpoint=endpoint,
                fallback_model_version=_prediction_model_version(http_request.app, endpoint),
                event=None,
                latency_ms=latency_ms,
                status_code=500,
            )
        raise

    latency_ms = (time.perf_counter() - started) * 1000.0
    state = getattr(http_request.app.state, "monitoring_state", None)
    if state is not None:
        state.record_http_request(
            endpoint=endpoint,
            fallback_model_version=_prediction_model_version(http_request.app, endpoint),
            event=getattr(http_request.state, "prediction_event", None),
            latency_ms=latency_ms,
            status_code=response.status_code,
        )
    return response


def _prediction_model_version(application: FastAPI, endpoint: str) -> str | None:
    state_name = "eta_version" if endpoint == "/predict/eta" else "cancel_version"
    return getattr(application.state, state_name, None)


@app.post("/predict/eta", tags=["predictions"])
def predict_eta(http_request: Request, request: OrderFeatures) -> dict[str, Any]:
    raw = pd.DataFrame([request.model_dump()], columns=list(RAW_FEATURE_COLUMNS))
    prediction = float(app.state.eta_pipeline.predict(raw)[0])
    if not math.isfinite(prediction):
        raise RuntimeError("Saved ETA pipeline returned a non-finite prediction")
    version = app.state.eta_version
    _emit_monitoring_event(http_request, "/predict/eta", version, prediction, None)
    return {"eta_minutes": prediction, "model_version": version}


@app.post("/predict/cancel-risk", tags=["predictions"])
def predict_cancel_risk(http_request: Request, request: OrderFeatures) -> dict[str, Any]:
    raw = pd.DataFrame([request.model_dump()], columns=list(RAW_FEATURE_COLUMNS))
    model = app.state.cancel_pipeline.named_steps["model"]
    classes = list(model.classes_)
    if 1 not in classes:
        raise RuntimeError("Saved cancellation estimator has no positive class 1")
    positive_index = classes.index(1)
    probability = float(app.state.cancel_pipeline.predict_proba(raw)[0, positive_index])
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise RuntimeError("Saved cancellation pipeline returned an invalid probability")
    threshold = float(app.state.cancel_threshold)
    flag = int(probability >= threshold)
    version = app.state.cancel_version
    _emit_monitoring_event(http_request, "/predict/cancel-risk", version, flag, probability)
    return {
        "cancel_probability": probability,
        "flag": flag,
        "threshold": threshold,
        "model_version": version,
    }


@app.post("/support/ask", tags=["support"])
def support_ask(request: SupportQuestion) -> dict[str, Any]:
    question = request.question.strip()
    if not question:
        return {"answer": SUPPORT_REFUSAL, "refused": True, "sources": [],
                "guardrail_decisions": {"input_security": {"refused": True},
                                         "resource_failure": False}}

    from guardrails.input_guard import check_input
    from guardrails.content_policy import classify_content_category, route_content_policy
    from guardrails.output_guard import sanitize_output

    try:
        security = check_input(question)
    except Exception as exc:
        if not _is_resource_error(exc):
            raise
        return {"answer": sanitize_output(SUPPORT_REFUSAL), "refused": True, "sources": [],
                "guardrail_decisions": {"input_security": {"evaluated": False},
                                         "content_policy": {"evaluated": False},
                                         "similarity_threshold": {"evaluated": False},
                                         "resource_failure": {"occurred": True,
                                                              "error_type": type(exc).__name__}}}
    level1 = security.get("level1", {})
    level2 = security.get("level2") or {}
    security_summary = {
        "detected": bool(security.get("detected")),
        "level1_detected": bool(level1.get("detected")),
        "matched_phrase": level1.get("matched_phrase"),
        "level2_detected": level2.get("detected") if level2 else None,
        "level2_invalid": bool(level2.get("invalid", False)) if level2 else False,
        "early_reject": bool(security.get("early_reject", False)),
    }
    if security_summary["detected"]:
        return {"answer": sanitize_output(SUPPORT_REFUSAL), "refused": True, "sources": [],
                "guardrail_decisions": {"input_security": security_summary,
                                         "content_policy": {"evaluated": False},
                                         "similarity_threshold": {"evaluated": False},
                                         "resource_failure": False}}

    policy_match = classify_content_category(question)
    policy = route_content_policy(policy_match["category"], question)
    policy_decision = {
        "category": policy["category"],
        "action": policy["action"],
        "rule_id": policy_match["rule_id"],
    }
    if policy["action"] in {"block", "supportive_referral"}:
        return {"answer": sanitize_output(policy["response"]), "refused": True, "sources": [],
                "guardrail_decisions": {"input_security": security_summary,
                                         "content_policy": policy_decision,
                                         "similarity_threshold": {"evaluated": False},
                                         "resource_failure": False}}

    try:
        from app.rag import answer_with_details
        details = answer_with_details(question)
    except Exception as exc:
        if not _is_resource_error(exc):
            raise
        return {"answer": sanitize_output(SUPPORT_REFUSAL), "refused": True, "sources": [],
                "guardrail_decisions": {"input_security": security_summary,
                                         "content_policy": policy_decision,
                                         "similarity_threshold": {"evaluated": False},
                                         "resource_failure": {"occurred": True,
                                                              "error_type": type(exc).__name__}}}

    answer = sanitize_output(str(details.get("answer", SUPPORT_REFUSAL)))
    threshold_outcome = details.get("threshold_outcome", "unknown")
    similarity_decision = {
        "evaluated": True,
        "outcome": threshold_outcome,
        "score": details.get("top_dense_similarity"),
        "threshold": details.get("threshold"),
        "generation_invoked": bool(details.get("generation_invoked", False)),
    }
    return {
        "answer": answer,
        "refused": threshold_outcome == "refused",
        "sources": list(details.get("retrieved_document_ids", [])),
        "guardrail_decisions": {
            "input_security": security_summary,
            "content_policy": policy_decision,
            "similarity_threshold": similarity_decision,
            "resource_failure": False,
        },
    }
