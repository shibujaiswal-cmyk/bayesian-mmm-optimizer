"""FastAPI backend serving Bayesian MMM metrics, budget optimization, and CSV validation."""

from __future__ import annotations

import io
import json
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from mmm_engine.optimizer import (
    DEMO_MODEL_PATH,
    DEMO_SUMMARY_PATH,
    BudgetOptimizer,
    OptimizationRequest,
    OptimizationResult,
)
from mmm_engine.validation import ValidationReport, validate_dataframe


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load pre-fitted demo artifacts once on server startup."""
    app.state.demo_summary = None
    app.state.optimizer = None

    if DEMO_SUMMARY_PATH.exists():
        app.state.demo_summary = json.loads(
            DEMO_SUMMARY_PATH.read_text(encoding="utf-8")
        )
        app.state.optimizer = BudgetOptimizer.from_artifacts(
            summary_path=DEMO_SUMMARY_PATH,
            model_path=DEMO_MODEL_PATH,
        )

    yield

    # Clean up references on shutdown
    app.state.demo_summary = None
    app.state.optimizer = None


app = FastAPI(
    title="Bayesian MMM & Budget Optimizer API",
    description=(
        "Inference and validation API for Marketing Mix Modeling, "
        "diminishing-returns diagnostics, and constrained budget allocation."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _require_artifacts() -> tuple[dict[str, Any], BudgetOptimizer]:
    """Return loaded demo artifacts or raise HTTP 503 if not yet trained."""
    summary = getattr(app.state, "demo_summary", None)
    optimizer = getattr(app.state, "optimizer", None)

    if summary is None or optimizer is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Demo model artifacts not found. Run 'python -m mmm_engine.model' "
                "first to generate data/artifacts/demo_summary.json."
            ),
        )
    return summary, optimizer


@app.get("/health", tags=["System"])
def health_check() -> dict[str, Any]:
    """Check API liveness and whether model artifacts loaded cleanly."""
    summary = getattr(app.state, "demo_summary", None)
    loaded = summary is not None
    return {
        "status": "ok",
        "artifacts_loaded": loaded,
        "train_weeks": summary["train_weeks"] if loaded else 0,
        "diagnostics_passed": (
            summary["diagnostics"]["passed"] if loaded else False
        ),
    }


@app.get("/demo/metrics", tags=["MMM Demo"])
def get_demo_metrics() -> dict[str, Any]:
    """Return pre-computed ROAS, saturation curves, adstock profiles, and diagnostics."""
    summary, _ = _require_artifacts()
    return summary


@app.post("/optimize", response_model=OptimizationResult, tags=["Optimizer"])
def optimize_budget(request: OptimizationRequest) -> OptimizationResult:
    """Solve for the revenue-maximizing channel split under budget and guardrail constraints."""
    _, optimizer = _require_artifacts()
    try:
        return optimizer.optimize(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/validate-csv", response_model=ValidationReport, tags=["Validation"])
async def validate_uploaded_csv(file: UploadFile = File(...)) -> ValidationReport:
    """Validate a user-uploaded weekly marketing CSV before Bayesian training."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(
            status_code=400,
            detail="Invalid file type. Please upload a .csv file.",
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Could not parse CSV file: {exc}",
        ) from exc

    return validate_dataframe(df)