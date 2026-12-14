"""Core Bayesian MMM training, convergence diagnostics, and artifact export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from pydantic import BaseModel, Field
from pymc_marketing.mmm import GeometricAdstock, LogisticSaturation, MMM
from sklearn.metrics import mean_absolute_percentage_error, r2_score

from mmm_engine.config import (
    ARTIFACTS_DIR,
    DATA_SCHEMA,
    DEMO_CSV_PATH,
    DIAGNOSTICS,
    GROUND_TRUTH_PATH,
    MODEL_SETTINGS,
)
from mmm_engine.validation import validate_dataframe

DEMO_MODEL_PATH: Path = ARTIFACTS_DIR / "demo_mmm_model.nc"
DEMO_SUMMARY_PATH: Path = ARTIFACTS_DIR / "demo_summary.json"
TREND_COL: str = "trend_idx"


class ModelDiagnostics(BaseModel):
    """Structured convergence and holdout accuracy report."""

    passed: bool
    divergences: int
    max_rhat: float
    min_ess_bulk: float
    min_ess_tail: float
    holdout_r2: float
    holdout_mape: float
    holdout_ci95_coverage: float
    failed_checks: list[str] = Field(default_factory=list)


def prepare_train_holdout(
    df: pd.DataFrame,
    holdout_weeks: int = MODEL_SETTINGS.holdout_weeks,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series, pd.DataFrame]:
    """Sort chronologically, add an internal linear trend, and split train vs. holdout."""
    work_df = df.copy()
    work_df[DATA_SCHEMA.date_col] = pd.to_datetime(work_df[DATA_SCHEMA.date_col])
    work_df = work_df.sort_values(DATA_SCHEMA.date_col).reset_index(drop=True)

    # Scaled linear trend (O(1) scale keeps MCMC sampling smooth without changing CSV schema)
    work_df[TREND_COL] = np.arange(len(work_df), dtype=float) / 100.0

    feature_cols = (
        [DATA_SCHEMA.date_col]
        + list(DATA_SCHEMA.channel_cols)
        + list(DATA_SCHEMA.control_cols)
        + [TREND_COL]
    )

    train_df = work_df.iloc[:-holdout_weeks].copy()
    test_df = work_df.iloc[-holdout_weeks:].copy()

    X_train = train_df[feature_cols].reset_index(drop=True)
    y_train = train_df[DATA_SCHEMA.target_col].reset_index(drop=True).rename("y")
    X_test = test_df[feature_cols].reset_index(drop=True)
    y_test = test_df[DATA_SCHEMA.target_col].reset_index(drop=True).rename("y")

    return X_train, y_train, X_test, y_test, work_df


def build_mmm() -> MMM:
    """Instantiate PyMC-Marketing MMM with geometric adstock and logistic saturation."""
    return MMM(
        date_column=DATA_SCHEMA.date_col,
        channel_columns=list(DATA_SCHEMA.channel_cols),
        control_columns=list(DATA_SCHEMA.control_cols) + [TREND_COL],
        adstock=GeometricAdstock(l_max=MODEL_SETTINGS.adstock_max_lag),
        saturation=LogisticSaturation(),
        yearly_seasonality=MODEL_SETTINGS.yearly_seasonality,
    )


def _register_original_scale_vars(mmm: MMM) -> None:
    """Register dollar-scale deterministic nodes supported by the current model graph."""
    candidates = [
        "y",
        "intercept_contribution",
        "channel_contribution",
        "control_contribution",
        "yearly_seasonality_contribution",
        "fourier_contribution",
    ]
    for var_name in candidates:
        try:
            mmm.add_original_scale_contribution_variable([var_name])
        except (ValueError, KeyError):
            continue


def _get_target_scale(mmm: MMM, y_train: pd.Series) -> float:
    """Read target scaling factor used internally by PyMC-Marketing."""
    try:
        scales = mmm.get_scales_as_xarray()
        if "target_scale" in scales:
            return float(scales["target_scale"].values)
    except Exception:
        pass
    return float(np.max(np.abs(y_train)))


def _extract_holdout_draws(
    mmm: MMM,
    X_test: pd.DataFrame,
    y_train: pd.Series,
) -> np.ndarray:
    """Return posterior predictive draws on the holdout set in original dollar scale.

    Output shape: (n_samples, n_test_weeks)
    """
    pp = mmm.sample_posterior_predictive(
        X_test,
        extend_idata=False,
        combined=True,
        include_last_observations=True,
        random_seed=MODEL_SETTINGS.random_seed,
    )

    if isinstance(pp, xr.Dataset):
        if "y_original_scale" in pp.data_vars:
            da = pp["y_original_scale"]
            already_original = True
        else:
            da = pp["y"]
            already_original = False
    else:
        da = pp
        already_original = False

    # Keep strictly the holdout window at the end of the date axis
    if "date" in da.dims:
        da = da.isel(date=slice(-len(X_test), None))

    # Stack chain/draw if not already combined into a single sample axis
    if "sample" in da.dims:
        draws = da.transpose("sample", "date").to_numpy()
    elif {"chain", "draw"}.issubset(da.dims):
        draws = (
            da.stack(sample=("chain", "draw"))
            .transpose("sample", "date")
            .to_numpy()
        )
    else:
        draws = np.atleast_2d(da.to_numpy())

    # Guard against scaled-unit returns (e.g., 0..1 instead of dollars)
    target_scale = _get_target_scale(mmm, y_train)
    if not already_original and float(np.mean(draws)) < 10.0 and target_scale > 100.0:
        draws = draws * target_scale

    return draws


def evaluate_model(
    mmm: MMM,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[ModelDiagnostics, dict[str, Any]]:
    """Run MCMC convergence checks and out-of-sample holdout evaluation."""
    idata = mmm.idata

    # 1. Count divergent transitions across all chains
    divergences = int(idata.sample_stats["diverging"].sum().item())

    # 2. Compute R-hat and ESS across core sampled parameters
    posterior_vars = set(idata.posterior.data_vars)
    core_params = [
        v
        for v in [
            "adstock_alpha",
            "saturation_lam",
            "saturation_beta",
            "gamma_control",
            "gamma_fourier",
            "intercept_contribution",
            "y_sigma",
        ]
        if v in posterior_vars
    ]
    summary_df = az.summary(idata, var_names=core_params)

    max_rhat = float(summary_df["r_hat"].dropna().max())
    min_ess_bulk = float(summary_df["ess_bulk"].dropna().min())
    min_ess_tail = float(summary_df["ess_tail"].dropna().min())

    # 3. Evaluate out-of-sample holdout predictions
    holdout_draws = _extract_holdout_draws(mmm, X_test, y_train)
    y_true = y_test.to_numpy(dtype=float)
    y_pred_mean = holdout_draws.mean(axis=0)
    y_pred_low = np.percentile(holdout_draws, 2.5, axis=0)
    y_pred_high = np.percentile(holdout_draws, 97.5, axis=0)

    holdout_r2 = float(r2_score(y_true, y_pred_mean))
    holdout_mape = float(mean_absolute_percentage_error(y_true, y_pred_mean))
    ci95_coverage = float(
        np.mean((y_true >= y_pred_low) & (y_true <= y_pred_high))
    )

    # 4. Enforce hard quality gates from config.py
    failed_checks: list[str] = []
    if divergences > DIAGNOSTICS.max_divergences:
        failed_checks.append(
            f"Divergences={divergences} (max allowed: {DIAGNOSTICS.max_divergences})"
        )
    if max_rhat > DIAGNOSTICS.max_rhat:
        failed_checks.append(
            f"Max R-hat={max_rhat:.4f} (max allowed: {DIAGNOSTICS.max_rhat})"
        )
    if min_ess_bulk < DIAGNOSTICS.min_ess:
        failed_checks.append(
            f"Min bulk ESS={min_ess_bulk:.0f} (min required: {DIAGNOSTICS.min_ess})"
        )
    if min_ess_tail < DIAGNOSTICS.min_ess:
        failed_checks.append(
            f"Min tail ESS={min_ess_tail:.0f} (min required: {DIAGNOSTICS.min_ess})"
        )
    if holdout_r2 < DIAGNOSTICS.min_holdout_r2:
        failed_checks.append(
            f"Holdout R2={holdout_r2:.3f} (min required: {DIAGNOSTICS.min_holdout_r2})"
        )
    if holdout_mape > DIAGNOSTICS.max_holdout_mape:
        failed_checks.append(
            f"Holdout MAPE={holdout_mape:.3%} (max allowed: {DIAGNOSTICS.max_holdout_mape:.1%})"
        )

    diagnostics = ModelDiagnostics(
        passed=len(failed_checks) == 0,
        divergences=divergences,
        max_rhat=round(max_rhat, 4),
        min_ess_bulk=round(min_ess_bulk, 1),
        min_ess_tail=round(min_ess_tail, 1),
        holdout_r2=round(holdout_r2, 4),
        holdout_mape=round(holdout_mape, 4),
        holdout_ci95_coverage=round(ci95_coverage, 4),
        failed_checks=failed_checks,
    )

    holdout_series: dict[str, Any] = {
        "dates": X_test[DATA_SCHEMA.date_col].dt.strftime("%Y-%m-%d").tolist(),
        "actual": np.round(y_true, 2).tolist(),
        "predicted_mean": np.round(y_pred_mean, 2).tolist(),
        "ci95_low": np.round(y_pred_low, 2).tolist(),
        "ci95_high": np.round(y_pred_high, 2).tolist(),
    }
    return diagnostics, holdout_series


def build_summary_artifact(
    mmm: MMM,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    diagnostics: ModelDiagnostics,
    holdout_series: dict[str, Any],
) -> dict[str, Any]:
    """Extract compact JSON-ready metrics, ROAS intervals, and curves for API & UI."""
    posterior = mmm.idata.posterior
    target_scale = _get_target_scale(mmm, y_train)

    if "channel_contribution_original_scale" in posterior.data_vars:
        ch_contrib = posterior["channel_contribution_original_scale"]
    else:
        ch_contrib = posterior["channel_contribution"] * target_scale

    # Stack (chain, draw) -> sample for clean percentile calculations
    ch_samples = ch_contrib.stack(sample=("chain", "draw"))
    alpha_samples = posterior["adstock_alpha"].stack(sample=("chain", "draw"))
    lam_samples = posterior["saturation_lam"].stack(sample=("chain", "draw"))
    beta_samples = posterior["saturation_beta"].stack(sample=("chain", "draw"))

    channel_metrics: dict[str, dict[str, Any]] = {}
    saturation_curves: dict[str, dict[str, Any]] = {}
    adstock_profiles: dict[str, list[float]] = {}
    total_media_mean = 0.0

    for ch in DATA_SCHEMA.channel_cols:
        total_spend = float(X_train[ch].sum())
        max_spend = float(X_train[ch].max())
        avg_weekly_spend = float(X_train[ch].mean())

        # Posterior distribution of total attributed revenue and ROAS
        contrib_per_draw = ch_samples.sel(channel=ch).sum(dim="date").to_numpy()
        roas_per_draw = contrib_per_draw / total_spend

        alpha_vals = alpha_samples.sel(channel=ch).to_numpy()
        lam_vals = lam_samples.sel(channel=ch).to_numpy()
        beta_vals = beta_samples.sel(channel=ch).to_numpy()

        contrib_mean = float(np.mean(contrib_per_draw))
        total_media_mean += contrib_mean

        channel_metrics[ch] = {
            "total_spend": round(total_spend, 2),
            "avg_weekly_spend": round(avg_weekly_spend, 2),
            "max_weekly_spend": round(max_spend, 2),
            "contribution_mean": round(contrib_mean, 2),
            "contribution_ci95": [
                round(float(np.percentile(contrib_per_draw, 2.5)), 2),
                round(float(np.percentile(contrib_per_draw, 97.5)), 2),
            ],
            "roas_mean": round(float(np.mean(roas_per_draw)), 4),
            "roas_ci95": [
                round(float(np.percentile(roas_per_draw, 2.5)), 4),
                round(float(np.percentile(roas_per_draw, 97.5)), 4),
            ],
            "adstock_alpha_mean": round(float(np.mean(alpha_vals)), 4),
            "adstock_alpha_ci95": [
                round(float(np.percentile(alpha_vals, 2.5)), 4),
                round(float(np.percentile(alpha_vals, 97.5)), 4),
            ],
            "saturation_lam_mean": round(float(np.mean(lam_vals)), 4),
            "saturation_lam_ci95": [
                round(float(np.percentile(lam_vals, 2.5)), 4),
                round(float(np.percentile(lam_vals, 97.5)), 4),
            ],
            "saturation_beta_dollars_mean": round(
                float(np.mean(beta_vals) * target_scale), 2
            ),
        }

        # Pre-compute smooth logistic saturation curve (0 to 1.5x max observed weekly spend)
        spend_grid = np.linspace(0.0, max_spend * 1.5, 60)
        x_scaled = spend_grid / max_spend
        lam_mean = float(np.mean(lam_vals))
        beta_dollars = float(np.mean(beta_vals) * target_scale)

        response_grid = beta_dollars * (
            (1.0 - np.exp(-lam_mean * x_scaled))
            / (1.0 + np.exp(-lam_mean * x_scaled))
        )
        curr_x = avg_weekly_spend / max_spend
        curr_response = beta_dollars * (
            (1.0 - np.exp(-lam_mean * curr_x))
            / (1.0 + np.exp(-lam_mean * curr_x))
        )

        saturation_curves[ch] = {
            "spend_grid": np.round(spend_grid, 2).tolist(),
            "response_mean": np.round(response_grid, 2).tolist(),
            "current_avg_spend": round(avg_weekly_spend, 2),
            "current_avg_response": round(float(curr_response), 2),
        }

        # Pre-compute normalized weekly adstock decay weights (lag 0 .. l_max-1)
        alpha_mean = float(np.mean(alpha_vals))
        raw_weights = np.array(
            [alpha_mean**lag for lag in range(MODEL_SETTINGS.adstock_max_lag)]
        )
        norm_weights = raw_weights / raw_weights.sum()
        adstock_profiles[ch] = np.round(norm_weights, 4).tolist()

    total_train_revenue = float(y_train.sum())
    baseline_and_other = max(0.0, total_train_revenue - total_media_mean)

    return {
        "train_weeks": len(X_train),
        "train_date_start": X_train[DATA_SCHEMA.date_col].iloc[0].strftime("%Y-%m-%d"),
        "train_date_end": X_train[DATA_SCHEMA.date_col].iloc[-1].strftime("%Y-%m-%d"),
        "target_scale": round(target_scale, 2),
        "total_train_revenue": round(total_train_revenue, 2),
        "total_media_contribution": round(total_media_mean, 2),
        "baseline_and_controls_contribution": round(baseline_and_other, 2),
        "diagnostics": diagnostics.model_dump(),
        "channels": channel_metrics,
        "saturation_curves": saturation_curves,
        "adstock_profiles": adstock_profiles,
        "holdout": holdout_series,
    }


def train_and_save_demo(
    csv_path: Path = DEMO_CSV_PATH,
    model_path: Path = DEMO_MODEL_PATH,
    summary_path: Path = DEMO_SUMMARY_PATH,
) -> tuple[MMM, dict[str, Any]]:
    """End-to-end training pipeline: validate -> split -> fit -> diagnose -> save."""
    df = pd.read_csv(csv_path)
    report = validate_dataframe(df)
    if not report.is_valid:
        raise ValueError(f"CSV validation failed: {report.errors}")

    X_train, y_train, X_test, y_test, _ = prepare_train_holdout(df)

    mmm = build_mmm()
    mmm.build_model(X_train, y_train)
    _register_original_scale_vars(mmm)

    print("1/4 Running prior predictive check...")
    mmm.sample_prior_predictive(
        X_train,
        y_train,
        samples=500,
        random_seed=MODEL_SETTINGS.random_seed,
    )

    print("2/4 Fitting Bayesian MMM with nutpie sampler (typically 1-3 mins on CPU)...")
    try:
        mmm.fit(
            X=X_train,
            y=y_train,
            chains=MODEL_SETTINGS.chains,
            tune=MODEL_SETTINGS.tune,
            draws=MODEL_SETTINGS.draws,
            target_accept=MODEL_SETTINGS.target_accept,
            nuts_sampler="nutpie",
            random_seed=MODEL_SETTINGS.random_seed,
        )
    except Exception as exc:
        print(f"nutpie unavailable ({exc}); falling back to default PyMC NUTS sampler...")
        mmm.fit(
            X=X_train,
            y=y_train,
            chains=MODEL_SETTINGS.chains,
            tune=MODEL_SETTINGS.tune,
            draws=MODEL_SETTINGS.draws,
            target_accept=MODEL_SETTINGS.target_accept,
            random_seed=MODEL_SETTINGS.random_seed,
        )

    print("3/4 Running convergence diagnostics and 12-week holdout evaluation...")
    diagnostics, holdout_series = evaluate_model(mmm, X_test, y_train, y_test)
    summary = build_summary_artifact(mmm, X_train, y_train, diagnostics, holdout_series)

    print("4/4 Saving model artifact and summary JSON...")
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    mmm.save(str(model_path))
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    return mmm, summary


if __name__ == "__main__":
    _, demo_summary = train_and_save_demo()
    diag = demo_summary["diagnostics"]

    print("\n=== DIAGNOSTICS GATE ===")
    print(f"Passed all gates : {diag['passed']}")
    print(f"Divergences      : {diag['divergences']}")
    print(f"Max R-hat        : {diag['max_rhat']}")
    print(f"Min ESS (bulk)   : {diag['min_ess_bulk']}")
    print(f"Min ESS (tail)   : {diag['min_ess_tail']}")
    print(f"Holdout R2       : {diag['holdout_r2']}")
    print(f"Holdout MAPE     : {diag['holdout_mape']:.2%}")
    print(f"95% CI Coverage  : {diag['holdout_ci95_coverage']:.1%}")
    if diag["failed_checks"]:
        print("Failed checks    :", diag["failed_checks"])

    if GROUND_TRUTH_PATH.exists():
        truth = json.loads(GROUND_TRUTH_PATH.read_text(encoding="utf-8"))
        print("\n=== GROUND-TRUTH ROAS RECOVERY ===")
        for ch, est in demo_summary["channels"].items():
            true_roas = truth["channels"][ch]["true_roas"]
            lo, hi = est["roas_ci95"]
            inside = "YES" if lo <= true_roas <= hi else "NO"
            print(
                f"  {ch:14s} | True: {true_roas:.2f} | "
                f"Est: {est['roas_mean']:.2f} [{lo:.2f}, {hi:.2f}] | In 95% CI: {inside}"
            )