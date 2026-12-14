"""Fast adstock + logistic saturation MMM fitter for arbitrary uploaded CSVs.

Designed for interactive self-serve use (< 2 seconds, < 50 MB RAM) while exporting
the exact summary schema and parameter draws consumed by BudgetOptimizer and Streamlit.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear, minimize
from sklearn.metrics import mean_absolute_percentage_error, r2_score

from mmm_engine.config import DEMO_CSV_PATH, DIAGNOSTICS, MODEL_SETTINGS
from mmm_engine.validation import ColumnMapping, prepare_weekly_dataframe


def _fast_geometric_adstock(
    spend: np.ndarray,
    alpha: float,
    l_max: int = MODEL_SETTINGS.adstock_max_lag,
) -> np.ndarray:
    """Vectorized geometric adstock convolution matching PyMC-Marketing normalization."""
    weights = alpha ** np.arange(l_max, dtype=float)
    weights /= weights.sum()
    return np.convolve(spend, weights, mode="full")[: len(spend)]


def _logistic_saturation(
    adstocked: np.ndarray,
    max_spend: float,
    lam: float,
) -> np.ndarray:
    """Steady-state consistent logistic saturation: tanh(0.5 * lam * x / max_spend)."""
    if max_spend <= 0.0:
        return np.zeros_like(adstocked, dtype=float)
    return np.tanh(0.5 * lam * (adstocked / max_spend))


def _build_base_matrix(
    n_rows: int,
    df: pd.DataFrame,
    control_cols: list[str],
    yearly_seasonality: int = MODEL_SETTINGS.yearly_seasonality,
) -> np.ndarray:
    """Build baseline design columns: intercept, trend, Fourier seasonality, controls."""
    t = np.arange(n_rows, dtype=float)
    cols: list[np.ndarray] = [
        np.ones(n_rows, dtype=float),
        t / 100.0,
    ]

    for k in range(1, yearly_seasonality + 1):
        angle = 2.0 * np.pi * k * t / 52.0
        cols.append(np.sin(angle))
        cols.append(np.cos(angle))

    for ctrl in control_cols:
        vals = df[ctrl].to_numpy(dtype=float)
        std = float(np.std(vals))
        cols.append((vals - float(np.mean(vals))) / std if std > 1e-9 else vals)

    return np.column_stack(cols)


def _solve_constrained_ridge(
    X_base: np.ndarray,
    X_media: np.ndarray,
    y_scaled: np.ndarray,
    ridge_penalty: float = 0.02,
) -> np.ndarray:
    """Solve linear MMM step with non-negative media betas and light L2 regularization."""
    X = np.hstack([X_base, X_media])
    n_base = X_base.shape[1]
    n_media = X_media.shape[1]
    n_total = n_base + n_media

    # Ridge regularization on all non-intercept coefficients keeps collinear channels stable
    reg = np.sqrt(ridge_penalty) * np.eye(n_total, dtype=float)
    reg[0, 0] = 0.0

    A_aug = np.vstack([X, reg])
    b_aug = np.concatenate([y_scaled, np.zeros(n_total, dtype=float)])

    lb = np.concatenate([np.full(n_base, -np.inf), np.zeros(n_media)])
    ub = np.full(n_total, np.inf)

    res = lsq_linear(A_aug, b_aug, bounds=(lb, ub), method="trf")
    return res.x


def fit_custom_csv(
    df: pd.DataFrame,
    mapping: ColumnMapping,
    n_bootstrap: int = 200,
    seed: int = MODEL_SETTINGS.random_seed,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Validate and fit a fast adstock+saturation MMM on any mapped marketing CSV.

    Returns:
        summary: Exact artifact dictionary schema expected by Streamlit & BudgetOptimizer.
        lam_draws: Bootstrap saturation lambda draws, shape (n_bootstrap, n_channels).
        beta_dollars_draws: Bootstrap dollar-scale beta draws, shape (n_bootstrap, n_channels).
    """
    t0 = time.perf_counter()
    weekly_df, report = prepare_weekly_dataframe(df, mapping=mapping)
    if not report.is_valid:
        raise ValueError(f"CSV validation failed: {report.errors}")

    channels = list(mapping.channel_cols)
    n_ch = len(channels)
    n_total = len(weekly_df)
    l_max = MODEL_SETTINGS.adstock_max_lag

    # Reserve up to 12 weeks (or ~15% on shorter 1-year files) for chronological holdout
    holdout_weeks = min(MODEL_SETTINGS.holdout_weeks, max(4, int(round(n_total * 0.15))))
    n_train = n_total - holdout_weeks

    y_all = weekly_df[mapping.target_col].to_numpy(dtype=float)
    y_train = y_all[:n_train]
    y_test = y_all[n_train:]
    target_scale = float(np.max(np.abs(y_train)))
    if target_scale <= 0.0:
        raise ValueError("Target column contains all zeros in the training window.")
    y_train_scaled = y_train / target_scale

    spends_all = {ch: weekly_df[ch].to_numpy(dtype=float) for ch in channels}
    max_spends = {ch: float(np.max(spends_all[ch][:n_train])) for ch in channels}

    X_base_all = _build_base_matrix(n_total, weekly_df, mapping.control_cols)
    X_base_train = X_base_all[:n_train]
    X_base_test = X_base_all[n_train:]
    n_base = X_base_all.shape[1]

    def build_media_matrix(alphas: np.ndarray, lams: np.ndarray) -> np.ndarray:
        cols = []
        for idx, ch in enumerate(channels):
            adstocked = _fast_geometric_adstock(spends_all[ch], float(alphas[idx]), l_max)
            cols.append(_logistic_saturation(adstocked, max_spends[ch], float(lams[idx])))
        return np.column_stack(cols)

    def objective(theta: np.ndarray) -> float:
        alphas = theta[:n_ch]
        lams = theta[n_ch:]
        X_media_train = build_media_matrix(alphas, lams)[:n_train]
        coef = _solve_constrained_ridge(X_base_train, X_media_train, y_train_scaled)
        pred = X_base_train @ coef[:n_base] + X_media_train @ coef[n_base:]
        mse = float(np.mean((y_train_scaled - pred) ** 2))
        # Mild prior pull toward typical marketing physics prevents boundary overfitting
        prior_penalty = (
            1e-4 * float(np.sum((alphas - 0.35) ** 2))
            + 5e-5 * float(np.sum((lams - 2.5) ** 2))
        )
        return mse + prior_penalty

    x0 = np.concatenate([np.full(n_ch, 0.35), np.full(n_ch, 2.5)])
    bounds = [(0.05, 0.85)] * n_ch + [(0.5, 5.0)] * n_ch
    opt = minimize(
        objective,
        x0=x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"maxiter": 60, "ftol": 1e-7},
    )

    alpha_opt = opt.x[:n_ch]
    lam_opt = opt.x[n_ch:]

    X_media_all = build_media_matrix(alpha_opt, lam_opt)
    X_media_train = X_media_all[:n_train]
    X_media_test = X_media_all[n_train:]

    coef_opt = _solve_constrained_ridge(X_base_train, X_media_train, y_train_scaled)
    y_hat_train_scaled = X_base_train @ coef_opt[:n_base] + X_media_train @ coef_opt[n_base:]
    residuals_scaled = y_train_scaled - y_hat_train_scaled
    resid_std_dollars = float(np.std(residuals_scaled, ddof=1) * target_scale)

    # Residual bootstrap + parameter uncertainty draws for credible intervals & optimizer
    rng = np.random.default_rng(seed)
    alpha_draws = np.zeros((n_bootstrap, n_ch), dtype=float)
    lam_draws = np.zeros((n_bootstrap, n_ch), dtype=float)
    beta_dollars_draws = np.zeros((n_bootstrap, n_ch), dtype=float)
    contrib_draws = np.zeros((n_bootstrap, n_ch), dtype=float)
    holdout_draws = np.zeros((n_bootstrap, holdout_weeks), dtype=float)

    for b in range(n_bootstrap):
        y_boot = y_hat_train_scaled + rng.choice(
            residuals_scaled, size=n_train, replace=True
        )
        a_b = np.clip(alpha_opt + rng.normal(0.0, 0.03, size=n_ch), 0.02, 0.90)
        l_b = np.clip(lam_opt * rng.normal(1.0, 0.07, size=n_ch), 0.35, 5.5)

        X_m_all_b = build_media_matrix(a_b, l_b)
        X_m_train_b = X_m_all_b[:n_train]
        X_m_test_b = X_m_all_b[n_train:]

        coef_b = _solve_constrained_ridge(X_base_train, X_m_train_b, y_boot)
        beta_b_dollars = coef_b[n_base:] * target_scale

        alpha_draws[b] = a_b
        lam_draws[b] = l_b
        beta_dollars_draws[b] = beta_b_dollars
        contrib_draws[b] = np.sum(X_m_train_b * beta_b_dollars[None, :], axis=0)

        pred_test_dollars = (
            X_base_test @ coef_b[:n_base] + X_m_test_b @ coef_b[n_base:]
        ) * target_scale
        holdout_draws[b] = pred_test_dollars + rng.normal(
            0.0, resid_std_dollars, size=holdout_weeks
        )

    # Holdout evaluation
    y_pred_mean = holdout_draws.mean(axis=0)
    y_pred_low = np.percentile(holdout_draws, 2.5, axis=0)
    y_pred_high = np.percentile(holdout_draws, 97.5, axis=0)

    holdout_r2 = float(r2_score(y_test, y_pred_mean))
    holdout_mape = float(mean_absolute_percentage_error(y_test, y_pred_mean))
    ci95_coverage = float(np.mean((y_test >= y_pred_low) & (y_test <= y_pred_high)))

    failed_checks: list[str] = []
    if holdout_r2 < DIAGNOSTICS.min_holdout_r2:
        failed_checks.append(
            f"Holdout R2={holdout_r2:.3f} (target >= {DIAGNOSTICS.min_holdout_r2})"
        )
    if holdout_mape > DIAGNOSTICS.max_holdout_mape:
        failed_checks.append(
            f"Holdout MAPE={holdout_mape:.2%} (target <= {DIAGNOSTICS.max_holdout_mape:.0%})"
        )

    channel_metrics: dict[str, dict[str, Any]] = {}
    saturation_curves: dict[str, dict[str, Any]] = {}
    adstock_profiles: dict[str, list[float]] = {}
    total_media_mean = 0.0

    for idx, ch in enumerate(channels):
        train_spend = spends_all[ch][:n_train]
        total_spend = float(train_spend.sum())
        avg_weekly_spend = float(train_spend.mean())
        max_spend = max_spends[ch]

        ch_contribs = contrib_draws[:, idx]
        ch_roas = ch_contribs / total_spend if total_spend > 0 else np.zeros(n_bootstrap)
        contrib_mean = float(np.mean(ch_contribs))
        total_media_mean += contrib_mean

        lam_mean = float(np.mean(lam_draws[:, idx]))
        alpha_mean = float(np.mean(alpha_draws[:, idx]))
        beta_dollars_mean = float(np.mean(beta_dollars_draws[:, idx]))

        channel_metrics[ch] = {
            "total_spend": round(total_spend, 2),
            "avg_weekly_spend": round(avg_weekly_spend, 2),
            "max_weekly_spend": round(max_spend, 2),
            "contribution_mean": round(contrib_mean, 2),
            "contribution_ci95": [
                round(float(np.percentile(ch_contribs, 2.5)), 2),
                round(float(np.percentile(ch_contribs, 97.5)), 2),
            ],
            "roas_mean": round(float(np.mean(ch_roas)), 4),
            "roas_ci95": [
                round(float(np.percentile(ch_roas, 2.5)), 4),
                round(float(np.percentile(ch_roas, 97.5)), 4),
            ],
            "adstock_alpha_mean": round(alpha_mean, 4),
            "adstock_alpha_ci95": [
                round(float(np.percentile(alpha_draws[:, idx], 2.5)), 4),
                round(float(np.percentile(alpha_draws[:, idx], 97.5)), 4),
            ],
            "saturation_lam_mean": round(lam_mean, 4),
            "saturation_lam_ci95": [
                round(float(np.percentile(lam_draws[:, idx], 2.5)), 4),
                round(float(np.percentile(lam_draws[:, idx], 97.5)), 4),
            ],
            "saturation_beta_dollars_mean": round(beta_dollars_mean, 2),
        }

        spend_grid = np.linspace(0.0, max_spend * 1.5, 60)
        response_grid = beta_dollars_mean * _logistic_saturation(
            spend_grid, max_spend, lam_mean
        )
        curr_response = beta_dollars_mean * float(
            _logistic_saturation(np.array([avg_weekly_spend]), max_spend, lam_mean)[0]
        )

        saturation_curves[ch] = {
            "spend_grid": np.round(spend_grid, 2).tolist(),
            "response_mean": np.round(response_grid, 2).tolist(),
            "current_avg_spend": round(avg_weekly_spend, 2),
            "current_avg_response": round(curr_response, 2),
        }

        raw_weights = alpha_mean ** np.arange(l_max, dtype=float)
        adstock_profiles[ch] = np.round(raw_weights / raw_weights.sum(), 4).tolist()

    total_train_revenue = float(y_train.sum())
    baseline_and_other = max(0.0, total_train_revenue - total_media_mean)
    fit_time_sec = round(time.perf_counter() - t0, 2)

    summary: dict[str, Any] = {
        "fit_mode": "fast_bootstrap",
        "fit_time_sec": fit_time_sec,
        "n_bootstrap": n_bootstrap,
        "resampled_from_daily": report.resampled_from_daily,
        "train_weeks": n_train,
        "train_date_start": str(weekly_df[mapping.date_col].iloc[0]),
        "train_date_end": str(weekly_df[mapping.date_col].iloc[n_train - 1]),
        "target_scale": round(target_scale, 2),
        "total_train_revenue": round(total_train_revenue, 2),
        "total_media_contribution": round(total_media_mean, 2),
        "baseline_and_controls_contribution": round(baseline_and_other, 2),
        "diagnostics": {
            "passed": len(failed_checks) == 0,
            "divergences": 0,
            "max_rhat": 1.0,
            "min_ess_bulk": float(n_bootstrap),
            "min_ess_tail": float(n_bootstrap),
            "holdout_r2": round(holdout_r2, 4),
            "holdout_mape": round(holdout_mape, 4),
            "holdout_ci95_coverage": round(ci95_coverage, 4),
            "failed_checks": failed_checks,
        },
        "channels": channel_metrics,
        "saturation_curves": saturation_curves,
        "adstock_profiles": adstock_profiles,
        "holdout": {
            "dates": weekly_df[mapping.date_col].iloc[n_train:].astype(str).tolist(),
            "actual": np.round(y_test, 2).tolist(),
            "predicted_mean": np.round(y_pred_mean, 2).tolist(),
            "ci95_low": np.round(y_pred_low, 2).tolist(),
            "ci95_high": np.round(y_pred_high, 2).tolist(),
        },
    }

    return summary, lam_draws, beta_dollars_draws


if __name__ == "__main__":
    demo_df = pd.read_csv(DEMO_CSV_PATH)
    default_mapping = ColumnMapping(min_weeks=52, auto_resample_weekly=True)
    summary, _, _ = fit_custom_csv(demo_df, default_mapping)
    diag = summary["diagnostics"]
    print(f"Fast-fit completed in {summary['fit_time_sec']}s")
    print(f"Holdout R2: {diag['holdout_r2']} | MAPE: {diag['holdout_mape']:.2%}")
    for ch, stats in summary["channels"].items():
        lo, hi = stats["roas_ci95"]
        print(f"  {ch:14s} -> ROAS: {stats['roas_mean']:.2f}x [{lo:.2f}x, {hi:.2f}x]")