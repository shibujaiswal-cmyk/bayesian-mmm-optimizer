"""Tests for arbitrary CSV column mapping, daily resampling, fast fit, and dynamic optimization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mmm_engine.fast_fit import fit_custom_csv
from mmm_engine.optimizer import BudgetOptimizer, OptimizationRequest
from mmm_engine.validation import ColumnMapping, prepare_weekly_dataframe


def _make_custom_weekly_df(n_weeks: int = 80) -> pd.DataFrame:
    """Create a custom-named 3-channel marketing dataset with no control columns."""
    rng = np.random.default_rng(123)
    dates = pd.date_range("2024-01-01", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=float)

    tiktok = np.clip(rng.normal(10_000, 3_000, n_weeks), 1_000, 22_000)
    tv = np.clip(rng.normal(20_000, 5_000, n_weeks), 4_000, 40_000)
    search = np.clip(rng.normal(8_000, 2_000, n_weeks), 1_500, 16_000)

    sales = (
        30_000
        + 40 * t
        + 4_000 * np.sin(2 * np.pi * t / 52.0)
        + 25_000 * np.tanh(1.2 * tiktok / tiktok.max())
        + 35_000 * np.tanh(1.0 * tv / tv.max())
        + 22_000 * np.tanh(1.5 * search / search.max())
        + rng.normal(0, 1_800, n_weeks)
    )

    return pd.DataFrame(
        {
            "week_start": dates.strftime("%Y-%m-%d"),
            "tiktok_ads": np.round(tiktok, 2),
            "tv_spend": np.round(tv, 2),
            "paid_search": np.round(search, 2),
            "gross_sales": np.round(sales, 2),
        }
    )


def test_dynamic_mapping_accepts_arbitrary_columns_without_controls() -> None:
    df = _make_custom_weekly_df(80)
    mapping = ColumnMapping(
        date_col="week_start",
        target_col="gross_sales",
        channel_cols=["tiktok_ads", "tv_spend", "paid_search"],
        control_cols=[],
    )
    weekly_df, report = prepare_weekly_dataframe(df, mapping=mapping)

    assert report.is_valid is True
    assert report.n_rows == 80
    assert report.resampled_from_daily is False
    assert set(report.vif_scores.keys()) == {"tiktok_ads", "tv_spend", "paid_search"}
    assert len(weekly_df) == 80


def test_daily_csv_auto_resamples_to_complete_weeks() -> None:
    rng = np.random.default_rng(9)
    n_days = 420  # 60 full weeks
    dates = pd.date_range("2024-01-01", periods=n_days, freq="D")

    df = pd.DataFrame(
        {
            "day": dates.strftime("%Y-%m-%d"),
            "fb_spend": rng.uniform(500, 2_000, n_days),
            "influencer_spend": rng.uniform(200, 1_000, n_days),
            "orders_usd": rng.uniform(5_000, 15_000, n_days),
        }
    )
    mapping = ColumnMapping(
        date_col="day",
        target_col="orders_usd",
        channel_cols=["fb_spend", "influencer_spend"],
        control_cols=[],
        auto_resample_weekly=True,
    )
    weekly_df, report = prepare_weekly_dataframe(df, mapping=mapping)

    assert report.is_valid is True
    assert report.resampled_from_daily is True
    assert len(weekly_df) >= 58


def test_duplicate_role_assignment_is_rejected() -> None:
    df = _make_custom_weekly_df(80)
    bad_mapping = ColumnMapping(
        date_col="week_start",
        target_col="gross_sales",
        channel_cols=["tiktok_ads", "gross_sales"],
        control_cols=[],
    )
    _, report = prepare_weekly_dataframe(df, mapping=bad_mapping)

    assert report.is_valid is False
    assert any("multiple roles" in err for err in report.errors)


def test_fast_fit_and_dynamic_optimizer_work_end_to_end() -> None:
    df = _make_custom_weekly_df(80)
    mapping = ColumnMapping(
        date_col="week_start",
        target_col="gross_sales",
        channel_cols=["tiktok_ads", "tv_spend", "paid_search"],
        control_cols=[],
    )
    summary, lam_draws, beta_draws = fit_custom_csv(df, mapping, n_bootstrap=80)

    assert summary["fit_mode"] == "fast_bootstrap"
    assert summary["diagnostics"]["holdout_r2"] > 0.65
    assert list(summary["channels"].keys()) == ["tiktok_ads", "tv_spend", "paid_search"]

    optimizer = BudgetOptimizer(
        summary=summary,
        posterior_lam_draws=lam_draws,
        posterior_beta_dollars_draws=beta_draws,
    )
    result = optimizer.optimize(OptimizationRequest(total_budget=160_000.0, num_weeks=4))

    assert len(result.allocations) == 3
    allocated = sum(a.recommended_spend for a in result.allocations)
    assert allocated == pytest.approx(160_000.0, abs=0.10)
    assert result.optimal_projected_revenue >= result.current_projected_revenue