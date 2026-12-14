"""Generate synthetic weekly marketing data with known ground-truth parameters."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mmm_engine.config import (
    DATA_SCHEMA,
    DEMO_CSV_PATH,
    GROUND_TRUTH_PATH,
    MODEL_SETTINGS,
)


def apply_geometric_adstock(
    spend: np.ndarray,
    alpha: float,
    l_max: int = 8,
) -> np.ndarray:
    """Model delayed ad memory: part of this week's ad impact carries into future weeks."""
    weights = np.array([alpha**lag for lag in range(l_max)], dtype=float)
    weights /= weights.sum()

    adstocked = np.zeros_like(spend, dtype=float)
    for t in range(len(spend)):
        max_lag = min(t + 1, l_max)
        for lag in range(max_lag):
            adstocked[t] += weights[lag] * spend[t - lag]

    return adstocked


def apply_logistic_saturation(adstocked_spend: np.ndarray, lam: float) -> np.ndarray:
    """Model diminishing returns: each extra dollar adds less sales than the last."""
    max_val = float(np.max(adstocked_spend))
    if max_val == 0.0:
        return np.zeros_like(adstocked_spend, dtype=float)

    scaled = adstocked_spend / max_val
    return (1.0 - np.exp(-lam * scaled)) / (1.0 + np.exp(-lam * scaled))


def generate_demo_dataset(
    n_weeks: int = 156,
    seed: int = 42,
    csv_path: Path = DEMO_CSV_PATH,
    truth_path: Path = GROUND_TRUTH_PATH,
) -> tuple[pd.DataFrame, dict]:
    """Simulate 3 years of weekly store spend and revenue, then save CSV and truth JSON."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start="2023-01-02", periods=n_weeks, freq="W-MON")
    t = np.arange(n_weeks, dtype=float)

    spends = {
        "spend_meta": np.clip(rng.normal(15_000, 4_500, n_weeks), 3_000, 35_000),
        "spend_google": np.clip(rng.normal(12_000, 3_500, n_weeks), 2_500, 28_000),
        "spend_youtube": np.clip(
            rng.normal(8_000, 3_500, n_weeks) * rng.binomial(1, 0.85, n_weeks),
            0.0,
            22_000,
        ),
        "spend_email": np.clip(rng.normal(2_500, 800, n_weeks), 500, 6_000),
    }

    promo_flag = rng.binomial(1, 0.12, n_weeks)
    holiday_flag = np.isin(dates.month, [11, 12]).astype(int) * rng.binomial(
        1, 0.45, n_weeks
    )

    true_channel_params = {
        "spend_meta": {"alpha": 0.45, "lam": 2.5, "beta": 55_000.0},
        "spend_google": {"alpha": 0.20, "lam": 3.0, "beta": 52_000.0},
        "spend_youtube": {"alpha": 0.65, "lam": 1.8, "beta": 38_000.0},
        "spend_email": {"alpha": 0.15, "lam": 3.5, "beta": 15_000.0},
    }

    intercept = 45_000.0
    trend = 65.0 * t
    seasonality = (
        6_000.0 * np.sin(2.0 * np.pi * t / 52.0)
        + 3_000.0 * np.cos(2.0 * np.pi * t / 52.0)
    )
    promo_effect = 12_000.0 * promo_flag
    holiday_effect = 22_000.0 * holiday_flag

    total_media_effect = np.zeros(n_weeks, dtype=float)
    channel_truth_summary: dict[str, dict[str, float]] = {}

    for channel, params in true_channel_params.items():
        adstocked = apply_geometric_adstock(
            spends[channel],
            alpha=params["alpha"],
            l_max=MODEL_SETTINGS.adstock_max_lag,
        )
        saturated = apply_logistic_saturation(adstocked, lam=params["lam"])
        contribution = params["beta"] * saturated
        total_media_effect += contribution

        total_spend = float(spends[channel].sum())
        total_contribution = float(contribution.sum())
        channel_truth_summary[channel] = {
            "alpha": params["alpha"],
            "lam": params["lam"],
            "beta": params["beta"],
            "total_spend": round(total_spend, 2),
            "total_contribution": round(total_contribution, 2),
            "true_roas": round(total_contribution / total_spend, 4),
        }

    noise_std = 3_500.0
    noise = rng.normal(0.0, noise_std, n_weeks)
    revenue = (
        intercept
        + trend
        + seasonality
        + promo_effect
        + holiday_effect
        + total_media_effect
        + noise
    )
    revenue = np.maximum(revenue, 0.0)

    df = pd.DataFrame(
        {
            DATA_SCHEMA.date_col: dates.strftime("%Y-%m-%d"),
            "spend_meta": np.round(spends["spend_meta"], 2),
            "spend_google": np.round(spends["spend_google"], 2),
            "spend_youtube": np.round(spends["spend_youtube"], 2),
            "spend_email": np.round(spends["spend_email"], 2),
            "promo_flag": promo_flag.astype(int),
            "holiday_flag": holiday_flag.astype(int),
            DATA_SCHEMA.target_col: np.round(revenue, 2),
        }
    )

    ground_truth = {
        "n_weeks": n_weeks,
        "seed": seed,
        "intercept": intercept,
        "trend_per_week": 65.0,
        "promo_lift": 12_000.0,
        "holiday_lift": 22_000.0,
        "noise_std": noise_std,
        "channels": channel_truth_summary,
    }

    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)
    truth_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")

    return df, ground_truth


if __name__ == "__main__":
    dataframe, truth = generate_demo_dataset()
    print(f"Saved {len(dataframe)} weekly rows to: {DEMO_CSV_PATH}")
    print(f"Saved ground-truth parameters to: {GROUND_TRUTH_PATH}")
    print("\nTrue Channel ROAS:")
    for ch, stats in truth["channels"].items():
        print(f"  {ch:14s} -> ROAS = {stats['true_roas']:.2f}")