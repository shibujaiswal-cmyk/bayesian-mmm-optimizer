"""Unit tests for CSV schema, time continuity, and VIF validation."""

import numpy as np
import pandas as pd
import pytest

from mmm_engine.validation import validate_dataframe


@pytest.fixture
def clean_weekly_df() -> pd.DataFrame:
    """Create a valid, self-contained 110-week marketing DataFrame in memory."""
    rng = np.random.default_rng(7)
    n_weeks = 110
    dates = pd.date_range(start="2023-01-02", periods=n_weeks, freq="W-MON")

    return pd.DataFrame(
        {
            "date_week": dates.strftime("%Y-%m-%d"),
            "spend_meta": rng.uniform(5_000, 20_000, n_weeks),
            "spend_google": rng.uniform(4_000, 15_000, n_weeks),
            "spend_youtube": rng.uniform(1_000, 10_000, n_weeks),
            "spend_email": rng.uniform(500, 3_000, n_weeks),
            "promo_flag": rng.binomial(1, 0.1, n_weeks),
            "holiday_flag": rng.binomial(1, 0.05, n_weeks),
            "revenue": rng.uniform(50_000, 120_000, n_weeks),
        }
    )


def test_clean_dataframe_passes(clean_weekly_df: pd.DataFrame) -> None:
    report = validate_dataframe(clean_weekly_df)

    assert report.is_valid is True
    assert report.errors == []
    assert report.warnings == []
    assert report.n_rows == 110
    assert set(report.vif_scores.keys()) == {
        "spend_meta",
        "spend_google",
        "spend_youtube",
        "spend_email",
    }


def test_missing_column_fails(clean_weekly_df: pd.DataFrame) -> None:
    broken_df = clean_weekly_df.drop(columns=["spend_youtube"])
    report = validate_dataframe(broken_df)

    assert report.is_valid is False
    assert any("spend_youtube" in err for err in report.errors)


def test_too_few_weeks_fails(clean_weekly_df: pd.DataFrame) -> None:
    short_df = clean_weekly_df.iloc[:52].copy()
    report = validate_dataframe(short_df)

    assert report.is_valid is False
    assert any("104" in err for err in report.errors)


def test_date_gap_fails(clean_weekly_df: pd.DataFrame) -> None:
    # Drop one middle week to create a 14-day gap
    gapped_df = clean_weekly_df.drop(index=25).reset_index(drop=True)
    report = validate_dataframe(gapped_df)

    assert report.is_valid is False
    assert any("date gap" in err.lower() for err in report.errors)


def test_negative_spend_fails(clean_weekly_df: pd.DataFrame) -> None:
    neg_df = clean_weekly_df.copy()
    neg_df.loc[10, "spend_meta"] = -500.0
    report = validate_dataframe(neg_df)

    assert report.is_valid is False
    assert any("negative" in err.lower() for err in report.errors)


def test_zero_variance_channel_fails(clean_weekly_df: pd.DataFrame) -> None:
    flat_df = clean_weekly_df.copy()
    flat_df["spend_email"] = 1_000.0
    report = validate_dataframe(flat_df)

    assert report.is_valid is False
    assert any("zero variance" in err.lower() for err in report.errors)


def test_high_multicollinearity_warns_without_blocking(
    clean_weekly_df: pd.DataFrame,
) -> None:
    collinear_df = clean_weekly_df.copy()
    rng = np.random.default_rng(99)
    # Make Google spend almost a linear copy of Meta spend
    collinear_df["spend_google"] = (
        collinear_df["spend_meta"] * 0.75 + rng.normal(0, 50, len(collinear_df))
    )
    report = validate_dataframe(collinear_df)

    assert report.is_valid is True
    assert report.vif_scores["spend_meta"] > 10.0
    assert report.vif_scores["spend_google"] > 10.0
    assert len(report.warnings) >= 2