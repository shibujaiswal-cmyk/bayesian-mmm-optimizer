"""Automated schema, daily-to-weekly resampling, continuity, and VIF checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.linear_model import LinearRegression

from mmm_engine.config import DATA_SCHEMA, DEMO_CSV_PATH, DIAGNOSTICS


class ColumnMapping(BaseModel):
    """Flexible column specification allowing any marketing CSV schema."""

    date_col: str = DATA_SCHEMA.date_col
    target_col: str = DATA_SCHEMA.target_col
    channel_cols: list[str] = Field(
        default_factory=lambda: list(DATA_SCHEMA.channel_cols)
    )
    control_cols: list[str] = Field(
        default_factory=lambda: list(DATA_SCHEMA.control_cols)
    )
    min_weeks: int = 52
    auto_resample_weekly: bool = True


class ValidationReport(BaseModel):
    """Structured output shared by the Python engine, FastAPI, and Streamlit UI."""

    is_valid: bool
    n_rows: int
    date_start: str | None = None
    date_end: str | None = None
    resampled_from_daily: bool = False
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    vif_scores: dict[str, float] = Field(default_factory=dict)


def compute_channel_vif(
    df: pd.DataFrame,
    channel_cols: tuple[str, ...] | list[str] = DATA_SCHEMA.channel_cols,
) -> dict[str, float]:
    """Compute Variance Inflation Factor (VIF) for each paid media spend column."""
    cols = list(channel_cols)
    if len(cols) < 2:
        return {col: 1.0 for col in cols}

    X = df[cols].to_numpy(dtype=float)
    vif_scores: dict[str, float] = {}

    for idx, col in enumerate(cols):
        y_col = X[:, idx]
        X_other = np.delete(X, idx, axis=1)

        model = LinearRegression().fit(X_other, y_col)
        r2 = float(model.score(X_other, y_col))

        vif = 999.9 if r2 >= 0.999 else 1.0 / (1.0 - r2)
        vif_scores[col] = round(vif, 2)

    return vif_scores


def _resample_daily_to_weekly(
    df: pd.DataFrame,
    mapping: ColumnMapping,
) -> pd.DataFrame:
    """Aggregate daily spend/revenue into complete Monday-anchored weekly rows."""
    temp = df.copy()
    temp = temp.sort_values(mapping.date_col).set_index(mapping.date_col)

    agg_spec: dict[str, str] = {col: "sum" for col in mapping.channel_cols}
    agg_spec[mapping.target_col] = "sum"
    for col in mapping.control_cols:
        # Preserve binary flags with max; average continuous controls like price
        unique_vals = set(temp[col].dropna().unique())
        agg_spec[col] = "max" if unique_vals.issubset({0, 1, 0.0, 1.0}) else "mean"

    weekly = temp.resample("W-MON", label="left", closed="left").agg(agg_spec)
    day_counts = temp[mapping.target_col].resample(
        "W-MON", label="left", closed="left"
    ).count()

    # Drop partial leading/trailing boundary weeks so spend/sales don't dip artificially
    if len(weekly) > 2 and int(day_counts.iloc[0]) < 7:
        weekly = weekly.iloc[1:]
        day_counts = day_counts.iloc[1:]
    if len(weekly) > 2 and int(day_counts.iloc[-1]) < 7:
        weekly = weekly.iloc[:-1]

    weekly = weekly.reset_index()
    weekly[mapping.date_col] = weekly[mapping.date_col].dt.strftime("%Y-%m-%d")
    return weekly


def prepare_weekly_dataframe(
    df: pd.DataFrame,
    mapping: ColumnMapping | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate any marketing CSV, auto-resampling daily data to weekly if enabled."""
    use_default_schema = mapping is None
    active_map = (
        ColumnMapping(
            date_col=DATA_SCHEMA.date_col,
            target_col=DATA_SCHEMA.target_col,
            channel_cols=list(DATA_SCHEMA.channel_cols),
            control_cols=list(DATA_SCHEMA.control_cols),
            min_weeks=DATA_SCHEMA.min_weeks,
            auto_resample_weekly=False,
        )
        if use_default_schema
        else mapping
    )

    errors: list[str] = []
    warnings: list[str] = []
    vif_scores: dict[str, float] = {}
    date_start: str | None = None
    date_end: str | None = None
    resampled_from_daily = False

    if not active_map.channel_cols:
        errors.append("Select at least one paid media spend column.")
        return df.copy(), ValidationReport(
            is_valid=False, n_rows=len(df), errors=errors
        )

    # Check for duplicate column role assignments
    assigned = (
        [active_map.date_col, active_map.target_col]
        + active_map.channel_cols
        + active_map.control_cols
    )
    if len(assigned) != len(set(assigned)):
        errors.append(
            "A column cannot be assigned to multiple roles "
            "(Date, Target, Media Spend, and Controls must be distinct)."
        )
        return df.copy(), ValidationReport(
            is_valid=False, n_rows=len(df), errors=errors
        )

    missing_cols = [col for col in assigned if col not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return df.copy(), ValidationReport(
            is_valid=False, n_rows=len(df), errors=errors
        )

    work_df = df[assigned].copy()

    null_counts = work_df.isna().sum()
    cols_with_nulls = [col for col, cnt in null_counts.items() if cnt > 0]
    if cols_with_nulls:
        errors.append(
            f"Missing values detected in columns: {', '.join(cols_with_nulls)}"
        )

    numeric_cols = (
        active_map.channel_cols
        + active_map.control_cols
        + [active_map.target_col]
    )
    non_numeric_cols: list[str] = []
    for col in numeric_cols:
        converted = pd.to_numeric(work_df[col], errors="coerce")
        if converted.isna().any() and not work_df[col].isna().any():
            non_numeric_cols.append(col)
        else:
            work_df[col] = converted

    if non_numeric_cols:
        errors.append(
            f"Non-numeric values found in: {', '.join(non_numeric_cols)}"
        )

    parsed_dates = pd.to_datetime(work_df[active_map.date_col], errors="coerce")
    if parsed_dates.isna().any():
        errors.append(
            f"Column '{active_map.date_col}' contains invalid date values. "
            "Use YYYY-MM-DD format."
        )
    else:
        if parsed_dates.duplicated().any():
            errors.append(f"Duplicate dates found in '{active_map.date_col}'.")

        work_df[active_map.date_col] = parsed_dates
        work_df = work_df.sort_values(active_map.date_col).reset_index(drop=True)
        day_diffs = work_df[active_map.date_col].diff().dropna().dt.days

        # Auto-aggregate daily time series into clean weekly rows
        if (
            active_map.auto_resample_weekly
            and not errors
            and len(day_diffs) > 0
            and float(day_diffs.median()) <= 2.0
        ):
            work_df = _resample_daily_to_weekly(work_df, active_map)
            resampled_from_daily = True
            warnings.append(
                f"Detected daily data and aggregated into {len(work_df)} "
                "complete weekly rows (Monday-anchored)."
            )
            parsed_weekly = pd.to_datetime(work_df[active_map.date_col])
            day_diffs = parsed_weekly.diff().dropna().dt.days
            date_start = parsed_weekly.iloc[0].strftime("%Y-%m-%d")
            date_end = parsed_weekly.iloc[-1].strftime("%Y-%m-%d")
        else:
            date_start = work_df[active_map.date_col].iloc[0].strftime("%Y-%m-%d")
            date_end = work_df[active_map.date_col].iloc[-1].strftime("%Y-%m-%d")
            work_df[active_map.date_col] = work_df[active_map.date_col].dt.strftime(
                "%Y-%m-%d"
            )

        if len(day_diffs) > 0 and not (day_diffs == 7).all():
            bad_gaps = int((day_diffs != 7).sum())
            errors.append(
                f"Detected {bad_gaps} irregular date gap(s). Rows must be continuous "
                "7-day weekly intervals for adstock carryover math."
            )

    if len(work_df) < active_map.min_weeks:
        errors.append(
            f"Found {len(work_df)} weeks; at least {active_map.min_weeks} weekly rows "
            "are required to estimate adstock and seasonality reliably."
        )
    elif not use_default_schema and len(work_df) < DATA_SCHEMA.min_weeks:
        warnings.append(
            f"Dataset has {len(work_df)} weeks (< 104 recommended). "
            "Yearly seasonality estimates may have wider uncertainty."
        )

    if not non_numeric_cols and not cols_with_nulls:
        for col in active_map.channel_cols + [active_map.target_col]:
            if (work_df[col] < 0).any():
                errors.append(f"Column '{col}' contains negative values.")

        if use_default_schema:
            for col in active_map.control_cols:
                unique_vals = set(work_df[col].unique())
                if not unique_vals.issubset({0, 1}):
                    errors.append(
                        f"Control column '{col}' must contain only 0 and 1 values."
                    )

        zero_var_channels = [
            col
            for col in active_map.channel_cols
            if float(work_df[col].std()) == 0.0
        ]
        if zero_var_channels:
            errors.append(
                f"Zero variance in channel(s): {', '.join(zero_var_channels)}. "
                "A channel with constant spend cannot have its ROAS estimated."
            )

        if not zero_var_channels and len(work_df) >= 10:
            vif_scores = compute_channel_vif(work_df, active_map.channel_cols)
            for col, vif in vif_scores.items():
                if vif > DIAGNOSTICS.max_vif_warning:
                    warnings.append(
                        f"High multicollinearity in '{col}' (VIF = {vif}). "
                        "Correlated ad spends will widen credible intervals."
                    )

    report = ValidationReport(
        is_valid=len(errors) == 0,
        n_rows=len(work_df),
        date_start=date_start,
        date_end=date_end,
        resampled_from_daily=resampled_from_daily,
        errors=errors,
        warnings=warnings,
        vif_scores=vif_scores,
    )
    return work_df, report


def validate_dataframe(
    df: pd.DataFrame,
    mapping: ColumnMapping | None = None,
) -> ValidationReport:
    """Run all hard error checks and statistical warnings on a marketing DataFrame."""
    _, report = prepare_weekly_dataframe(df, mapping=mapping)
    return report


def validate_csv_file(
    csv_path: Path,
    mapping: ColumnMapping | None = None,
) -> ValidationReport:
    """Load a CSV from disk and validate it."""
    df = pd.read_csv(csv_path)
    return validate_dataframe(df, mapping=mapping)


if __name__ == "__main__":
    report = validate_csv_file(DEMO_CSV_PATH)
    print(report.model_dump_json(indent=2))