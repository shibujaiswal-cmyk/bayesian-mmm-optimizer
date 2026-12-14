"""Central configuration for paths, data schema, and model diagnostics."""

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_DIR: Path = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "data" / "artifacts"

DEMO_CSV_PATH: Path = RAW_DATA_DIR / "demo_store_weekly.csv"
GROUND_TRUTH_PATH: Path = RAW_DATA_DIR / "ground_truth.json"


@dataclass(frozen=True)
class DataSchema:
    """Single source of truth for expected weekly CSV columns."""

    date_col: str = "date_week"
    target_col: str = "revenue"
    channel_cols: tuple[str, ...] = (
        "spend_meta",
        "spend_google",
        "spend_youtube",
        "spend_email",
    )
    control_cols: tuple[str, ...] = (
        "promo_flag",
        "holiday_flag",
    )
    min_weeks: int = 104

    @property
    def required_columns(self) -> tuple[str, ...]:
        return (
            (self.date_col,)
            + self.channel_cols
            + self.control_cols
            + (self.target_col,)
        )


@dataclass(frozen=True)
class DiagnosticsThresholds:
    """Hard quality gates every fitted Bayesian model must pass."""

    max_divergences: int = 0
    max_rhat: float = 1.01
    min_ess: int = 1000
    min_holdout_r2: float = 0.80
    max_holdout_mape: float = 0.10
    max_vif_warning: float = 10.0


@dataclass(frozen=True)
class ModelSettings:
    """Default PyMC-Marketing model and sampler configuration."""

    adstock_max_lag: int = 8
    yearly_seasonality: int = 2
    holdout_weeks: int = 12
    chains: int = 4
    tune: int = 1000
    draws: int = 1000
    target_accept: float = 0.90
    random_seed: int = 42


DATA_SCHEMA = DataSchema()
DIAGNOSTICS = DiagnosticsThresholds()
MODEL_SETTINGS = ModelSettings()