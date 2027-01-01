"""Constrained Bayesian budget optimizer with marginal ROAS and uncertainty intervals."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
from pydantic import BaseModel, Field, model_validator
from scipy.optimize import minimize

from mmm_engine.config import ARTIFACTS_DIR

DEMO_MODEL_PATH: Path = ARTIFACTS_DIR / "demo_mmm_model.nc"
DEMO_SUMMARY_PATH: Path = ARTIFACTS_DIR / "demo_summary.json"


class ChannelBounds(BaseModel):
    """Per-channel total spend guardrails for the selected planning horizon."""

    min_spend: float = Field(ge=0.0)
    max_spend: float = Field(gt=0.0)

    @model_validator(mode="after")
    def validate_range(self) -> ChannelBounds:
        if self.min_spend > self.max_spend:
            raise ValueError(
                f"min_spend ({self.min_spend}) cannot exceed max_spend ({self.max_spend})."
            )
        return self


class OptimizationRequest(BaseModel):
    """Input payload shared by Python CLI, FastAPI, and Streamlit."""

    total_budget: float = Field(gt=0.0)
    num_weeks: int = Field(default=4, ge=1, le=52)
    channel_bounds: dict[str, ChannelBounds] | None = None


class ChannelAllocation(BaseModel):
    """Current vs. recommended spend and efficiency metrics for one channel."""

    channel: str
    current_spend: float
    recommended_spend: float
    delta_spend: float
    delta_pct: float
    current_roas: float
    recommended_roas: float
    current_marginal_roas: float
    recommended_marginal_roas: float


class OptimizationResult(BaseModel):
    """Complete optimization output with Bayesian lift uncertainty."""

    total_budget: float
    num_weeks: int
    current_projected_revenue: float
    optimal_projected_revenue: float
    projected_revenue_lift: float
    projected_lift_pct: float
    projected_lift_ci95: list[float]
    prob_positive_lift: float
    allocations: list[ChannelAllocation]
    solver_status: str
    solve_time_ms: float
    evaluation_mode: str = "posterior_expected"
    warnings: list[str] = Field(default_factory=list)


def logistic_response(
    weekly_spend: np.ndarray,
    max_spend: np.ndarray,
    lam: np.ndarray,
    beta_dollars: np.ndarray,
) -> np.ndarray:
    """Compute steady-state weekly media revenue using PyMC-Marketing's logistic saturation.

    Mathematically identical to (1 - exp(-u)) / (1 + exp(-u)), using tanh(u / 2)
    for overflow-free numerical stability.
    """
    u = lam * (weekly_spend / max_spend)
    return beta_dollars * np.tanh(0.5 * u)


def logistic_marginal_roas(
    weekly_spend: np.ndarray,
    max_spend: np.ndarray,
    lam: np.ndarray,
    beta_dollars: np.ndarray,
) -> np.ndarray:
    """Exact analytical derivative d(Revenue)/d(Spend) = extra revenue per +1 unit spent."""
    u = lam * (weekly_spend / max_spend)
    sat = np.tanh(0.5 * u)
    dsat_du = 0.5 * (1.0 - sat**2)
    return beta_dollars * (lam / max_spend) * dsat_du


class BudgetOptimizer:
    """Fast SLSQP budget allocator backed by fitted Bayesian posterior parameters."""

    def __init__(
        self,
        summary: dict[str, Any],
        posterior_lam_draws: np.ndarray | None = None,
        posterior_beta_dollars_draws: np.ndarray | None = None,
    ) -> None:
        self.channels: tuple[str, ...] = tuple(summary.get("channels", {}).keys())

        if not self.channels:
            raise ValueError("Summary artifact contains no valid marketing channels.")

        self.target_scale: float = float(summary.get("target_scale", 100_000.0))
        ch_data = summary["channels"]

        self.avg_weekly_spend = np.array(
            [float(ch_data[ch]["avg_weekly_spend"]) for ch in self.channels],
            dtype=float,
        )
        self.max_weekly_spend = np.array(
            [float(ch_data[ch]["max_weekly_spend"]) for ch in self.channels],
            dtype=float,
        )
        self.lam_mean = np.array(
            [float(ch_data[ch]["saturation_lam_mean"]) for ch in self.channels],
            dtype=float,
        )
        self.beta_dollars_mean = np.array(
            [float(ch_data[ch]["saturation_beta_dollars_mean"]) for ch in self.channels],
            dtype=float,
        )

        # Historical channel mix shares used as the fair "same-budget" baseline
        total_hist_weekly = float(self.avg_weekly_spend.sum())
        self.historical_shares = self.avg_weekly_spend / total_hist_weekly

        # Optional full MCMC draws (shape: n_draws x n_channels) for Bayes-optimal
        # expected revenue and consistent 95% credible intervals
        if (posterior_lam_draws is None) != (posterior_beta_dollars_draws is None):
            raise ValueError(
                "Both posterior_lam_draws and posterior_beta_dollars_draws must be provided together."
            )
        if posterior_lam_draws is not None and posterior_beta_dollars_draws is not None:
            if posterior_lam_draws.shape != posterior_beta_dollars_draws.shape:
                raise ValueError("Posterior lam and beta draw arrays must have the same shape.")
            if posterior_lam_draws.ndim != 2 or posterior_lam_draws.shape[1] != len(self.channels):
                raise ValueError(
                    "Posterior draw arrays must have shape (n_draws, n_channels)."
                )

        self.posterior_lam_draws = posterior_lam_draws
        self.posterior_beta_dollars_draws = posterior_beta_dollars_draws
        self.has_posterior_draws: bool = (
            posterior_lam_draws is not None and posterior_beta_dollars_draws is not None
        )
        diag = summary.get("diagnostics")
        self.diagnostics: dict[str, Any] = diag if isinstance(diag, dict) else {}

    @classmethod
    def from_artifacts(
        cls,
        summary_path: Path = DEMO_SUMMARY_PATH,
        model_path: Path | None = DEMO_MODEL_PATH,
    ) -> BudgetOptimizer:
        """Load optimizer from saved summary JSON and optional NetCDF posterior."""
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        channels = list(summary.get("channels", {}).keys())
        target_scale = float(summary.get("target_scale", 100_000.0))

        lam_draws: np.ndarray | None = None
        beta_dollars_draws: np.ndarray | None = None

        if model_path is not None and model_path.exists():
            try:
                idata = az.from_netcdf(model_path)
                posterior = idata.posterior
                lam_da = posterior["saturation_lam"].stack(sample=("chain", "draw"))
                beta_da = posterior["saturation_beta"].stack(sample=("chain", "draw"))

                lam_draws = np.column_stack(
                    [lam_da.sel(channel=ch).to_numpy() for ch in channels]
                )
                beta_dollars_draws = (
                    np.column_stack(
                        [beta_da.sel(channel=ch).to_numpy() for ch in channels]
                    )
                    * target_scale
                )
            except Exception:
                # Gracefully degrade to summary point estimates if NetCDF is unavailable
                lam_draws = None
                beta_dollars_draws = None

        return cls(
            summary=summary,
            posterior_lam_draws=lam_draws,
            posterior_beta_dollars_draws=beta_dollars_draws,
        )

    def _resolve_share_bounds(
        self,
        total_budget: float,
        num_weeks: int,
        channel_bounds: dict[str, ChannelBounds] | None,
    ) -> list[tuple[float, float]]:
        """Convert dollar guardrails into normalized budget share bounds [0, 1]."""
        min_dollars = np.zeros(len(self.channels), dtype=float)
        max_dollars = np.maximum(
            self.max_weekly_spend * 1.5 * num_weeks,
            total_budget,
        )

        if channel_bounds:
            for idx, ch in enumerate(self.channels):
                if ch in channel_bounds:
                    min_dollars[idx] = channel_bounds[ch].min_spend
                    max_dollars[idx] = channel_bounds[ch].max_spend

        if float(min_dollars.sum()) > total_budget + 1e-6:
            raise ValueError(
                f"Infeasible bounds: sum of min_spend (${min_dollars.sum():,.2f}) "
                f"exceeds total_budget (${total_budget:,.2f})."
            )
        if float(max_dollars.sum()) < total_budget - 1e-6:
            raise ValueError(
                f"Infeasible bounds: sum of max_spend (${max_dollars.sum():,.2f}) "
                f"is less than total_budget (${total_budget:,.2f})."
            )

        min_shares = np.clip(min_dollars / total_budget, 0.0, 1.0)
        max_shares = np.clip(max_dollars / total_budget, 0.0, 1.0)
        return list(zip(min_shares.tolist(), max_shares.tolist()))

    def _compute_lift_uncertainty(
        self,
        current_weekly: np.ndarray,
        optimal_weekly: np.ndarray,
        num_weeks: int,
    ) -> tuple[list[float], float]:
        """Propagate posterior parameter draws through both allocations for a 95% CI."""
        if (
            self.posterior_lam_draws is not None
            and self.posterior_beta_dollars_draws is not None
        ):
            curr_rev = (
                logistic_response(
                    current_weekly[None, :],
                    self.max_weekly_spend[None, :],
                    self.posterior_lam_draws,
                    self.posterior_beta_dollars_draws,
                ).sum(axis=1)
                * num_weeks
            )
            opt_rev = (
                logistic_response(
                    optimal_weekly[None, :],
                    self.max_weekly_spend[None, :],
                    self.posterior_lam_draws,
                    self.posterior_beta_dollars_draws,
                ).sum(axis=1)
                * num_weeks
            )
            lift_draws = opt_rev - curr_rev
            ci95 = [
                round(float(np.percentile(lift_draws, 2.5)), 2),
                round(float(np.percentile(lift_draws, 97.5)), 2),
            ]
            prob_positive = round(float(np.mean(lift_draws > 0.0)), 4)
            return ci95, prob_positive

        # Point-estimate fallback when full posterior draws are not loaded
        curr_point = (
            float(
                logistic_response(
                    current_weekly,
                    self.max_weekly_spend,
                    self.lam_mean,
                    self.beta_dollars_mean,
                ).sum()
            )
            * num_weeks
        )
        opt_point = (
            float(
                logistic_response(
                    optimal_weekly,
                    self.max_weekly_spend,
                    self.lam_mean,
                    self.beta_dollars_mean,
                ).sum()
            )
            * num_weeks
        )
        lift_point = round(opt_point - curr_point, 2)
        return [lift_point, lift_point], (1.0 if lift_point > 0.0 else 0.0)

    def optimize(self, request: OptimizationRequest) -> OptimizationResult:
        """Maximize expected incremental media revenue under posterior uncertainty."""
        t0 = time.perf_counter()

        total_budget = request.total_budget
        num_weeks = request.num_weeks
        weekly_budget = total_budget / num_weeks
        lam_draws = self.posterior_lam_draws
        beta_draws = self.posterior_beta_dollars_draws
        use_draws = lam_draws is not None and beta_draws is not None

        share_bounds = self._resolve_share_bounds(
            total_budget=total_budget,
            num_weeks=num_weeks,
            channel_bounds=request.channel_bounds,
        )

        # Build a valid starting point inside bounds that sums to 1.0
        lows = np.array([b[0] for b in share_bounds], dtype=float)
        highs = np.array([b[1] for b in share_bounds], dtype=float)
        x0 = np.clip(self.historical_shares.copy(), lows, highs)
        remaining = 1.0 - float(x0.sum())
        if abs(remaining) > 1e-9:
            slack = (highs - x0) if remaining > 0 else (x0 - lows)
            slack_sum = float(slack.sum())
            if slack_sum > 1e-12:
                x0 = x0 + remaining * (slack / slack_sum)

        def neg_scaled_revenue(shares: np.ndarray) -> float:
            weekly_spend = shares * weekly_budget
            if lam_draws is not None and beta_draws is not None:
                rev = (
                    logistic_response(
                        weekly_spend[None, :],
                        self.max_weekly_spend[None, :],
                        lam_draws,
                        beta_draws,
                    )
                    .sum(axis=1)
                    .mean()
                )
            else:
                rev = logistic_response(
                    weekly_spend,
                    self.max_weekly_spend,
                    self.lam_mean,
                    self.beta_dollars_mean,
                ).sum()
            return -float(rev) / self.target_scale

        def neg_scaled_gradient(shares: np.ndarray) -> np.ndarray:
            weekly_spend = shares * weekly_budget
            if lam_draws is not None and beta_draws is not None:
                mroas = logistic_marginal_roas(
                    weekly_spend[None, :],
                    self.max_weekly_spend[None, :],
                    lam_draws,
                    beta_draws,
                ).mean(axis=0)
            else:
                mroas = logistic_marginal_roas(
                    weekly_spend,
                    self.max_weekly_spend,
                    self.lam_mean,
                    self.beta_dollars_mean,
                )
            return -(weekly_budget * mroas) / self.target_scale

        result = minimize(
            fun=neg_scaled_revenue,
            x0=x0,
            jac=neg_scaled_gradient,
            method="SLSQP",
            bounds=share_bounds,
            constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w)) - 1.0}],
            options={"ftol": 1e-12, "maxiter": 500},
        )

        if not result.success:
            raise RuntimeError(f"Budget optimization failed: {result.message}")

        optimal_shares = np.clip(result.x, lows, highs)
        optimal_shares = optimal_shares / float(optimal_shares.sum())

        # Baseline uses the same total budget split by historical channel mix
        current_period = self.historical_shares * total_budget
        optimal_period = optimal_shares * total_budget
        current_weekly = current_period / num_weeks
        optimal_weekly = optimal_period / num_weeks

        if lam_draws is not None and beta_draws is not None:
            curr_rev_mat = (
                logistic_response(
                    current_weekly[None, :],
                    self.max_weekly_spend[None, :],
                    lam_draws,
                    beta_draws,
                )
                * num_weeks
            )
            opt_rev_mat = (
                logistic_response(
                    optimal_weekly[None, :],
                    self.max_weekly_spend[None, :],
                    lam_draws,
                    beta_draws,
                )
                * num_weeks
            )
            curr_rev_vec = curr_rev_mat.mean(axis=0)
            opt_rev_vec = opt_rev_mat.mean(axis=0)
            curr_mroas_vec = logistic_marginal_roas(
                current_weekly[None, :],
                self.max_weekly_spend[None, :],
                lam_draws,
                beta_draws,
            ).mean(axis=0)
            opt_mroas_vec = logistic_marginal_roas(
                optimal_weekly[None, :],
                self.max_weekly_spend[None, :],
                lam_draws,
                beta_draws,
            ).mean(axis=0)
            lift_draws = opt_rev_mat.sum(axis=1) - curr_rev_mat.sum(axis=1)
            lift_ci95 = [
                round(float(np.percentile(lift_draws, 2.5)), 2),
                round(float(np.percentile(lift_draws, 97.5)), 2),
            ]
            prob_positive = round(float(np.mean(lift_draws > 0.0)), 4)
            evaluation_mode = "posterior_expected"
        else:
            curr_rev_vec = (
                logistic_response(
                    current_weekly,
                    self.max_weekly_spend,
                    self.lam_mean,
                    self.beta_dollars_mean,
                )
                * num_weeks
            )
            opt_rev_vec = (
                logistic_response(
                    optimal_weekly,
                    self.max_weekly_spend,
                    self.lam_mean,
                    self.beta_dollars_mean,
                )
                * num_weeks
            )
            curr_mroas_vec = logistic_marginal_roas(
                current_weekly,
                self.max_weekly_spend,
                self.lam_mean,
                self.beta_dollars_mean,
            )
            opt_mroas_vec = logistic_marginal_roas(
                optimal_weekly,
                self.max_weekly_spend,
                self.lam_mean,
                self.beta_dollars_mean,
            )
            lift_ci95, prob_positive = self._compute_lift_uncertainty(
                current_weekly=current_weekly,
                optimal_weekly=optimal_weekly,
                num_weeks=num_weeks,
            )
            evaluation_mode = "plugin_mean"

        warnings: list[str] = []
        if not use_draws:
            warnings.append(
                "Full posterior draws unavailable; used plug-in parameter means without correlation adjustment."
            )
        if self.diagnostics.get("passed") is False:
            details: list[str] = []
            rhat = self.diagnostics.get("max_rhat")
            ess = self.diagnostics.get("min_ess_bulk")
            if isinstance(rhat, (int, float)) and not isinstance(rhat, bool):
                details.append(f"R-hat={rhat:.2f}")
            if isinstance(ess, (int, float)) and not isinstance(ess, bool):
                details.append(f"min bulk ESS={int(round(ess))}")
            detail_str = f" ({', '.join(details)})" if details else ""
            warnings.append(
                f"MCMC convergence check flagged{detail_str}; treat shifts as directional and refit with more draws."
            )

        allocations: list[ChannelAllocation] = []
        for idx, ch in enumerate(self.channels):
            curr_s = float(current_period[idx])
            opt_s = float(optimal_period[idx])
            delta_s = opt_s - curr_s
            delta_pct = (delta_s / curr_s * 100.0) if curr_s > 0 else 0.0

            if optimal_weekly[idx] > self.max_weekly_spend[idx] * 1.001:
                warnings.append(
                    f"{ch}: weekly spend ({optimal_weekly[idx]:,.0f}) exceeds historical max "
                    f"({self.max_weekly_spend[idx]:,.0f}); response is extrapolated."
                )
            if abs(delta_pct) > 50.0:
                warnings.append(
                    f"{ch}: {delta_pct:+.1f}% budget shift is large; ramp gradually over 2-4 weeks."
                )

            allocations.append(
                ChannelAllocation(
                    channel=ch,
                    current_spend=round(curr_s, 2),
                    recommended_spend=round(opt_s, 2),
                    delta_spend=round(delta_s, 2),
                    delta_pct=round(delta_pct, 2),
                    current_roas=round(
                        float(curr_rev_vec[idx]) / curr_s if curr_s > 0 else 0.0, 4
                    ),
                    recommended_roas=round(
                        float(opt_rev_vec[idx]) / opt_s if opt_s > 0 else 0.0, 4
                    ),
                    current_marginal_roas=round(float(curr_mroas_vec[idx]), 4),
                    recommended_marginal_roas=round(float(opt_mroas_vec[idx]), 4),
                )
            )

        curr_total_rev = float(curr_rev_vec.sum())
        opt_total_rev = float(opt_rev_vec.sum())
        lift = opt_total_rev - curr_total_rev
        lift_pct = (lift / curr_total_rev * 100.0) if curr_total_rev > 0 else 0.0

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return OptimizationResult(
            total_budget=round(total_budget, 2),
            num_weeks=num_weeks,
            current_projected_revenue=round(curr_total_rev, 2),
            optimal_projected_revenue=round(opt_total_rev, 2),
            projected_revenue_lift=round(lift, 2),
            projected_lift_pct=round(lift_pct, 2),
            projected_lift_ci95=lift_ci95,
            prob_positive_lift=prob_positive,
            allocations=allocations,
            solver_status=result.message,
            solve_time_ms=round(elapsed_ms, 2),
            evaluation_mode=evaluation_mode,
            warnings=warnings,
        )


if __name__ == "__main__":
    optimizer = BudgetOptimizer.from_artifacts()
    default_4wk_budget = round(float(optimizer.avg_weekly_spend.sum()) * 4.0, 2)

    output = optimizer.optimize(
        OptimizationRequest(total_budget=default_4wk_budget, num_weeks=4)
    )

    print(f"Evaluation Mode           : {output.evaluation_mode}")
    print(f"Budget ({output.num_weeks} weeks)          : Rs. {output.total_budget:,.2f}")
    print(f"Current Projected Revenue : Rs. {output.current_projected_revenue:,.2f}")
    print(f"Optimal Projected Revenue : Rs. {output.optimal_projected_revenue:,.2f}")
    print(
        f"Projected Lift            : {output.projected_revenue_lift:+,.2f} Rs. "
        f"({output.projected_lift_pct:+.2f}%) | "
        f"95% CI: [Rs. {output.projected_lift_ci95[0]:,.2f}, Rs. {output.projected_lift_ci95[1]:,.2f}]"
    )
    print(f"Prob. Positive Lift       : {output.prob_positive_lift:.1%}")
    print(f"Solve Time                : {output.solve_time_ms:.2f} ms")
    if output.warnings:
        print("\nWarnings:")
        for msg in output.warnings:
            print(f"  - {msg}")
    print()

    print(f"{'Channel':14s} | {'Current':>12s} | {'Optimal':>12s} | {'Change':>12s} | {'E[mROAS]':>9s}")
    print("-" * 71)
    for row in output.allocations:
        print(
            f"{row.channel:14s} | Rs. {row.current_spend:8,.0f} | "
            f"Rs. {row.recommended_spend:8,.0f} | {row.delta_spend:+12,.0f} | "
            f"{row.recommended_marginal_roas:9.3f}"
        )
