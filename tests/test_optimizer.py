"""Unit tests verifying budget conservation, guardrails, optimality, and speed."""

import numpy as np
import pytest

from mmm_engine.optimizer import (
    DEMO_MODEL_PATH,
    DEMO_SUMMARY_PATH,
    BudgetOptimizer,
    ChannelBounds,
    OptimizationRequest,
    logistic_response,
)


@pytest.fixture
def sample_optimizer() -> BudgetOptimizer:
    """Create a fast, self-contained optimizer with realistic saturation curves."""
    mock_summary = {
        "target_scale": 150_000.0,
        "channels": {
            "spend_meta": {
                "avg_weekly_spend": 15_000.0,
                "max_weekly_spend": 30_000.0,
                "saturation_lam_mean": 2.5,
                "saturation_beta_dollars_mean": 55_000.0,
            },
            "spend_google": {
                "avg_weekly_spend": 12_000.0,
                "max_weekly_spend": 25_000.0,
                "saturation_lam_mean": 3.0,
                "saturation_beta_dollars_mean": 52_000.0,
            },
            "spend_youtube": {
                "avg_weekly_spend": 7_000.0,
                "max_weekly_spend": 20_000.0,
                "saturation_lam_mean": 1.8,
                "saturation_beta_dollars_mean": 38_000.0,
            },
            "spend_email": {
                "avg_weekly_spend": 2_500.0,
                "max_weekly_spend": 5_500.0,
                "saturation_lam_mean": 3.5,
                "saturation_beta_dollars_mean": 15_000.0,
            },
        },
    }

    rng = np.random.default_rng(42)
    n_draws = 300
    lam_draws = np.column_stack(
        [
            rng.normal(2.5, 0.15, n_draws),
            rng.normal(3.0, 0.15, n_draws),
            rng.normal(1.8, 0.15, n_draws),
            rng.normal(3.5, 0.20, n_draws),
        ]
    )
    beta_draws = np.column_stack(
        [
            rng.normal(55_000.0, 2_500.0, n_draws),
            rng.normal(52_000.0, 2_500.0, n_draws),
            rng.normal(38_000.0, 2_000.0, n_draws),
            rng.normal(15_000.0, 1_000.0, n_draws),
        ]
    )
    return BudgetOptimizer(
        summary=mock_summary,
        posterior_lam_draws=np.clip(lam_draws, 0.2, None),
        posterior_beta_dollars_draws=np.clip(beta_draws, 1_000.0, None),
    )


def test_allocation_sums_to_total_budget(sample_optimizer: BudgetOptimizer) -> None:
    req = OptimizationRequest(total_budget=150_000.0, num_weeks=4)
    res = sample_optimizer.optimize(req)

    allocated_total = sum(a.recommended_spend for a in res.allocations)
    assert allocated_total == pytest.approx(150_000.0, abs=0.10)


def test_respects_channel_min_max_bounds(sample_optimizer: BudgetOptimizer) -> None:
    bounds = {
        "spend_meta": ChannelBounds(min_spend=40_000.0, max_spend=70_000.0),
        "spend_google": ChannelBounds(min_spend=30_000.0, max_spend=60_000.0),
        "spend_youtube": ChannelBounds(min_spend=15_000.0, max_spend=40_000.0),
        "spend_email": ChannelBounds(min_spend=5_000.0, max_spend=15_000.0),
    }
    req = OptimizationRequest(
        total_budget=140_000.0,
        num_weeks=4,
        channel_bounds=bounds,
    )
    res = sample_optimizer.optimize(req)

    for alloc in res.allocations:
        b = bounds[alloc.channel]
        assert alloc.recommended_spend >= b.min_spend - 0.05
        assert alloc.recommended_spend <= b.max_spend + 0.05


def test_optimal_beats_or_matches_current_revenue(
    sample_optimizer: BudgetOptimizer,
) -> None:
    req = OptimizationRequest(total_budget=146_000.0, num_weeks=4)
    res = sample_optimizer.optimize(req)

    assert res.optimal_projected_revenue >= res.current_projected_revenue
    assert res.projected_revenue_lift >= 0.0
    assert res.projected_lift_ci95[0] <= res.projected_lift_ci95[1]
    assert 0.0 <= res.prob_positive_lift <= 1.0


def test_unconstrained_optimum_equalizes_marginal_roas(
    sample_optimizer: BudgetOptimizer,
) -> None:
    # With wide bounds, KKT optimality requires identical marginal ROAS across channels
    req = OptimizationRequest(total_budget=146_000.0, num_weeks=4)
    res = sample_optimizer.optimize(req)

    mroas_values = [a.recommended_marginal_roas for a in res.allocations]
    assert max(mroas_values) - min(mroas_values) < 0.02


def test_infeasible_bounds_raise_value_error(
    sample_optimizer: BudgetOptimizer,
) -> None:
    impossible_bounds = {
        "spend_meta": ChannelBounds(min_spend=80_000.0, max_spend=100_000.0),
        "spend_google": ChannelBounds(min_spend=80_000.0, max_spend=100_000.0),
    }
    req = OptimizationRequest(
        total_budget=100_000.0,
        num_weeks=4,
        channel_bounds=impossible_bounds,
    )
    with pytest.raises(ValueError, match="Infeasible bounds"):
        sample_optimizer.optimize(req)


def test_solver_runs_under_two_seconds(sample_optimizer: BudgetOptimizer) -> None:
    req = OptimizationRequest(total_budget=150_000.0, num_weeks=4)
    res = sample_optimizer.optimize(req)

    assert res.solve_time_ms < 2000.0


def test_lift_matches_posterior_draw_mean_and_in_ci95(
    sample_optimizer: BudgetOptimizer,
) -> None:
    req = OptimizationRequest(total_budget=146_000.0, num_weeks=4)
    res = sample_optimizer.optimize(req)

    curr_w = np.array([a.current_spend / 4.0 for a in res.allocations], dtype=float)
    opt_w = np.array([a.recommended_spend / 4.0 for a in res.allocations], dtype=float)
    curr_draws = (
        logistic_response(
            curr_w[None, :],
            sample_optimizer.max_weekly_spend[None, :],
            sample_optimizer.posterior_lam_draws,
            sample_optimizer.posterior_beta_dollars_draws,
        ).sum(axis=1)
        * 4.0
    )
    opt_draws = (
        logistic_response(
            opt_w[None, :],
            sample_optimizer.max_weekly_spend[None, :],
            sample_optimizer.posterior_lam_draws,
            sample_optimizer.posterior_beta_dollars_draws,
        ).sum(axis=1)
        * 4.0
    )
    expected_mean_lift = float((opt_draws - curr_draws).mean())

    assert res.evaluation_mode == "posterior_expected"
    assert res.projected_revenue_lift == pytest.approx(expected_mean_lift, abs=0.05)
    assert res.projected_lift_ci95[0] <= res.projected_revenue_lift <= res.projected_lift_ci95[1]


def test_extrapolation_and_convergence_warnings(
    sample_optimizer: BudgetOptimizer,
) -> None:
    sample_optimizer.diagnostics = {
        "passed": False,
        "max_rhat": 1.05,
        "min_ess_bulk": 120.0,
    }
    # Budget above 4x sum(max_weekly_spend) guarantees extrapolation warning
    huge_budget = float(sample_optimizer.max_weekly_spend.sum()) * 4.5
    res = sample_optimizer.optimize(
        OptimizationRequest(total_budget=huge_budget, num_weeks=4)
    )

    assert any("convergence" in w.lower() for w in res.warnings)
    assert any("extrapolated" in w.lower() for w in res.warnings)


def test_plugin_fallback_without_draws() -> None:
    summary = {
        "target_scale": 100_000.0,
        "channels": {
            "spend_meta": {
                "avg_weekly_spend": 10_000.0,
                "max_weekly_spend": 25_000.0,
                "saturation_lam_mean": 2.4,
                "saturation_beta_dollars_mean": 45_000.0,
            },
            "spend_google": {
                "avg_weekly_spend": 10_000.0,
                "max_weekly_spend": 25_000.0,
                "saturation_lam_mean": 2.8,
                "saturation_beta_dollars_mean": 40_000.0,
            },
        },
    }
    opt = BudgetOptimizer(summary=summary)
    res = opt.optimize(OptimizationRequest(total_budget=80_000.0, num_weeks=4))

    assert res.evaluation_mode == "plugin_mean"
    assert res.projected_lift_ci95 == [res.projected_revenue_lift, res.projected_revenue_lift]
    assert any("plug-in" in w.lower() for w in res.warnings)


@pytest.mark.skipif(
    not (DEMO_MODEL_PATH.exists() and DEMO_SUMMARY_PATH.exists()),
    reason="Demo artifacts not present",
)
def test_demo_artifact_posterior_consistency() -> None:
    opt = BudgetOptimizer.from_artifacts()
    budget_4wk = round(float(opt.avg_weekly_spend.sum()) * 4.0, 2)
    res = opt.optimize(OptimizationRequest(total_budget=budget_4wk, num_weeks=4))

    assert res.evaluation_mode == "posterior_expected"
    assert res.projected_lift_ci95[0] <= res.projected_revenue_lift <= res.projected_lift_ci95[1]
    assert res.prob_positive_lift > 0.5
