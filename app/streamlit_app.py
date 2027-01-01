"""4-tab interactive Bayesian MMM & Budget Optimizer Streamlit web application.

Supports two live data modes:
1. Pre-fitted Demo Store (full 4-chain PyMC-Marketing MCMC via FastAPI or local artifacts)
2. Self-Serve Custom CSV (dynamic column mapping, daily-to-weekly resampling, and fast
   variable-projection bootstrap MMM that updates all 4 tabs in-session).
"""

from __future__ import annotations

import io
import json
import os
from typing import Any

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
try:
    from app.report_pdf import build_audit_pdf
except ImportError:
    from report_pdf import build_audit_pdf
from mmm_engine.config import DEMO_CSV_PATH
from mmm_engine.fast_fit import fit_custom_csv
from mmm_engine.optimizer import (
    DEMO_MODEL_PATH,
    DEMO_SUMMARY_PATH,
    BudgetOptimizer,
    ChannelBounds,
    OptimizationRequest,
)
from mmm_engine.validation import ColumnMapping, prepare_weekly_dataframe

API_BASE_URL: str = os.getenv("MMM_API_URL", "http://127.0.0.1:8000").rstrip("/")

CHANNEL_LABELS: dict[str, str] = {
    "spend_meta": "Meta Ads",
    "spend_google": "Google Search",
    "spend_youtube": "YouTube",
    "spend_email": "Email",
}

CHANNEL_COLORS: dict[str, str] = {
    "spend_meta": "#1877F2",
    "spend_google": "#EA4335",
    "spend_youtube": "#FF0000",
    "spend_email": "#10B981",
}

FALLBACK_PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#EA580C",
    "#059669",
    "#7C3AED",
    "#DB2777",
    "#0891B2",
    "#CA8A04",
    "#4F46E5",
)


def format_channel(channel: str) -> str:
    if channel in CHANNEL_LABELS:
        return CHANNEL_LABELS[channel]
    cleaned = channel.removeprefix("spend_").replace("_", " ").strip()
    return cleaned.title() if cleaned else channel


def get_channel_color(channel: str, index: int) -> str:
    if channel in CHANNEL_COLORS:
        return CHANNEL_COLORS[channel]
    return FALLBACK_PALETTE[index % len(FALLBACK_PALETTE)]


def format_compact_currency(value: float) -> str:
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    if abs_val >= 10_000_000:
        return f"{sign}₹{abs_val / 10_000_000:.2f}Cr"
    if abs_val >= 100_000:
        return f"{sign}₹{abs_val / 100_000:.1f}L"
    if abs_val >= 1_000:
        return f"{sign}₹{abs_val / 1_000:.1f}K"
    return f"{sign}₹{abs_val:,.0f}"


def guess_column_roles(df: pd.DataFrame) -> dict[str, Any]:
    """Heuristically pre-select Date, Target, Media Spend, and Control columns."""
    cols = list(df.columns)
    lower_map = {col: col.lower() for col in cols}

    # 1. Date column
    date_col = cols[0]
    for col, low in lower_map.items():
        if any(tok in low for tok in ("date", "week", "day", "time", "period")):
            date_col = col
            break

    remaining = [c for c in cols if c != date_col]
    numeric_cols = [
        c for c in remaining if pd.api.types.is_numeric_dtype(df[c])
    ] or remaining

    # 2. Target column (Revenue / Sales / Conversions)
    target_col = numeric_cols[-1] if numeric_cols else cols[-1]
    for col in numeric_cols:
        low = lower_map[col]
        if any(
            tok in low
            for tok in ("revenue", "sales", "orders", "conv", "target", "income")
        ):
            target_col = col
            break

    # 3. Control columns (Flags / Promos / Holidays / Price)
    control_cols = [
        col
        for col in numeric_cols
        if col != target_col
        and any(
            tok in lower_map[col]
            for tok in ("promo", "holiday", "flag", "discount", "price", "event")
        )
    ]

    # 4. Media spend columns
    spend_keywords = (
        "spend",
        "cost",
        "media",
        "ads",
        "ad_",
        "meta",
        "fb",
        "facebook",
        "google",
        "search",
        "youtube",
        "yt",
        "tiktok",
        "tv",
        "email",
        "influencer",
        "display",
        "radio",
        "linkedin",
        "snap",
        "social",
    )
    channel_cols = [
        col
        for col in numeric_cols
        if col != target_col
        and col not in control_cols
        and any(tok in lower_map[col] for tok in spend_keywords)
    ]
    if not channel_cols:
        channel_cols = [
            col
            for col in numeric_cols
            if col != target_col and col not in control_cols
        ]

    return {
        "date_col": date_col,
        "target_col": target_col,
        "channel_cols": channel_cols,
        "control_cols": control_cols,
    }


@st.cache_resource(show_spinner=False)
def load_local_engine() -> tuple[dict[str, Any], BudgetOptimizer]:
    """Load pre-fitted demo summary and optimizer once for standalone mode."""
    summary = json.loads(DEMO_SUMMARY_PATH.read_text(encoding="utf-8"))
    optimizer = BudgetOptimizer.from_artifacts(
        summary_path=DEMO_SUMMARY_PATH,
        model_path=DEMO_MODEL_PATH,
    )
    return summary, optimizer


def check_api_available() -> bool:
    """Ping FastAPI /health quickly to detect whether the backend server is up."""
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=1.5)
        return resp.status_code == 200 and resp.json().get("artifacts_loaded", False)
    except Exception:
        return False


def fetch_demo_summary(use_api: bool) -> dict[str, Any]:
    if use_api:
        resp = httpx.get(f"{API_BASE_URL}/demo/metrics", timeout=10.0)
        resp.raise_for_status()
        return resp.json()
    summary, _ = load_local_engine()
    return summary


def run_optimization(
    use_api: bool,
    total_budget: float,
    num_weeks: int,
    channel_bounds: dict[str, dict[str, float]] | None = None,
    custom_optimizer: BudgetOptimizer | None = None,
) -> dict[str, Any]:
    parsed_bounds = (
        {k: ChannelBounds(**v) for k, v in channel_bounds.items()}
        if channel_bounds
        else None
    )
    req = OptimizationRequest(
        total_budget=total_budget,
        num_weeks=num_weeks,
        channel_bounds=parsed_bounds,
    )

    # Custom uploaded datasets run directly against their in-session optimizer
    if custom_optimizer is not None:
        return custom_optimizer.optimize(req).model_dump()

    if use_api:
        payload: dict[str, Any] = {
            "total_budget": total_budget,
            "num_weeks": num_weeks,
        }
        if channel_bounds:
            payload["channel_bounds"] = channel_bounds

        resp = httpx.post(f"{API_BASE_URL}/optimize", json=payload, timeout=15.0)
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text)
            raise ValueError(detail)
        return resp.json()

    _, optimizer = load_local_engine()
    return optimizer.optimize(req).model_dump()


def render_executive_tab(summary: dict[str, Any]) -> None:
    """Tab 1: High-level KPIs, revenue decomposition waterfall, and ROAS forest plot."""
    channels = summary["channels"]
    diag = summary["diagnostics"]
    n_holdout = len(summary["holdout"]["dates"])

    total_rev = summary["total_train_revenue"]
    media_rev = summary["total_media_contribution"]
    baseline_rev = summary["baseline_and_controls_contribution"]
    total_spend = sum(c["total_spend"] for c in channels.values())
    blended_roas = media_rev / total_spend if total_spend > 0 else 0.0
    media_share_pct = (media_rev / total_rev * 100.0) if total_rev > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Revenue (Train)", f"₹{total_rev:,.0f}")
    k2.metric(
        "Paid Media Revenue",
        f"₹{media_rev:,.0f}",
        f"{media_share_pct:.1f}% of total",
    )
    k3.metric("Blended Media ROAS", f"{blended_roas:.2f}x")
    k4.metric(
        f"{n_holdout}-Week Holdout MAPE",
        f"{diag['holdout_mape']:.2%}",
        f"R² = {diag['holdout_r2']:.3f}",
    )

    st.divider()
    col_left, col_right = st.columns(2)

    # 1. Revenue Decomposition Waterfall
    with col_left:
        st.subheader("Revenue Decomposition")
        x_labels = (
            ["Baseline & Controls"]
            + [format_channel(ch) for ch in channels]
            + ["Total Revenue"]
        )
        y_values = (
            [baseline_rev]
            + [channels[ch]["contribution_mean"] for ch in channels]
            + [total_rev]
        )
        measures = ["relative"] * (len(channels) + 1) + ["total"]

        fig_waterfall = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=measures,
                x=x_labels,
                y=y_values,
                text=[format_compact_currency(v) for v in y_values],
                textposition="outside",
                increasing={"marker": {"color": "#2563EB"}},
                totals={"marker": {"color": "#0F172A"}},
            )
        )
        fig_waterfall.update_layout(
            height=420,
            margin={"t": 30, "b": 20, "l": 10, "r": 10},
            yaxis_title="Attributed Revenue (₹)",
            showlegend=False,
        )
        st.plotly_chart(fig_waterfall, width="stretch")

    # 2. Channel ROAS Forest Plot with 95% Uncertainty Intervals
    with col_right:
        ci_label = (
            "95% Bootstrap CI"
            if summary.get("fit_mode") == "fast_bootstrap"
            else "95% Credible Interval"
        )
        st.subheader(f"Channel ROAS ({ci_label})")
        sorted_chs = sorted(
            channels.keys(),
            key=lambda ch: channels[ch]["roas_mean"],
        )
        names = [format_channel(ch) for ch in sorted_chs]
        means = [channels[ch]["roas_mean"] for ch in sorted_chs]
        err_plus = [
            max(0.0, channels[ch]["roas_ci95"][1] - channels[ch]["roas_mean"])
            for ch in sorted_chs
        ]
        err_minus = [
            max(0.0, channels[ch]["roas_mean"] - channels[ch]["roas_ci95"][0])
            for ch in sorted_chs
        ]

        fig_forest = go.Figure(
            go.Scatter(
                x=means,
                y=names,
                mode="markers+text",
                text=[f"{m:.2f}x" for m in means],
                textposition="top center",
                marker={"size": 12, "color": "#2563EB"},
                error_x={
                    "type": "data",
                    "symmetric": False,
                    "array": err_plus,
                    "arrayminus": err_minus,
                    "thickness": 2.5,
                    "width": 6,
                    "color": "#64748B",
                },
            )
        )
        fig_forest.add_vline(
            x=1.0,
            line_dash="dash",
            line_color="#EF4444",
            annotation_text="Break-even (1.0x)",
            annotation_position="bottom right",
        )
        fig_forest.update_layout(
            height=420,
            margin={"t": 30, "b": 20, "l": 10, "r": 10},
            xaxis_title="Return on Ad Spend (ROAS)",
        )
        st.plotly_chart(fig_forest, width="stretch")

    # 3. Clean Summary Table
    st.subheader("Channel Performance Breakdown")
    rows = []
    for ch, stats in channels.items():
        lo, hi = stats["roas_ci95"]
        rows.append(
            {
                "Channel": format_channel(ch),
                "Total Spend": f"₹{stats['total_spend']:,.0f}",
                "Avg Weekly Spend": f"₹{stats['avg_weekly_spend']:,.0f}",
                "Attributed Revenue": f"₹{stats['contribution_mean']:,.0f}",
                "ROAS (Mean)": f"{stats['roas_mean']:.2f}x",
                "ROAS (95% CI)": f"[{lo:.2f}x, {hi:.2f}x]",
                "Adstock Decay (α)": f"{stats['adstock_alpha_mean']:.2f}",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def render_curves_tab(summary: dict[str, Any]) -> None:
    """Tab 2: Diminishing-returns saturation curves and weekly adstock memory profiles."""
    sat_curves = summary["saturation_curves"]
    adstock_profiles = summary["adstock_profiles"]

    st.subheader("Diminishing Returns (Logistic Saturation Curves)")
    st.caption(
        "Each marker shows the brand's current average weekly spend. "
        "Flatter slope to the right of a marker signals a saturated channel."
    )

    fig_sat = go.Figure()
    for idx, (ch, curve) in enumerate(sat_curves.items()):
        color = get_channel_color(ch, idx)
        label = format_channel(ch)

        fig_sat.add_trace(
            go.Scatter(
                x=curve["spend_grid"],
                y=curve["response_mean"],
                mode="lines",
                name=label,
                line={"color": color, "width": 3},
            )
        )
        fig_sat.add_trace(
            go.Scatter(
                x=[curve["current_avg_spend"]],
                y=[curve["current_avg_response"]],
                mode="markers",
                name=f"{label} (Current Avg)",
                marker={
                    "size": 12,
                    "color": color,
                    "line": {"color": "#FFFFFF", "width": 2},
                },
                showlegend=False,
                hovertemplate=(
                    f"<b>{label} Current Avg</b><br>"
                    "Weekly Spend: ₹%{x:,.0f}<br>"
                    "Weekly Revenue: ₹%{y:,.0f}<extra></extra>"
                ),
            )
        )

    fig_sat.update_layout(
        height=440,
        xaxis_title="Weekly Channel Spend (₹)",
        yaxis_title="Expected Weekly Attributed Revenue (₹)",
        hovermode="closest",
        margin={"t": 20, "b": 20, "l": 10, "r": 10},
    )
    st.plotly_chart(fig_sat, width="stretch")

    st.divider()
    st.subheader("Weekly Adstock Carryover (Ad Memory Decay)")
    st.caption(
        "Share of a channel's total ad impact realized in Week 0 (same week) "
        "through Week 7 after the ad runs."
    )

    fig_adstock = go.Figure()
    for idx, (ch, weights) in enumerate(adstock_profiles.items()):
        lags = [f"Week {i}" for i in range(len(weights))]
        fig_adstock.add_trace(
            go.Bar(
                x=lags,
                y=[w * 100.0 for w in weights],
                name=format_channel(ch),
                marker_color=get_channel_color(ch, idx),
            )
        )

    fig_adstock.update_layout(
        barmode="group",
        height=380,
        xaxis_title="Lag After Ad Exposure",
        yaxis_title="Share of Total Impact (%)",
        margin={"t": 20, "b": 20, "l": 10, "r": 10},
    )
    st.plotly_chart(fig_adstock, width="stretch")


def render_optimizer_tab(
    summary: dict[str, Any],
    use_api: bool,
    dataset_key: str,
    custom_optimizer: BudgetOptimizer | None = None,
) -> None:
    """Tab 3: Interactive constrained budget simulator with uncertainty intervals."""
    channels = summary["channels"]
    hist_weekly_total = max(
        100.0, sum(c["avg_weekly_spend"] for c in channels.values())
    )

    st.subheader("Live Budget Reallocation Simulator")
    st.caption(
        "Choose your upcoming budget and optional channel guardrails. "
        "The solver equalizes marginal ROAS across channels to maximize incremental revenue."
    )

    use_guardrails = st.checkbox(
        "Enforce custom min/max spend guardrails per channel",
        value=False,
        key=f"guardrails_toggle_{dataset_key}",
    )

    with st.form(f"budget_optimizer_form_{dataset_key}"):
        c1, c2 = st.columns([1, 2])
        num_weeks = c1.slider(
            "Planning Horizon (Weeks)",
            min_value=1,
            max_value=12,
            value=4,
            key=f"weeks_{dataset_key}",
        )

        # Adaptive slider bounds that scale cleanly to any brand's spend size
        raw_default = max(100, int(round(hist_weekly_total * num_weeks)))
        min_budget = max(50, int(round(raw_default * 0.4)))
        max_budget = max(min_budget + 100, int(round(raw_default * 2.0)))
        step_size = max(10, int(round((max_budget - min_budget) / 100, -1)) or 10)
        default_budget = min(max_budget, max(min_budget, raw_default))

        total_budget = c2.slider(
            "Total Media Budget (₹)",
            min_value=min_budget,
            max_value=max_budget,
            value=default_budget,
            step=step_size,
            format="₹%d",
            key=f"budget_{dataset_key}",
        )

        custom_bounds: dict[str, dict[str, float]] = {}
        if use_guardrails:
            with st.expander(
                "Channel Spend Guardrails (₹ for entire horizon)", expanded=True
            ):
                for ch, stats in channels.items():
                    base_ch = stats["avg_weekly_spend"] * num_weeks
                    lo_default = min(
                        float(max_budget), max(0.0, round(base_ch * 0.5, 0))
                    )
                    hi_default = min(
                        float(max_budget),
                        max(lo_default, round(base_ch * 1.5, 0)),
                    )

                    g1, g2 = st.columns(2)
                    lo = g1.number_input(
                        f"{format_channel(ch)} Min (₹)",
                        min_value=0.0,
                        max_value=float(max_budget),
                        value=lo_default,
                        step=float(step_size),
                        key=f"min_{dataset_key}_{ch}",
                    )
                    hi = g2.number_input(
                        f"{format_channel(ch)} Max (₹)",
                        min_value=0.0,
                        max_value=float(max_budget),
                        value=hi_default,
                        step=float(step_size),
                        key=f"max_{dataset_key}_{ch}",
                    )
                    custom_bounds[ch] = {"min_spend": lo, "max_spend": hi}

        st.form_submit_button("Optimize Budget", type="primary", width="stretch")

    try:
        result = run_optimization(
            use_api=use_api,
            total_budget=float(total_budget),
            num_weeks=int(num_weeks),
            channel_bounds=custom_bounds if use_guardrails else None,
            custom_optimizer=custom_optimizer,
        )
    except ValueError as exc:
        st.error(f"Constraint error: {exc}")
        return
    except Exception as exc:
        st.error(f"Optimization failed: {exc}")
        return

    # Evaluation mode caption & automatic quality/extrapolation warnings
    if result.get("evaluation_mode") == "posterior_expected":
        st.caption(
            "Mode: Bayesian posterior-expected revenue (accounts for parameter uncertainty and correlation)."
        )
    elif result.get("evaluation_mode") == "plugin_mean":
        st.caption(
            "Mode: Plug-in parameter means (posterior draws not loaded)."
        )
    opt_warnings = result.get("warnings") or []
    if opt_warnings:
        if len(opt_warnings) == 1:
            st.warning(opt_warnings[0])
        else:
            st.warning("\n".join(f"- {msg}" for msg in opt_warnings))

    # KPI Row
    ci_lo, ci_hi = result["projected_lift_ci95"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Current Mix Revenue", f"₹{result['current_projected_revenue']:,.0f}")
    m2.metric(
        "Optimal Mix Revenue",
        f"₹{result['optimal_projected_revenue']:,.0f}",
        f"+₹{result['projected_revenue_lift']:,.0f} ({result['projected_lift_pct']:+.2f}%)",
    )
    m3.metric("Lift 95% Interval", f"[₹{ci_lo:,.0f}, ₹{ci_hi:,.0f}]")
    m4.metric(
        "Prob. Positive Lift",
        f"{result['prob_positive_lift']:.1%}",
        f"Solved in {result['solve_time_ms']:.1f} ms",
    )

    allocs = result["allocations"]
    labels = [format_channel(a["channel"]) for a in allocs]

    fig_alloc = go.Figure(
        data=[
            go.Bar(
                name="Current Historical Mix",
                x=labels,
                y=[a["current_spend"] for a in allocs],
                marker_color="#94A3B8",
            ),
            go.Bar(
                name="Recommended Optimal Mix",
                x=labels,
                y=[a["recommended_spend"] for a in allocs],
                marker_color="#2563EB",
            ),
        ]
    )
    fig_alloc.update_layout(
        barmode="group",
        height=390,
        yaxis_title=f"Spend Over {num_weeks} Weeks (₹)",
        margin={"t": 25, "b": 20, "l": 10, "r": 10},
    )
    st.plotly_chart(fig_alloc, width="stretch")

    table_rows = [
        {
            "Channel": format_channel(a["channel"]),
            "Current Spend": f"₹{a['current_spend']:,.0f}",
            "Recommended Spend": f"₹{a['recommended_spend']:,.0f}",
            "Shift (₹)": f"₹{a['delta_spend']:+,.0f}",
            "Shift (%)": f"{a['delta_pct']:+.1f}%",
            "Current ROAS": f"{a['current_roas']:.2f}x",
            "Optimal mROAS": f"{a['recommended_marginal_roas']:.2f}x",
        }
        for a in allocs
    ]
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    st.divider()
    with st.expander("Export Client-Ready PDF Report (2 Pages)", expanded=False):
        r1, r2, r3 = st.columns([2, 2, 1])
        brand_name = r1.text_input(
            "Brand / Store Name",
            value="Sample Store",
            key=f"pdf_brand_{dataset_key}",
        )
        date_period = r2.text_input(
            "Date Period Covered",
            value="",
            placeholder="e.g., Sep 2026 - Nov 2026",
            key=f"pdf_period_{dataset_key}",
        )
        pdf_currency = r3.selectbox(
            "PDF Currency",
            options=["$", "Rs."],
            index=1,
            key=f"pdf_curr_{dataset_key}",
        )
        prepared_by = st.text_input(
            "Prepared By (Footer)",
            value="Shibu Jaiswal",
            key=f"pdf_author_{dataset_key}",
        )
        analyst_note = st.text_area(
            "Optional Plain-English Note (Page 1)",
            value="",
            placeholder="e.g., Cut broad retargeting first and reinvest into top-performing acquisition ads.",
            max_chars=420,
            height=75,
            key=f"pdf_note_{dataset_key}",
        )

        # Fingerprint current settings so stale PDFs are never downloaded
        sig = (
            dataset_key,
            round(float(total_budget), 2),
            int(num_weeks),
            brand_name,
            date_period,
            pdf_currency,
            prepared_by,
            analyst_note,
            round(float(result["projected_revenue_lift"]), 2),
            tuple((a["channel"], round(float(a["recommended_spend"]), 2)) for a in allocs),
        )
        state_key = f"pdf_cache_{dataset_key}"

        if st.button("Generate 2-Page PDF Report", type="primary", key=f"pdf_gen_{dataset_key}"):
            with st.spinner("Building PDF report..."):
                pdf_bytes = build_audit_pdf(
                    result=result,
                    summary=summary,
                    brand_name=brand_name,
                    date_period=date_period,
                    analyst_note=analyst_note,
                    prepared_by=prepared_by,
                    currency_symbol=pdf_currency,
                    channel_formatter=format_channel,
                )
            safe_brand = "".join(
                ch if ch.isalnum() else "_" for ch in (brand_name.strip() or "client_store")
            ).strip("_").lower()
            st.session_state[state_key] = (
                sig,
                pdf_bytes,
                f"{safe_brand}_ad_budget_audit.pdf",
            )

        cached = st.session_state.get(state_key)
        if cached and cached[0] == sig:
            st.success("Report ready — click below to download.")
            st.download_button(
                label="Download 2-Page PDF",
                data=cached[1],
                file_name=cached[2],
                mime="application/pdf",
                key=f"pdf_dl_{dataset_key}",
            )
        elif cached:
            st.info("Settings changed — click 'Generate 2-Page PDF Report' to refresh.")


def render_upload_and_health_tab(summary: dict[str, Any]) -> None:
    """Tab 4: Interactive column mapper for any marketing CSV + model health diagnostics."""
    diag = summary["diagnostics"]
    holdout = summary["holdout"]
    n_holdout = len(holdout["dates"])
    is_fast_fit = summary.get("fit_mode") == "fast_bootstrap"

    st.subheader("1. Upload & Analyze Any Marketing CSV")
    c_dl, c_info = st.columns([1, 2])
    if DEMO_CSV_PATH.exists():
        c_dl.download_button(
            label="Download Sample CSV Template",
            data=DEMO_CSV_PATH.read_bytes(),
            file_name="sample_mmm_weekly.csv",
            mime="text/csv",
            width="stretch",
        )
    c_info.caption(
        "Upload any weekly **or daily** marketing CSV with a Date column, a Target column "
        "(Revenue/Sales/Conversions), and 1+ Media Spend columns (min 52 weekly rows after resampling)."
    )

    uploaded = st.file_uploader(
        "Upload your marketing CSV file",
        type=["csv"],
        key="custom_csv_uploader",
    )

    if uploaded is not None:
        file_sig = f"{uploaded.name}_{uploaded.size}"
        try:
            raw_df = pd.read_csv(io.BytesIO(uploaded.getvalue()))
        except Exception as exc:
            st.error(f"Could not parse CSV file: {exc}")
        else:
            if raw_df.empty or len(raw_df.columns) < 3:
                st.error(
                    "CSV must contain at least 3 columns (Date, Target, and 1+ Media Spend column)."
                )
            else:
                with st.expander(
                    f"Preview `{uploaded.name}` ({len(raw_df):,} rows × {len(raw_df.columns)} columns)",
                    expanded=False,
                ):
                    st.dataframe(raw_df.head(5), hide_index=True, width="stretch")

                guesses = guess_column_roles(raw_df)
                all_cols = list(raw_df.columns)

                st.markdown("**Map Your CSV Columns**")
                m1, m2 = st.columns(2)
                date_col = m1.selectbox(
                    "Date Column",
                    options=all_cols,
                    index=all_cols.index(guesses["date_col"]),
                    key=f"map_date_{file_sig}",
                )
                target_candidates = [c for c in all_cols if c != date_col]
                default_target_idx = (
                    target_candidates.index(guesses["target_col"])
                    if guesses["target_col"] in target_candidates
                    else len(target_candidates) - 1
                )
                target_col = m2.selectbox(
                    "Target Column (Revenue / Sales / Conversions)",
                    options=target_candidates,
                    index=default_target_idx,
                    key=f"map_target_{file_sig}",
                )

                remaining_cols = [
                    c for c in all_cols if c not in (date_col, target_col)
                ]
                default_channels = [
                    c for c in guesses["channel_cols"] if c in remaining_cols
                ]
                channel_cols = st.multiselect(
                    "Paid Media Spend Columns",
                    options=remaining_cols,
                    default=default_channels,
                    key=f"map_channels_{file_sig}",
                )

                control_candidates = [
                    c for c in remaining_cols if c not in channel_cols
                ]
                default_controls = [
                    c for c in guesses["control_cols"] if c in control_candidates
                ]
                control_cols = st.multiselect(
                    "Optional Control Columns (Promos, Holidays, Price)",
                    options=control_candidates,
                    default=default_controls,
                    key=f"map_controls_{file_sig}",
                )

                auto_resample = st.checkbox(
                    "Automatically aggregate daily rows into weekly buckets (Monday-anchored)",
                    value=True,
                    key=f"map_resample_{file_sig}",
                )

                if st.button(
                    "Validate & Fit Custom MMM", type="primary", width="stretch"
                ):
                    mapping = ColumnMapping(
                        date_col=date_col,
                        target_col=target_col,
                        channel_cols=channel_cols,
                        control_cols=control_cols,
                        min_weeks=52,
                        auto_resample_weekly=auto_resample,
                    )
                    _, report = prepare_weekly_dataframe(raw_df, mapping=mapping)
                    st.session_state["last_validation_report"] = report.model_dump()

                    if report.is_valid:
                        try:
                            with st.spinner(
                                "Fitting adstock + saturation MMM & bootstrap intervals..."
                            ):
                                custom_summary, lam_draws, beta_draws = fit_custom_csv(
                                    raw_df,
                                    mapping=mapping,
                                    n_bootstrap=200,
                                )
                                custom_opt = BudgetOptimizer(
                                    summary=custom_summary,
                                    posterior_lam_draws=lam_draws,
                                    posterior_beta_dollars_draws=beta_draws,
                                )
                        except Exception as exc:
                            st.error(f"Model fitting failed: {exc}")
                        else:
                            st.session_state["active_dataset"] = "custom"
                            st.session_state["custom_filename"] = uploaded.name
                            st.session_state["custom_summary"] = custom_summary
                            st.session_state["custom_optimizer"] = custom_opt
                            st.rerun()

                last_report = st.session_state.get("last_validation_report")
                if last_report is not None:
                    if last_report["is_valid"]:
                        resample_note = (
                            " (auto-resampled from daily)"
                            if last_report["resampled_from_daily"]
                            else ""
                        )
                        st.success(
                            f"Validation passed: {last_report['n_rows']} weekly rows "
                            f"({last_report['date_start']} → {last_report['date_end']}){resample_note}."
                        )
                    else:
                        st.error(
                            "CSV failed validation. Fix the issues below before fitting:"
                        )
                        for err in last_report["errors"]:
                            st.markdown(f"- {err}")

                    for warn in last_report["warnings"]:
                        st.warning(warn)

                    if last_report["vif_scores"]:
                        vif_df = pd.DataFrame(
                            [
                                {
                                    "Channel": format_channel(ch),
                                    "VIF Score": vif,
                                    "Status": (
                                        "High Collinearity (>10)"
                                        if vif > 10.0
                                        else "Healthy"
                                    ),
                                }
                                for ch, vif in last_report["vif_scores"].items()
                            ]
                        )
                        st.dataframe(vif_df, hide_index=True, width="stretch")

    st.divider()
    st.subheader("2. Model Convergence & Holdout Health")

    if diag["passed"]:
        mode_label = (
            f"Fast Bootstrap MMM ({summary.get('fit_time_sec', 0):.2f}s)"
            if is_fast_fit
            else "Full 4-Chain PyMC-Marketing MCMC"
        )
        st.success(f"All quality gates passed — Active Engine: **{mode_label}**.")
    else:
        st.warning(f"Diagnostic warnings: {', '.join(diag['failed_checks'])}")

    d1, d2, d3, d4 = st.columns(4)
    if is_fast_fit:
        d1.metric(
            "Solver Mode",
            "Fast Bootstrap",
            f"{summary.get('fit_time_sec', 0):.2f}s fit",
        )
        d2.metric("Bootstrap Draws", f"{summary.get('n_bootstrap', 200)}")
        d3.metric(f"{n_holdout}-Wk Holdout R²", f"{diag['holdout_r2']:.3f}")
        d4.metric(
            "95% CI Coverage",
            f"{diag['holdout_ci95_coverage']:.0%}",
            f"MAPE: {diag['holdout_mape']:.2%}",
        )
    else:
        d1.metric("Divergences", f"{diag['divergences']}", "Target: 0")
        d2.metric("Max R-hat", f"{diag['max_rhat']:.4f}", "Target: < 1.01")
        d3.metric(
            "Min ESS (Bulk / Tail)",
            f"{diag['min_ess_bulk']:.0f} / {diag['min_ess_tail']:.0f}",
        )
        d4.metric(
            "95% CI Coverage",
            f"{diag['holdout_ci95_coverage']:.0%}",
            f"MAPE: {diag['holdout_mape']:.2%}",
        )

    fig_holdout = go.Figure()
    dates = holdout["dates"]

    fig_holdout.add_trace(
        go.Scatter(
            x=dates + dates[::-1],
            y=holdout["ci95_high"] + holdout["ci95_low"][::-1],
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.18)",
            line={"color": "rgba(255,255,255,0)"},
            name="95% Interval",
            hoverinfo="skip",
        )
    )
    fig_holdout.add_trace(
        go.Scatter(
            x=dates,
            y=holdout["predicted_mean"],
            mode="lines+markers",
            name="Predicted Revenue (Mean)",
            line={"color": "#2563EB", "width": 2.5},
        )
    )
    fig_holdout.add_trace(
        go.Scatter(
            x=dates,
            y=holdout["actual"],
            mode="lines+markers",
            name="Actual Revenue",
            line={"color": "#0F172A", "width": 2.5, "dash": "dot"},
        )
    )
    fig_holdout.update_layout(
        title=f"{n_holdout}-Week Out-of-Sample Holdout Validation",
        height=380,
        xaxis_title="Week",
        yaxis_title="Weekly Revenue (₹)",
        margin={"t": 45, "b": 20, "l": 10, "r": 10},
    )
    st.plotly_chart(fig_holdout, width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Bayesian MMM & Budget Optimizer",
        page_icon="📊",
        layout="wide",
    )

    if not DEMO_SUMMARY_PATH.exists():
        st.error(
            "Model artifacts not found. Run `python -m mmm_engine.model` first "
            "to train and export `data/artifacts/demo_summary.json`."
        )
        return

    if "active_dataset" not in st.session_state:
        st.session_state["active_dataset"] = "demo"

    use_api = check_api_available()
    is_custom = (
        st.session_state["active_dataset"] == "custom"
        and st.session_state.get("custom_summary") is not None
        and st.session_state.get("custom_optimizer") is not None
    )

    if is_custom:
        summary = st.session_state["custom_summary"]
        custom_optimizer = st.session_state["custom_optimizer"]
        dataset_key = f"custom_{st.session_state.get('custom_filename', 'data')}"
    else:
        summary = fetch_demo_summary(use_api=use_api)
        custom_optimizer = None
        dataset_key = "demo"

    active_channels = [format_channel(ch) for ch in summary["channels"]]

    with st.sidebar:
        st.title("Bayesian MMM")
        st.caption("PyMC-Marketing + SLSQP Optimizer")

        if is_custom:
            st.success(
                f"Dataset: {st.session_state.get('custom_filename', 'Custom CSV')}"
            )
            st.caption("Engine: Fast Variable-Projection Bootstrap")
            if st.button("Reset to Demo Store", width="stretch"):
                st.session_state["active_dataset"] = "demo"
                st.session_state.pop("last_validation_report", None)
                st.rerun()
        else:
            if use_api:
                st.success("Engine: FastAPI Backend (Live)")
            else:
                st.info("Engine: Local Artifacts (Standalone)")
            st.caption("Dataset: E-Commerce Demo (PyMC MCMC)")

        st.divider()
        st.markdown(
            f"**Training Window:**  \n"
            f"{summary['train_date_start']} → {summary['train_date_end']} "
            f"({summary['train_weeks']} weeks)"
        )
        st.markdown(
            f"**Channels ({len(active_channels)}):** {', '.join(active_channels)}"
        )

    st.title("Bayesian Marketing Mix Modeling & Budget Optimizer")
    if is_custom:
        st.info(
            f"Viewing custom analysis for **`{st.session_state.get('custom_filename')}`** "
            f"(fitted in {summary.get('fit_time_sec', 0):.2f}s). "
            "Use the sidebar button to switch back to the full PyMC-Marketing demo store."
        )
    else:
        st.caption(
            "Measure true incremental channel ROAS with uncertainty intervals, spot saturation, "
            "and reallocate ad spend to maximize revenue. Upload any CSV in Tab 4 to run on your own data."
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive ROAS",
            "Saturation & Adstock",
            "Live Budget Simulator",
            "Upload Any CSV & Model Health",
        ]
    )

    with tab1:
        render_executive_tab(summary)
    with tab2:
        render_curves_tab(summary)
    with tab3:
        render_optimizer_tab(
            summary,
            use_api=use_api,
            dataset_key=dataset_key,
            custom_optimizer=custom_optimizer,
        )
    with tab4:
        render_upload_and_health_tab(summary)


if __name__ == "__main__":
    main()