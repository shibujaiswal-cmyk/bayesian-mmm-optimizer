from __future__ import annotations

import io
import re
from datetime import date
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
from fpdf import FPDF
from fpdf.enums import XPos, YPos
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np


# Palette (matches your Streamlit dashboard)
_NAVY = (15, 23, 42)
_BLUE = (37, 99, 235)
_BLUE_SOFT = (239, 246, 255)
_GREEN = (21, 128, 61)
_GREEN_SOFT = (240, 253, 244)
_AMBER = (180, 83, 9)
_RED = (185, 28, 28)
_SLATE = (71, 85, 105)
_MUTED = (100, 116, 139)
_BORDER = (203, 213, 225)
_ROW_ALT = (248, 250, 252)
_WHITE = (255, 255, 255)


def _safe_text(value: Any) -> str:
    """Keep text strictly Latin-1 safe for built-in fpdf2 Helvetica."""
    text = str(value) if value is not None else ""
    replacements = {
        "\u20b9": "Rs. ",
        "\u2014": " - ",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "-",
        "\u2026": "...",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = re.sub(r"\s+", " ", text).strip()
    return text.encode("latin-1", "replace").decode("latin-1")


def _normalize_symbol(currency_symbol: str) -> str:
    sym = currency_symbol.strip() or "$"
    if sym == "\u20b9":
        return "Rs."
    return _safe_text(sym) or "$"


def _fmt_money(amount: float, symbol: str, signed: bool = False) -> str:
    sym = _normalize_symbol(symbol)
    sep = " " if sym.endswith(".") else ""
    if abs(amount) < 0.5:
        return f"{sym}{sep}0"
    if amount < 0:
        return f"-{sym}{sep}{abs(amount):,.0f}"
    prefix = "+" if signed else ""
    return f"{prefix}{sym}{sep}{amount:,.0f}"


def _fmt_short_money(amount: float, symbol: str) -> str:
    sym = _normalize_symbol(symbol)
    sep = " " if sym.endswith(".") else ""
    sign = "-" if amount < 0 else ""
    val = abs(amount)
    if sym == "Rs.":
        if val >= 1e7:
            return f"{sign}{sym}{sep}{val / 1e7:.2f}Cr"
        if val >= 1e5:
            return f"{sign}{sym}{sep}{val / 1e5:.1f}L"
        if val >= 1e3:
            return f"{sign}{sym}{sep}{val / 1e3:.0f}K"
        return f"{sign}{sym}{sep}{val:,.0f}"
    if val >= 1e6:
        return f"{sign}{sym}{val / 1e6:.2f}M"
    if val >= 1e3:
        return f"{sign}{sym}{val / 1e3:.1f}K"
    return f"{sign}{sym}{val:,.0f}"


def _truncate(text: str, max_chars: int) -> str:
    clean = _safe_text(text)
    return clean if len(clean) <= max_chars else clean[: max_chars - 3].rstrip() + "..."


def _default_channel_label(channel: str) -> str:
    return channel.replace("_", " ").replace("-", " ").title()


def _extract_holdout_note(summary: dict[str, Any] | None) -> str:
    if not summary:
        return ""
    parts: list[str] = []

    holdout = summary.get("holdout")
    n_weeks = None
    if isinstance(holdout, dict):
        dates = holdout.get("dates")
        if isinstance(dates, list) and dates:
            n_weeks = len(dates)
        else:
            for k in ("n_weeks", "test_weeks"):
                v = holdout.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    n_weeks = int(v)
                    break

    diag = summary.get("diagnostics")
    diag = diag if isinstance(diag, dict) else {}

    r2 = diag.get("holdout_r2")
    if r2 is None and isinstance(holdout, dict):
        r2 = holdout.get("r2", holdout.get("r_squared"))
    mape = diag.get("holdout_mape")
    if mape is None and isinstance(holdout, dict):
        mape = holdout.get("mape", holdout.get("mape_pct"))
    cov = diag.get("holdout_ci95_coverage")

    if n_weeks is not None:
        parts.append(f"Holdout: {n_weeks} wks")
    elif isinstance(summary.get("fit_mode"), str) and summary["fit_mode"].strip():
        parts.append(f"Fit mode: {summary['fit_mode'].replace('_', ' ').title()}")

    if isinstance(r2, (int, float)) and not isinstance(r2, bool):
        parts.append(f"R2: {r2:.2f}")
    if isinstance(mape, (int, float)) and not isinstance(mape, bool):
        pct = mape * 100.0 if 0 < abs(mape) < 1.0 else mape
        parts.append(f"MAPE: {pct:.1f}%")
    if isinstance(cov, (int, float)) and not isinstance(cov, bool):
        cov_pct = cov * 100.0 if 0 <= cov <= 1.0 else cov
        parts.append(f"95% Cov.: {cov_pct:.0f}%")

    max_rhat = diag.get("max_rhat")
    min_ess = diag.get("min_ess_bulk")
    if isinstance(max_rhat, (int, float)) and not isinstance(max_rhat, bool):
        tag = f"R-hat: {max_rhat:.2f}"
        if isinstance(min_ess, (int, float)) and not isinstance(min_ess, bool):
            tag += f" (ESS {int(round(min_ess))})"
        if diag.get("passed") is False:
            tag += " [low ESS/mixing]"
        parts.append(tag)

    return "  |  ".join(parts)


def _build_actions(
    result: dict[str, Any],
    labels: dict[str, str],
    symbol: str,
) -> list[tuple[str, str]]:
    allocs = result.get("allocations", [])
    num_weeks = int(result.get("num_weeks", 4))
    prob_pos = float(result.get("prob_positive_lift", 0.0))
    ci_lo, ci_hi = result.get("projected_lift_ci95", [0.0, 0.0])

    actions: list[tuple[str, str]] = []
    if allocs:
        inc = max(allocs, key=lambda a: float(a.get("delta_spend", 0.0)))
        dec = min(allocs, key=lambda a: float(a.get("delta_spend", 0.0)))
        inc_delta = float(inc.get("delta_spend", 0.0))
        dec_delta = float(dec.get("delta_spend", 0.0))

        if inc_delta >= 1.0:
            inc_name = labels[inc["channel"]]
            actions.append(
                (
                    f"Scale up {inc_name}:",
                    f"Shift {_fmt_money(inc_delta, symbol, signed=True)} "
                    f"({float(inc.get('delta_pct', 0.0)):+.1f}%) into {inc_name} over the next "
                    f"{num_weeks} weeks. This channel still offers stronger marginal return at your current budget.",
                )
            )

        if dec_delta <= -1.0:
            dec_name = labels[dec["channel"]]
            actions.append(
                (
                    f"Trim {dec_name}:",
                    f"Reduce {dec_name} by {_fmt_money(abs(dec_delta), symbol)} "
                    f"({float(dec.get('delta_pct', 0.0)):+.1f}%). Higher spend here is showing "
                    f"diminishing returns compared to other channels.",
                )
            )

        if not actions:
            actions.append(
                (
                    "Maintain current mix:",
                    "Your existing channel split is already close to the model's optimum for this budget. "
                    "Focus on ad creatives and landing-page conversion before shifting spend.",
                )
            )

    if prob_pos >= 0.80:
        conf_text = (
            f"High confidence ({prob_pos:.0%} chance of positive lift; "
            f"95% range {_fmt_money(ci_lo, symbol, signed=True)} to {_fmt_money(ci_hi, symbol, signed=True)}). "
            "Test the recommended split for 30 days, then re-audit with fresh data."
        )
    elif prob_pos >= 0.60:
        conf_text = (
            f"Moderate confidence ({prob_pos:.0%} chance of positive lift; "
            f"95% range {_fmt_money(ci_lo, symbol, signed=True)} to {_fmt_money(ci_hi, symbol, signed=True)}). "
            "Start by shifting half the recommended amount and review weekly revenue."
        )
    else:
        conf_text = (
            f"Cautious estimate ({prob_pos:.0%} chance of positive lift; "
            f"95% range {_fmt_money(ci_lo, symbol, signed=True)} to {_fmt_money(ci_hi, symbol, signed=True)}). "
            "Keep shifts small first and gather a few more weeks of clean data."
        )
    actions.append(("Confidence & pacing:", conf_text))
    return actions[:3]


def _render_spend_chart(
    allocs: list[dict[str, Any]],
    labels: dict[str, str],
    symbol: str,
) -> io.BytesIO:
    fig = Figure(figsize=(8.2, 3.55), dpi=200)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    names = [_truncate(labels[a["channel"]], 15) for a in allocs]
    curr = [float(a.get("current_spend", 0.0)) for a in allocs]
    rec = [float(a.get("recommended_spend", 0.0)) for a in allocs]

    x = np.arange(len(names))
    bar_w = 0.36
    b1 = ax.bar(x - bar_w / 2, curr, bar_w, label="Current Spend", color="#94A3B8", zorder=3)
    b2 = ax.bar(x + bar_w / 2, rec, bar_w, label="Recommended Spend", color="#2563EB", zorder=3)

    max_val = max(curr + rec + [10.0])
    ax.set_ylim(0, max_val * 1.24)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max_val * 0.025,
            _fmt_short_money(h, symbol),
            ha="center",
            va="bottom",
            fontsize=7.2,
            color="#334155",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5, color="#1E293B", rotation=10 if len(names) > 5 else 0)
    ax.yaxis.grid(True, linestyle="--", linewidth=0.6, color="#E2E8F0", zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8, colors="#475569")
    ax.yaxis.set_major_formatter(lambda val, _pos: _fmt_short_money(val, symbol))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 1.13),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.subplots_adjust(left=0.11, right=0.97, top=0.84, bottom=0.18)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="white")
    buf.seek(0)
    return buf


def _render_lift_ci_chart(
    lift: float,
    ci_lo: float,
    ci_hi: float,
    symbol: str,
) -> io.BytesIO:
    fig = Figure(figsize=(8.2, 1.85), dpi=200)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    vals = [0.0, ci_lo, lift, ci_hi]
    low_x = min(vals)
    high_x = max(vals)
    span = high_x - low_x
    pad = span * 0.16 if span > 0 else max(100.0, abs(lift) * 0.35)
    ax.set_xlim(low_x - pad, high_x + pad)
    ax.set_ylim(-0.6, 0.7)

    # Zero break-even line
    ax.axvline(0.0, ymin=0.0, ymax=0.82, color="#64748B", linestyle="--", linewidth=1.1, zorder=1)
    ax.text(
        0.0,
        0.52,
        "Break-even (0)",
        ha="center",
        va="bottom",
        fontsize=7.3,
        color="#475569",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.6},
        zorder=5,
    )

    if abs(ci_hi - ci_lo) > 1e-6:
        ax.plot([ci_lo, ci_hi], [0.0, 0.0], color="#93C5FD", linewidth=10, solid_capstyle="round", zorder=2)
        ax.scatter([ci_lo, ci_hi], [0.0, 0.0], color="#2563EB", s=34, zorder=3)
    ax.scatter([lift], [0.0], color="#0F172A", s=90, marker="D", zorder=4, label="Expected Lift")

    subtitle = (
        f"Low: {_fmt_money(ci_lo, symbol, signed=True)}   |   "
        f"Expected: {_fmt_money(lift, symbol, signed=True)}   |   "
        f"High: {_fmt_money(ci_hi, symbol, signed=True)}"
    )
    ax.set_title(subtitle, fontsize=8.4, color="#334155", pad=10, fontweight="bold")

    ax.set_yticks([])
    ax.xaxis.set_major_formatter(lambda val, _pos: _fmt_short_money(val, symbol))
    ax.tick_params(axis="x", labelsize=8, colors="#475569")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#CBD5E1")

    fig.subplots_adjust(left=0.06, right=0.96, top=0.72, bottom=0.28)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, facecolor="white")
    buf.seek(0)
    return buf


def _draw_footer(pdf: FPDF, page_num: int, total_pages: int, prepared_by: str) -> None:
    pdf.set_draw_color(*_BORDER)
    pdf.set_line_width(0.25)
    pdf.line(15, 281, 195, 281)
    pdf.set_xy(15, 283)
    pdf.set_font("Helvetica", size=7.5)
    pdf.set_text_color(*_MUTED)
    pdf.cell(135, 6, text=_safe_text(f"Prepared by {prepared_by}  |  Ad Budget Audit Report"))
    pdf.cell(45, 6, text=f"Page {page_num} of {total_pages}", align="R")


def _draw_kpi_card(
    pdf: FPDF,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    value: str,
    subtext: str,
    fill_rgb: tuple[int, int, int] = _WHITE,
    value_rgb: tuple[int, int, int] = _NAVY,
) -> None:
    pdf.set_fill_color(*fill_rgb)
    pdf.set_draw_color(*_BORDER)
    pdf.set_line_width(0.3)
    pdf.rect(x, y, w, h, style="FD")

    pdf.set_xy(x + 3, y + 3.5)
    pdf.set_font("Helvetica", "B", 6.8)
    pdf.set_text_color(*_MUTED)
    pdf.cell(w - 6, 4.5, text=_safe_text(label.upper()))

    pdf.set_xy(x + 3, y + 9.5)
    pdf.set_font("Helvetica", "B", 11.2)
    pdf.set_text_color(*value_rgb)
    pdf.cell(w - 6, 6.5, text=_safe_text(value))

    pdf.set_xy(x + 3, y + 17.5)
    pdf.set_font("Helvetica", size=6.8)
    pdf.set_text_color(*_SLATE)
    pdf.cell(w - 6, 4.5, text=_safe_text(subtext))


def build_audit_pdf(
    result: dict[str, Any],
    summary: dict[str, Any] | None = None,
    *,
    brand_name: str = "Client Store",
    date_period: str = "",
    analyst_note: str = "",
    prepared_by: str = "Shibu Jaiswal",
    currency_symbol: str = "Rs.",
    channel_formatter: Callable[[str], str] | None = None,
) -> bytes:
    """Build a clean, strictly 2-page PDF budget audit report and return PDF bytes."""
    symbol = _normalize_symbol(currency_symbol)
    allocs = list(result.get("allocations", []))
    fmt_ch = channel_formatter or _default_channel_label
    labels = {a["channel"]: _safe_text(fmt_ch(a["channel"])) for a in allocs}

    num_weeks = int(result.get("num_weeks", 4))
    total_budget = float(result.get("total_budget", 0.0))
    curr_rev = float(result.get("current_projected_revenue", 0.0))
    opt_rev = float(result.get("optimal_projected_revenue", 0.0))
    lift = float(result.get("projected_revenue_lift", 0.0))
    lift_pct = float(result.get("projected_lift_pct", 0.0))
    ci_lo, ci_hi = result.get("projected_lift_ci95", [0.0, 0.0])
    prob_pos = float(result.get("prob_positive_lift", 0.0))

    period_label = _safe_text(date_period) or f"Next {num_weeks}-week plan ({date.today().strftime('%d %b %Y')})"
    brand_clean = _truncate(brand_name or "Client Store", 42)
    preparer_clean = _truncate(prepared_by or "Shibu Jaiswal", 42)

    pdf = FPDF(orientation="P", unit="mm", format="A4")
    pdf.set_auto_page_break(auto=False)
    pdf.set_margins(15, 15, 15)

    # ── PAGE 1: Executive Summary, Channel Table & Plain-English Actions ──
    pdf.add_page()

    # Header banner
    pdf.set_fill_color(*_NAVY)
    pdf.rect(0, 0, 210, 34, style="F")
    pdf.set_fill_color(*_BLUE)
    pdf.rect(0, 34, 210, 1.8, style="F")

    pdf.set_xy(15, 8)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(*_WHITE)
    pdf.cell(180, 8, text="Ad Budget Audit & Reallocation Plan")

    pdf.set_xy(15, 18.5)
    pdf.set_font("Helvetica", size=9.5)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(180, 6, text=_safe_text(f"Brand: {brand_clean}   |   Period: {period_label}"))

    pdf.set_xy(15, 24.5)
    pdf.set_font("Helvetica", size=8)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(180, 5, text=f"Planning horizon: {num_weeks} weeks   |   Generated: {date.today().strftime('%d %b %Y')}")

    # KPI Row
    pdf.set_xy(15, 42)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 6, text="Executive Summary")

    card_y = 50
    card_w = 42.0
    card_h = 25.0
    gap = 4.0
    _draw_kpi_card(
        pdf, 15, card_y, card_w, card_h,
        "Total Ad Budget",
        _fmt_money(total_budget, symbol),
        f"Across {num_weeks} weeks",
    )
    _draw_kpi_card(
        pdf, 15 + (card_w + gap), card_y, card_w, card_h,
        "Current Mix Rev.",
        _fmt_money(curr_rev, symbol),
        "Projected historical split",
    )
    _draw_kpi_card(
        pdf, 15 + 2 * (card_w + gap), card_y, card_w, card_h,
        "Optimal Mix Rev.",
        _fmt_money(opt_rev, symbol),
        "Projected recommended split",
        fill_rgb=_BLUE_SOFT,
        value_rgb=_BLUE,
    )
    _draw_kpi_card(
        pdf, 15 + 3 * (card_w + gap), card_y, card_w, card_h,
        "Est. Extra Revenue",
        _fmt_money(lift, symbol, signed=True),
        f"{lift_pct:+.2f}% vs. current mix",
        fill_rgb=_GREEN_SOFT if lift >= 0 else _WHITE,
        value_rgb=_GREEN if lift >= 0 else _RED,
    )

    # Confidence strip
    strip_y = 80
    pdf.set_fill_color(*_ROW_ALT)
    pdf.set_draw_color(*_BORDER)
    pdf.set_line_width(0.25)
    pdf.rect(15, strip_y, 180, 12, style="FD")
    pdf.set_xy(19, strip_y + 3.2)
    pdf.set_font("Helvetica", "B", 8.5)
    pdf.set_text_color(*_NAVY)
    ci_text = (
        f"95% Lift Range: [{_fmt_money(ci_lo, symbol, signed=True)}, "
        f"{_fmt_money(ci_hi, symbol, signed=True)}]     |     "
        f"Chance of Positive Lift: {prob_pos:.1%}"
    )
    pdf.cell(172, 5.5, text=_safe_text(ci_text), align="C")

    # Channel Allocation Table
    table_y = 99
    pdf.set_xy(15, table_y)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 6, text="Channel-by-Channel Budget Recommendation")

    col_widths = [42, 26, 26, 24, 18, 22, 22]  # sum = 180 mm
    headers = [
        "Channel",
        "Current Spend",
        "Recommended",
        "Shift",
        "Shift %",
        "Curr. ROAS",
        "Opt. mROAS",
    ]
    aligns = ["L", "R", "R", "R", "R", "R", "R"]

    y_cur = table_y + 8
    pdf.set_fill_color(*_NAVY)
    pdf.set_text_color(*_WHITE)
    pdf.set_font("Helvetica", "B", 7.8)
    pdf.set_xy(15, y_cur)
    for width, header, align in zip(col_widths, headers, aligns):
        pdf.cell(width, 8, text=header, border=0, align=align, fill=True)
    y_cur += 8

    row_h = 7.4 if len(allocs) <= 7 else 5.6
    row_font = 8.0 if len(allocs) <= 7 else 7.1
    total_curr = 0.0
    total_rec = 0.0

    for idx, row in enumerate(allocs):
        bg = _ROW_ALT if idx % 2 == 1 else _WHITE
        pdf.set_fill_color(*bg)
        pdf.set_draw_color(226, 232, 240)
        pdf.set_line_width(0.2)

        curr_s = float(row.get("current_spend", 0.0))
        rec_s = float(row.get("recommended_spend", 0.0))
        delta_s = float(row.get("delta_spend", 0.0))
        delta_p = float(row.get("delta_pct", 0.0))
        curr_roas = float(row.get("current_roas", 0.0))
        opt_mroas = float(row.get("recommended_marginal_roas", 0.0))
        total_curr += curr_s
        total_rec += rec_s

        vals = [
            _truncate(labels[row["channel"]], 24),
            _fmt_money(curr_s, symbol),
            _fmt_money(rec_s, symbol),
            _fmt_money(delta_s, symbol, signed=True),
            f"{delta_p:+.1f}%",
            f"{curr_roas:.2f}x",
            f"{opt_mroas:.2f}x",
        ]

        pdf.set_xy(15, y_cur)
        for col_i, (width, val, align) in enumerate(zip(col_widths, vals, aligns)):
            if col_i == 3 and delta_s >= 1.0:
                pdf.set_text_color(*_GREEN)
                pdf.set_font("Helvetica", "B", row_font)
            elif col_i == 3 and delta_s <= -1.0:
                pdf.set_text_color(*_RED)
                pdf.set_font("Helvetica", "B", row_font)
            else:
                pdf.set_text_color(*_NAVY)
                pdf.set_font("Helvetica", "B" if col_i == 0 else "", row_font)
            pdf.cell(width, row_h, text=val, border="B", align=align, fill=True)
        y_cur += row_h

    # Total row
    net_shift = total_rec - total_curr
    pdf.set_fill_color(*_BLUE_SOFT)
    pdf.set_text_color(*_NAVY)
    pdf.set_font("Helvetica", "B", row_font)
    totals = [
        "Total Budget",
        _fmt_money(total_curr, symbol),
        _fmt_money(total_rec, symbol),
        _fmt_money(net_shift, symbol, signed=True),
        "-",
        "-",
        "-",
    ]
    pdf.set_xy(15, y_cur)
    for width, val, align in zip(col_widths, totals, aligns):
        pdf.cell(width, row_h + 0.5, text=val, border="TB", align=align, fill=True)
    y_cur += row_h + 3

    pdf.set_xy(15, y_cur)
    pdf.set_font("Helvetica", "I", 7.0)
    pdf.set_text_color(*_MUTED)
    pdf.cell(
        180,
        4.5,
        text="Curr. ROAS = historical average revenue per unit spent.  Opt. mROAS = marginal return on the next unit spent.",
    )

    # Plain-English Recommended Actions
    act_y = max(y_cur + 10, 178)
    pdf.set_xy(15, act_y)
    pdf.set_font("Helvetica", "B", 10.5)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 6, text="Top 3 Action Steps")

    box_y = act_y + 8
    box_h = 49
    pdf.set_fill_color(*_ROW_ALT)
    pdf.set_draw_color(*_BORDER)
    pdf.rect(15, box_y, 180, box_h, style="FD")

    bullet_y = box_y + 4.5
    actions = _build_actions(result, labels, symbol)
    for idx, (title, body) in enumerate(actions, start=1):
        pdf.set_xy(20, bullet_y)
        pdf.set_font("Helvetica", "B", 8.6)
        pdf.set_text_color(*_BLUE)
        pdf.cell(170, 4.5, text=_safe_text(f"{idx}. {title}"))
        pdf.set_xy(24, bullet_y + 4.6)
        pdf.set_font("Helvetica", size=8.2)
        pdf.set_text_color(*_SLATE)
        pdf.multi_cell(
            166,
            4.2,
            text=_safe_text(body),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        bullet_y += 15.0

    # Optional Analyst Note
    note_clean = _safe_text(analyst_note)
    if note_clean:
        note_y = min(box_y + box_h + 7, 241)
        pdf.set_fill_color(*_WHITE)
        pdf.set_draw_color(*_BLUE)
        pdf.set_line_width(0.6)
        pdf.line(15, note_y, 15, note_y + 24)
        pdf.set_xy(20, note_y + 1)
        pdf.set_font("Helvetica", "B", 8.3)
        pdf.set_text_color(*_NAVY)
        pdf.cell(170, 4.5, text="Analyst Note")
        pdf.set_xy(20, note_y + 6)
        pdf.set_font("Helvetica", size=8.1)
        pdf.set_text_color(*_SLATE)
        pdf.multi_cell(
            170,
            4.2,
            text=_truncate(note_clean, 420),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )

    _draw_footer(pdf, 1, 2, preparer_clean)

    # ── PAGE 2: Visual Breakdown, Next Steps & Reliability Note ──
    pdf.add_page()

    pdf.set_fill_color(*_NAVY)
    pdf.rect(0, 0, 210, 20, style="F")
    pdf.set_fill_color(*_BLUE)
    pdf.rect(0, 20, 210, 1.5, style="F")
    pdf.set_xy(15, 6)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(*_WHITE)
    pdf.cell(125, 7, text=_safe_text(f"{brand_clean} - Visual Comparison & Next Steps"))
    pdf.set_xy(145, 7)
    pdf.set_font("Helvetica", size=8.2)
    pdf.set_text_color(203, 213, 225)
    pdf.cell(50, 6, text=_safe_text(f"{num_weeks}-Week Plan"), align="R")

    # Chart 1: Current vs Recommended Spend
    pdf.set_xy(15, 27)
    pdf.set_font("Helvetica", "B", 10.2)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 5.5, text=f"Current vs. Recommended Spend ({num_weeks} Weeks)")

    spend_png = _render_spend_chart(allocs, labels, symbol)
    pdf.image(spend_png, x=15, y=34, w=180)  # height ~77.9 mm (ends ~112)

    # Chart 2: Projected Extra Revenue 95% Range
    pdf.set_xy(15, 118)
    pdf.set_font("Helvetica", "B", 10.2)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 5.5, text="Projected Extra Revenue - 95% Uncertainty Range")

    ci_png = _render_lift_ci_chart(lift, ci_lo, ci_hi, symbol)
    pdf.image(ci_png, x=15, y=125, w=180)  # height ~40.6 mm (ends ~166)

    # 30-Day Rollout Plan
    plan_y = 176
    pdf.set_xy(15, plan_y)
    pdf.set_font("Helvetica", "B", 10.2)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 5.5, text="Recommended 30-Day Rollout")

    pdf.set_fill_color(*_BLUE_SOFT)
    pdf.set_draw_color(191, 219, 254)
    pdf.set_line_width(0.25)
    pdf.rect(15, plan_y + 7.5, 180, 34, style="FD")

    steps = [
        ("Week 1:", "Apply the budget shifts gradually (avoid pausing campaigns abruptly so ad platforms keep learning)."),
        ("Weeks 2-3:", "Track weekly blended revenue, orders, and cost per purchase alongside ad creative fatigue."),
        ("Day 30:", "Export updated weekly spend and sales CSVs to re-run this audit and confirm actual lift."),
    ]
    sy = plan_y + 11.5
    for lead, desc in steps:
        pdf.set_xy(20, sy)
        pdf.set_font("Helvetica", "B", 8.4)
        pdf.set_text_color(*_BLUE)
        pdf.cell(22, 5, text=lead)
        pdf.set_xy(42, sy)
        pdf.set_font("Helvetica", size=8.2)
        pdf.set_text_color(*_NAVY)
        pdf.multi_cell(
            148,
            4.5,
            text=_safe_text(desc),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        sy += 9.5

    # Data & Reliability Disclaimer
    rel_y = 226
    pdf.set_xy(15, rel_y)
    pdf.set_font("Helvetica", "B", 9.6)
    pdf.set_text_color(*_NAVY)
    pdf.cell(180, 5, text="Model Notes & Important Disclaimer")

    pdf.set_fill_color(*_ROW_ALT)
    pdf.set_draw_color(*_BORDER)
    pdf.rect(15, rel_y + 6.5, 180, 38, style="FD")

    holdout_line = _extract_holdout_note(summary)
    note_y = rel_y + 10.5
    if holdout_line:
        pdf.set_xy(20, note_y)
        pdf.set_font("Helvetica", "B", 7.8)
        pdf.set_text_color(*_SLATE)
        pdf.cell(170, 4.5, text=_safe_text(holdout_line))
        note_y += 6.5

    disclaimer = (
        "These figures are modeled estimates generated by Bayesian Marketing Mix Modeling using your "
        "past weekly ad spend and revenue data. Because future market conditions, seasonality, pricing, "
        "promotions, and ad creatives can change, actual results may differ from the projected range. "
        "Treat this report as a decision guide for controlled budget testing rather than a guarantee of future revenue."
    )
    pdf.set_xy(20, note_y)
    pdf.set_font("Helvetica", size=8.0)
    pdf.set_text_color(*_SLATE)
    pdf.multi_cell(
        170,
        4.4,
        text=_safe_text(disclaimer),
        new_x=XPos.LMARGIN,
        new_y=YPos.NEXT,
    )

    _draw_footer(pdf, 2, 2, preparer_clean)

    return bytes(pdf.output())