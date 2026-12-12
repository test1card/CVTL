"""M6 — Self-Contained HTML & Markdown Benchmark Report Generator for OED2.

Generates:
- `report.html`: crisp, zero-external-dependency HTML with inline SVG charts:
    1. Speed–Accuracy Pareto frontier (`B0` vs `B1` vs `B2` vs `B2_preopt` vs `B3` + ablations),
    2. Accuracy & empirical 90% coverage bar chart and split table (`dev`, `held_out`, `stress`),
    3. Two-track comparison tables (Shared M2 Estimator Track vs Native Estimator Track),
    4. Paired speedup ratios `T(B3)/T(Bi)` & equal-time error ratios `RMSE_eq(B3)/RMSE_eq(Bi)`
       with bootstrap CIs and explicit censored/infeasible accounting,
    5. Ablation table isolating load program vs M2 estimator vs adaptive windowing,
    6. Dedicated "Prior vs Posterior: Physical Assembly Parameters & Identifiability" section
       (Prior mean ± SD, Posterior mean ± SD, compression ratio `σ_post/σ_prior`,
       `Q2` sensitivity by parameter, top posterior correlations, and explicit
       unidentifiable / prior-dominated parameter list with graceful fallback),
    7. 5 Hz real-time latency (`p50/p95/p99/max` ms), replanning period (`decision_period_s`
       vs `dt_control_s`), and energy ledger residual (µW) table,
    8. Honest "Negative Findings & Failure Boundaries" section.
- `report.md`: structured Markdown companion report with identical tables and findings.

CLI:
    python -m formal.adaptive_oed.report --input <dir>
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path
from typing import Any

METHOD_COLORS: dict[str, str] = {
    "B0_stationary": "#64748b",
    "B0_stationary_with_m2_bayes": "#475569",
    "B1_free": "#d97706",
    "B1_free_with_m2_bayes": "#b45309",
    "B2_cvtl": "#2563eb",
    "B2_cvtl_with_m2_bayes": "#1d4ed8",
    "Snodgrass_deriv": "#db2777",
    "Snodgrass_deriv_with_m2_bayes": "#be185d",
    "B2_preopt": "#7c3aed",
    "B3_frozen": "#0891b2",
    "B3_oed2": "#059669",
    "B3_oed2_fixed_window": "#0d9488",
    "fixed_assembly_prior": "#ea580c",
    "joint_assembly_fixed_prog": "#4f46e5",
    "joint_assembly_adaptive_oed2": "#059669",
    "oracle_known_assembly": "#0284c7",
}

METHOD_ORDER: tuple[str, ...] = (
    "B0_stationary",
    "B1_free",
    "B2_cvtl",
    "Snodgrass_deriv",
    "B0_stationary_with_m2_bayes",
    "B1_free_with_m2_bayes",
    "B2_cvtl_with_m2_bayes",
    "Snodgrass_deriv_with_m2_bayes",
    "B2_preopt",
    "B3_frozen",
    "fixed_assembly_prior",
    "joint_assembly_fixed_prog",
    "B3_oed2_fixed_window",
    "B3_oed2",
    "joint_assembly_adaptive_oed2",
    "oracle_known_assembly",
)


def _method_sort_key(method: str) -> tuple[int, str]:
    try:
        return (METHOD_ORDER.index(method), method)
    except ValueError:
        return (len(METHOD_ORDER), method)


def _color_for(method: str) -> str:
    return METHOD_COLORS.get(method, "#334155")


def _fmt_num(val: Any, digits: int = 3, suffix: str = "") -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return html.escape(str(val))
    if not math.isfinite(f):
        return "—"
    return f"{f:.{digits}f}{suffix}"


def _fmt_pct(val: Any, digits: int = 1) -> str:
    if val is None:
        return "—"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    return f"{100.0 * f:.{digits}f}%"


def _fmt_range_k(rng: Any) -> str:
    if isinstance(rng, (list, tuple)) and len(rng) == 2 and rng[0] is not None and rng[1] is not None:
        return f"[{float(rng[0]):.1f}, {float(rng[1]):.1f}] K"
    return "none"


def _fmt_ci(ratio: Any, ci_lo: Any, ci_hi: Any, status: str) -> str:
    if ratio is None or not math.isfinite(float(ratio)):
        return html.escape(status)
    base = f"{float(ratio):.3f}"
    if ci_lo is not None and ci_hi is not None and math.isfinite(float(ci_lo)) and math.isfinite(float(ci_hi)):
        return f"{base} [{float(ci_lo):.3f}, {float(ci_hi):.3f}]"
    return f"{base} ({html.escape(status)})"


def _render_pareto_svg(pareto_data: dict[str, Any]) -> str:
    """Render inline SVG Speed–Accuracy Pareto frontier across methods and target_sd_w levels."""
    points: list[dict[str, Any]] = []
    for entry in pareto_data.get("by_target_sd", []):
        t_sd = entry.get("target_sd_w")
        for m_row in entry.get("methods", []):
            mt = m_row.get("mean_time_s")
            mr = m_row.get("mean_rmse_q2_w")
            if mt is None or mr is None:
                continue
            if not (math.isfinite(float(mt)) and math.isfinite(float(mr))):
                continue
            points.append(
                {
                    "method": str(m_row["method"]),
                    "target_sd_w": float(t_sd) if t_sd is not None else 0.0,
                    "time_hr": float(mt) / 3600.0,
                    "rmse_w": float(mr),
                    "success_rate": float(m_row.get("success_rate", 0.0)),
                    "on_frontier": bool(m_row.get("on_pareto_frontier", False)),
                }
            )

    w, h = 760, 390
    ml, mr_pad, mt_pad, mb = 72, 185, 36, 56
    pw = w - ml - mr_pad
    ph = h - mt_pad - mb

    if not points:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" '
            f'role="img" aria-label="Speed-Accuracy Pareto Frontier">'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" stroke="#e2e8f0"/>'
            f'<text x="{w // 2}" y="{h // 2}" text-anchor="middle" fill="#64748b" font-size="14">'
            f"No finite Pareto points available</text></svg>"
        )

    x_vals = [p["time_hr"] for p in points]
    y_vals = [p["rmse_w"] for p in points]
    x_min = 0.0
    x_max = max(max(x_vals) * 1.12, 0.25)
    y_min = 0.0
    y_max = max(max(y_vals) * 1.15, 0.25)

    def sx(x: float) -> float:
        return ml + (x - x_min) / max(x_max - x_min, 1e-9) * pw

    def sy(y: float) -> float:
        return mt_pad + ph - (y - y_min) / max(y_max - y_min, 1e-9) * ph

    parts: list[str] = [
        (
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" '
            f'role="img" aria-label="Speed-Accuracy Pareto Frontier">'
        ),
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        (
            f'<text x="{ml + pw / 2:.1f}" y="22" text-anchor="middle" font-size="14" '
            f'font-weight="600" fill="#0f172a">Speed–Accuracy Tradeoff &amp; Pareto Frontier (All Scenarios)</text>'
        ),
    ]

    # Grid lines & ticks
    for i in range(6):
        frac = i / 5.0
        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        parts.append(
            f'<line x1="{xp:.1f}" y1="{mt_pad}" x2="{xp:.1f}" y2="{mt_pad + ph}" '
            f'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xp:.1f}" y="{mt_pad + ph + 18}" text-anchor="middle" '
            f'font-size="11" fill="#475569">{xv:.2f}</text>'
        )
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        parts.append(
            f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml + pw}" y2="{yp:.1f}" '
            f'stroke="#f1f5f9" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{yp + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#475569">{yv:.2f}</text>'
        )

    # Axes
    parts.append(
        f'<line x1="{ml}" y1="{mt_pad + ph}" x2="{ml + pw}" y2="{mt_pad + ph}" '
        f'stroke="#334155" stroke-width="1.4"/>'
    )
    parts.append(
        f'<line x1="{ml}" y1="{mt_pad}" x2="{ml}" y2="{mt_pad + ph}" '
        f'stroke="#334155" stroke-width="1.4"/>'
    )
    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 14}" text-anchor="middle" '
        f'font-size="12" fill="#1e293b">Mean Total Experiment Time (hours)</text>'
    )
    parts.append(
        f'<text x="18" y="{mt_pad + ph / 2:.1f}" text-anchor="middle" font-size="12" '
        f'fill="#1e293b" transform="rotate(-90 18 {mt_pad + ph / 2:.1f})">Mean Q2 RMSE (W)</text>'
    )

    # Non-dominated Pareto frontier polyline (sorted by time_hr)
    front_pts = sorted((p for p in points if p["on_frontier"]), key=lambda p: (p["time_hr"], p["rmse_w"]))
    if len(front_pts) >= 2:
        poly = " ".join(f"{sx(p['time_hr']):.1f},{sy(p['rmse_w']):.1f}" for p in front_pts)
        parts.append(
            f'<polyline points="{poly}" fill="none" stroke="#0f172a" '
            f'stroke-width="1.8" stroke-dasharray="5,4" opacity="0.75"/>'
        )

    # Draw per-method polylines across target_sd_w and scatter dots
    methods_present = sorted({p["method"] for p in points}, key=_method_sort_key)
    for m in methods_present:
        m_pts = sorted((p for p in points if p["method"] == m), key=lambda p: p["time_hr"])
        color = _color_for(m)
        if len(m_pts) >= 2:
            m_poly = " ".join(f"{sx(p['time_hr']):.1f},{sy(p['rmse_w']):.1f}" for p in m_pts)
            parts.append(
                f'<polyline points="{m_poly}" fill="none" stroke="{color}" '
                f'stroke-width="1.5" opacity="0.55"/>'
            )
        for p in m_pts:
            cx, cy = sx(p["time_hr"]), sy(p["rmse_w"])
            r = 6.5 if p["on_frontier"] else 5.0
            stroke = "#0f172a" if p["on_frontier"] else "#ffffff"
            sw = "1.8" if p["on_frontier"] else "1.2"
            title = (
                f"{m} | target_sd={p['target_sd_w']:.2f}W | "
                f"time={p['time_hr']:.2f}h | rmse={p['rmse_w']:.3f}W | "
                f"succ={100.0 * p['success_rate']:.0f}%"
            )
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{color}" '
                f'stroke="{stroke}" stroke-width="{sw}"><title>{html.escape(title)}</title></circle>'
            )

    # Legend on the right margin
    lx = ml + pw + 14
    ly = mt_pad + 12
    parts.append(
        f'<text x="{lx}" y="{ly}" font-size="11" font-weight="600" fill="#0f172a">Methods</text>'
    )
    for idx, m in enumerate(methods_present):
        y_row = ly + 18 + idx * 19
        color = _color_for(m)
        parts.append(f'<circle cx="{lx + 6}" cy="{y_row - 4}" r="4.5" fill="{color}"/>')
        parts.append(
            f'<text x="{lx + 16}" y="{y_row}" font-size="10.5" fill="#1e293b">{html.escape(m)}</text>'
        )
    y_note = ly + 26 + len(methods_present) * 19
    parts.append(
        f'<line x1="{lx}" y1="{y_note - 4}" x2="{lx + 14}" y2="{y_note - 4}" '
        f'stroke="#0f172a" stroke-width="1.8" stroke-dasharray="4,3"/>'
    )
    parts.append(
        f'<text x="{lx + 18}" y="{y_note}" font-size="10" fill="#475569">Pareto front</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _render_coverage_svg(summary_data: dict[str, Any]) -> str:
    """Render inline SVG grouped bar chart of empirical 90% coverage across dev/held_out/stress."""
    by_split = summary_data.get("by_split_and_method", {})
    splits = [s for s in ("dev", "held_out", "stress") if by_split.get(s)]
    w, h = 760, 340
    ml, mr_pad, mt_pad, mb = 60, 185, 36, 52
    pw = w - ml - mr_pad
    ph = h - mt_pad - mb

    if not splits:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" '
            f'role="img" aria-label="Empirical 90% Coverage by Split">'
            f'<rect x="0" y="0" width="{w}" height="{h}" fill="#ffffff" stroke="#e2e8f0"/>'
            f'<text x="{w // 2}" y="{h // 2}" text-anchor="middle" fill="#64748b" font-size="14">'
            f"No split coverage data available</text></svg>"
        )

    methods = sorted(
        {m for sp in splits for m in by_split[sp]},
        key=_method_sort_key,
    )
    parts: list[str] = [
        (
            f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px" '
            f'role="img" aria-label="Empirical 90% Pointwise Coverage by Split">'
        ),
        f'<rect x="0" y="0" width="{w}" height="{h}" rx="8" fill="#ffffff" stroke="#e2e8f0"/>',
        (
            f'<text x="{ml + pw / 2:.1f}" y="22" text-anchor="middle" font-size="14" '
            f'font-weight="600" fill="#0f172a">Empirical 90% Pointwise Coverage Across Splits</text>'
        ),
    ]

    def sy(val: float) -> float:
        return mt_pad + ph - max(0.0, min(1.0, val)) * ph

    for pct in (0.0, 0.25, 0.50, 0.70, 0.90, 1.0):
        yp = sy(pct)
        stroke = "#cbd5e1"
        dash = ""
        sw = "1"
        if abs(pct - 0.90) < 1e-6:
            stroke = "#059669"
            dash = ' stroke-dasharray="5,4"'
            sw = "1.5"
        elif abs(pct - 0.70) < 1e-6:
            stroke = "#dc2626"
            dash = ' stroke-dasharray="4,4"'
            sw = "1.3"
        parts.append(
            f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml + pw}" y2="{yp:.1f}" '
            f'stroke="{stroke}" stroke-width="{sw}"{dash}/>'
        )
        parts.append(
            f'<text x="{ml - 8}" y="{yp + 4:.1f}" text-anchor="end" font-size="10.5" '
            f'fill="#475569">{round(pct * 100)}%</text>'
        )

    parts.append(
        f'<line x1="{ml}" y1="{mt_pad + ph}" x2="{ml + pw}" y2="{mt_pad + ph}" '
        f'stroke="#334155" stroke-width="1.3"/>'
    )
    parts.append(
        f'<line x1="{ml}" y1="{mt_pad}" x2="{ml}" y2="{mt_pad + ph}" '
        f'stroke="#334155" stroke-width="1.3"/>'
    )

    n_splits = len(splits)
    n_methods = max(len(methods), 1)
    group_w = pw / float(n_splits)
    inner_w = group_w * 0.78
    bar_w = max(6.0, inner_w / float(n_methods) - 2.0)

    for s_idx, sp in enumerate(splits):
        gx0 = ml + s_idx * group_w + (group_w - inner_w) * 0.5
        for m_idx, m in enumerate(methods):
            row = by_split[sp].get(m)
            if not row:
                continue
            cov = float(row.get("mean_coverage_90", 0.0) or 0.0)
            bx = gx0 + m_idx * (inner_w / float(n_methods))
            by = sy(cov)
            bh = (mt_pad + ph) - by
            color = _color_for(m)
            tip = f"{sp} | {m} | cov90={100.0 * cov:.1f}% | rmse={_fmt_num(row.get('mean_rmse_q2_w'))}W"
            parts.append(
                f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{max(bh, 1.0):.1f}" '
                f'fill="{color}" rx="2"><title>{html.escape(tip)}</title></rect>'
            )
        cx = ml + (s_idx + 0.5) * group_w
        parts.append(
            f'<text x="{cx:.1f}" y="{mt_pad + ph + 20}" text-anchor="middle" '
            f'font-size="12" font-weight="600" fill="#1e293b">{html.escape(sp)}</text>'
        )

    lx = ml + pw + 14
    ly = mt_pad + 12
    parts.append(
        f'<text x="{lx}" y="{ly}" font-size="11" font-weight="600" fill="#0f172a">Methods</text>'
    )
    for idx, m in enumerate(methods):
        y_row = ly + 18 + idx * 18
        parts.append(
            f'<rect x="{lx}" y="{y_row - 9}" width="10" height="10" rx="2" fill="{_color_for(m)}"/>'
        )
        parts.append(
            f'<text x="{lx + 15}" y="{y_row}" font-size="10.2" fill="#1e293b">{html.escape(m)}</text>'
        )
    y_ref = ly + 26 + len(methods) * 18
    parts.append(
        f'<text x="{lx}" y="{y_ref}" font-size="9.5" fill="#059669">— — 90% nominal</text>'
    )
    parts.append(
        f'<text x="{lx}" y="{y_ref + 14}" font-size="9.5" fill="#dc2626">— — 70% false-conf gate</text>'
    )
    parts.append("</svg>")
    return "\n".join(parts)


def _html_table(headers: list[str], rows: list[list[str]], empty_msg: str = "No records.") -> str:
    if not rows:
        return f'<p class="muted">{html.escape(empty_msg)}</p>'
    thead = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tbody_rows: list[str] = []
    for r in rows:
        tds = "".join(f"<td>{cell}</td>" for cell in r)
        tbody_rows.append(f"<tr>{tds}</tr>")
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + thead
        + "</tr></thead><tbody>"
        + "".join(tbody_rows)
        + "</tbody></table></div>"
    )


def _md_table(headers: list[str], rows: list[list[str]], empty_msg: str = "_No records._") -> str:
    if not rows:
        return empty_msg
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(c).replace("|", "\\|") for c in r) + " |")
    return "\n".join(lines)


def _build_track_rows(track_entries: list[dict[str, Any]], *, escape_html: bool) -> list[list[str]]:
    out: list[list[str]] = []
    for row in track_entries:
        raw_label = str(row.get("addendum_label") or row["method"])
        m_name = html.escape(raw_label) if escape_html else raw_label
        dep_rms_w = row.get("mean_physical_regime_departure_rms_w")
        dep_rms_mw = (1000.0 * float(dep_rms_w)) if dep_rms_w is not None else None
        out.append(
            [
                m_name,
                _fmt_num(row.get("target_sd_w"), 2, " W"),
                str(row.get("n_scenarios", 0)),
                f"{row.get('n_succeeded', 0)}/{row.get('n_scenarios', 0)} ({_fmt_pct(row.get('success_rate'))})",
                f"{row.get('n_external_certified', 0)}/{row.get('n_scenarios', 0)}",
                _fmt_num(row.get("median_time_s"), 1, " s"),
                _fmt_num(row.get("restricted_mean_time_s"), 1, " s"),
                _fmt_pct(row.get("strictly_continuous_positive_rate")),
                _fmt_pct(row.get("protocol_adherence_rate")),
                _fmt_num(row.get("mean_rmse_q2_w"), 3),
                _fmt_num(row.get("mean_rmse_vs_path_q2_w"), 3),
                _fmt_num(dep_rms_mw, 2),
                _fmt_num(row.get("mean_mae_q2_w"), 3),
                _fmt_num(row.get("max_err_q2_w"), 3),
                _fmt_num(row.get("mean_bias_q2_w"), 3),
                _fmt_num(row.get("mean_sd_q2_w"), 3),
                _fmt_pct(row.get("mean_coverage_90")),
                _fmt_pct(row.get("simultaneous_coverage_90_rate")),
                str(row.get("n_false_confidence", 0)),
                _fmt_num(row.get("median_min_t2_k"), 2, " K"),
                _fmt_num(row.get("median_t_min_initial_k"), 3, " K"),
                _fmt_range_k(row.get("q2_recovered_range_k")),
                _fmt_pct(row.get("mean_domain_coverage_frac")),
            ]
        )
    return out


def render_html_report(
    *,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    pareto: dict[str, Any],
) -> str:
    """Build self-contained HTML benchmark report with inline SVG charts and all M6 sections."""
    pareto_svg = _render_pareto_svg(pareto)
    coverage_svg = _render_coverage_svg(summary)

    track_headers = [
        "Method",
        "Target SD",
        "N",
        "Succeeded",
        "Ext. Cert.",
        "Med. Time",
        "RMTC",
        "Cont. Heat+",
        "Protocol Adherence",
        "RMSE vs Ref (W)",
        "RMSE vs Path (W)",
        "Physical Departure [mW]",
        "MAE (W)",
        "Max Err (W)",
        "Bias (W)",
        "Mean SD (W)",
        "90% Cov",
        "Simul 90%",
        "False Conf",
        "Min T2 Reached",
        "T_min_initial [K]",
        "Q2 Recovered Range",
        "Cont. Domain Cov",
    ]
    shared_m2_rows = _build_track_rows(
        summary.get("tracks", {}).get("shared_m2_estimator", []),
        escape_html=True,
    )
    native_rows = _build_track_rows(
        summary.get("tracks", {}).get("native_estimator", []),
        escape_html=True,
    )
    addendum_rows = _build_track_rows(
        summary.get("tracks", {}).get("joint_assembly_addendum", []),
        escape_html=True,
    )

    # Split breakdown table
    split_headers = [
        "Split",
        "Method",
        "N",
        "Succeeded",
        "Med. Time (s)",
        "RMSE (W)",
        "MAE (W)",
        "Max Err (W)",
        "Bias (W)",
        "68% Cov",
        "90% Cov",
        "Simul 90%",
        "False Conf",
        "Min T2 (K)",
        "Q2 Recovered Range",
        "Temp Res (K)",
    ]
    split_rows: list[list[str]] = []
    by_split = summary.get("by_split_and_method", {})
    for sp in ("dev", "held_out", "stress"):
        sp_map = by_split.get(sp, {})
        for m in sorted(sp_map.keys(), key=_method_sort_key):
            r = sp_map[m]
            split_rows.append(
                [
                    html.escape(sp),
                    html.escape(m),
                    str(r.get("n_scenarios", 0)),
                    f"{r.get('n_succeeded', 0)}/{r.get('n_scenarios', 0)} ({_fmt_pct(r.get('success_rate'))})",
                    _fmt_num(r.get("median_time_s"), 1),
                    _fmt_num(r.get("mean_rmse_q2_w"), 3),
                    _fmt_num(r.get("mean_mae_q2_w"), 3),
                    _fmt_num(r.get("max_err_q2_w"), 3),
                    _fmt_num(r.get("mean_bias_q2_w"), 3),
                    _fmt_pct(r.get("mean_coverage_68")),
                    _fmt_pct(r.get("mean_coverage_90")),
                    _fmt_pct(r.get("simultaneous_coverage_90_rate")),
                    str(r.get("n_false_confidence", 0)),
                    _fmt_num(r.get("median_min_t2_k"), 2),
                    _fmt_range_k(r.get("q2_recovered_range_k")),
                    _fmt_num(r.get("mean_temp_resolution_k"), 2),
                ]
            )

    # Paired speedup & equal-time error ratios table
    paired_headers = [
        "Target SD",
        "Comparison (B3 vs Bi)",
        "Pairs (N)",
        "Both Succ.",
        "Bi Censored/Infeas.",
        "B3 Censored/Infeas.",
        "T(B3)/T(Bi) Certified [95% CI]",
        "T(B3)/T(Bi) All Runs [95% CI]",
        "RMSE_eq(B3)/RMSE_eq(Bi) [95% CI]",
        "Status",
    ]
    paired_rows: list[list[str]] = []
    for p in pareto.get("paired_comparisons", []):
        paired_rows.append(
            [
                _fmt_num(p.get("target_sd_w"), 2, " W"),
                f"B3_oed2 vs {html.escape(str(p.get('baseline_method', '')))}",
                str(p.get("n_pairs", 0)),
                str(p.get("n_both_succeeded", 0)),
                str(p.get("n_bi_censored_or_infeasible", 0)),
                str(p.get("n_b3_censored_or_infeasible", 0)),
                _fmt_ci(
                    p.get("certified_time_ratio_median"),
                    p.get("certified_time_ratio_ci95_low"),
                    p.get("certified_time_ratio_ci95_high"),
                    str(p.get("certified_status", "censored")),
                ),
                _fmt_ci(
                    p.get("all_runs_time_ratio_median"),
                    p.get("all_runs_time_ratio_ci95_low"),
                    p.get("all_runs_time_ratio_ci95_high"),
                    "ok",
                ),
                _fmt_ci(
                    p.get("equal_time_rmse_ratio_median"),
                    p.get("equal_time_rmse_ratio_ci95_low"),
                    p.get("equal_time_rmse_ratio_ci95_high"),
                    str(p.get("equal_time_status", "n/a")),
                ),
                html.escape(str(p.get("certified_status", "censored"))),
            ]
        )

    # Ablation table
    ablation_headers = [
        "Method / Ablation",
        "Track / Role",
        "N",
        "Success Rate",
        "Med. Time (s)",
        "Mean RMSE (W)",
        "90% Cov",
        "False Conf",
        "Cont. Domain Cov",
    ]
    ablation_rows: list[list[str]] = []
    for row in summary.get("ablations", []):
        ablation_rows.append(
            [
                html.escape(str(row.get("method", ""))),
                html.escape(str(row.get("role", ""))),
                str(row.get("n_scenarios", 0)),
                _fmt_pct(row.get("success_rate")),
                _fmt_num(row.get("median_time_s"), 1),
                _fmt_num(row.get("mean_rmse_q2_w"), 3),
                _fmt_pct(row.get("mean_coverage_90")),
                str(row.get("n_false_confidence", 0)),
                _fmt_pct(row.get("mean_domain_coverage_frac")),
            ]
        )

    # Prior vs Posterior: Physical Assembly Parameters & Identifiability
    asm = summary.get("prior_vs_posterior_assembly", {}) or {}
    asm_headers = [
        "Parameter",
        "Prior (mean ± SD)",
        "Posterior (mean ± SD)",
        "Compression (σ_post / σ_prior)",
        "Q2 Sensitivity (W / prior SD)",
        "Identifiability Status",
    ]
    asm_rows: list[list[str]] = []
    for pr in asm.get("parameters", []):
        prior_str = (
            f"{_fmt_num(pr.get('prior_mean'), 4)} ± {_fmt_num(pr.get('prior_sd'), 4)}"
            if pr.get("prior_mean") is not None
            else "— (not tracked)"
        )
        post_str = (
            f"{_fmt_num(pr.get('post_mean'), 4)} ± {_fmt_num(pr.get('post_sd'), 4)}"
            if pr.get("post_mean") is not None
            else "—"
        )
        status_str = "Prior-dominated / Unidentifiable" if pr.get("unidentifiable") else "Data-informed"
        asm_rows.append(
            [
                html.escape(str(pr.get("name", ""))),
                html.escape(prior_str),
                html.escape(post_str),
                _fmt_num(pr.get("sd_ratio"), 3),
                _fmt_num(pr.get("q2_sensitivity_w_per_sd"), 4),
                html.escape(status_str),
            ]
        )

    corr_headers = ["Parameter A", "Parameter B", "Posterior Correlation (r)"]
    corr_rows: list[list[str]] = [
        [
            html.escape(str(c.get("param_a", ""))),
            html.escape(str(c.get("param_b", ""))),
            _fmt_num(c.get("corr"), 3),
        ]
        for c in asm.get("param_corr_top", [])
    ]
    schur_headers = ["Parameter Group", "Schur Conditional Q2 SD Gain (mW)"]
    schur_map = asm.get("q2_conditional_sd_gain_by_group_mw", {}) or {}
    schur_rows: list[list[str]] = [
        [html.escape(str(g)), _fmt_num(val, 2, " mW")]
        for g, val in sorted(schur_map.items(), key=lambda kv: -(float(kv[1]) if kv[1] is not None else -1.0))
    ]
    schur_note = html.escape(
        str(
            asm.get(
                "schur_gain_non_additive_note",
                "Schur conditional SD gains overlap across correlated parameter groups and are NOT additive.",
            )
        )
    )
    gauge = summary.get("gauge_counterexample", {}) or {}
    gauge_headers = [
        "Wait Regime",
        "Horizon (s)",
        "Windows",
        "Net N RMSE Twin A / B (W)",
        "Net N Mean SD (W)",
        "Q2 RMSE Twin A (W)",
        "Q2 RMSE Twin B (Shifted) (W)",
        "Q2 Mean SD (W)",
        "B0 Post SD (W)",
        "Twin B Q2 Certified?",
    ]
    gauge_rows: list[list[str]] = []
    for label, key in (("Short wait", "short_wait"), ("Long wait (3x)", "long_wait")):
        g = gauge.get(key)
        if isinstance(g, dict):
            gauge_rows.append(
                [
                    html.escape(label),
                    _fmt_num(g.get("horizon_s"), 0),
                    str(g.get("n_windows", 0)),
                    f"{_fmt_num(g.get('net_rmse_twin_a_w'), 4)} / {_fmt_num(g.get('net_rmse_twin_b_w'), 4)}",
                    _fmt_num(g.get("net_mean_sd_w"), 4),
                    _fmt_num(g.get("q2_rmse_twin_a_w"), 4),
                    _fmt_num(g.get("q2_rmse_twin_b_w"), 4),
                    _fmt_num(g.get("q2_mean_sd_w"), 4),
                    _fmt_num(g.get("b0_post_sd_w"), 4),
                    "YES" if g.get("q2_certified_twin_b_at_target") else "NO",
                ]
            )
    gauge_conclusion = html.escape(str(gauge.get("conclusion", "")))
    unident_list = asm.get("unidentifiable_params", [])
    unident_html = (
        "<ul>"
        + "".join(f"<li><code>{html.escape(str(p))}</code></li>" for p in unident_list)
        + "</ul>"
        if unident_list
        else '<p class="muted">None flagged (or native estimator did not report assembly parameter identifiability).</p>'
    )
    asm_source_note = html.escape(str(asm.get("source_note", "Aggregated from final BeliefSnapshot.")))

    # Achievability Map by Temperature Band (Astra Consultation #3)
    amap = summary.get("achievability_map", {}) or {}
    ach_headers = [
        "Temp Band",
        "Knots",
        "Mean SD (mW)",
        "Max SD (mW)",
        "Rel SD (%)",
        "RMSE (mW)",
        "Visited",
        "Local Res (K)",
        "Gain 0.25% LB (mW)",
        "Gain 0.50% LB (mW)",
        "Gain 1.00% LB (mW)",
    ]
    ach_rows: list[list[str]] = []
    for b in amap.get("bands", []):
        gb = b.get("watt_ref_gain_sd_bounds_mw") or {}
        ach_rows.append(
            [
                html.escape(str(b.get("band", ""))),
                str(b.get("n_knots", 0)),
                _fmt_num(b.get("mean_sd_mw"), 1),
                _fmt_num(b.get("max_sd_mw"), 1),
                _fmt_num(b.get("rel_sd_pct"), 2, "%"),
                _fmt_num(b.get("rmse_mw"), 1),
                _fmt_pct(b.get("visited_knot_frac")),
                _fmt_num(b.get("local_temp_resolution_k"), 2),
                _fmt_num(gb.get("gain_0.25pct_mw"), 1),
                _fmt_num(gb.get("gain_0.50pct_mw"), 1),
                _fmt_num(gb.get("gain_1.00pct_mw"), 1),
            ]
        )
    ach_source = html.escape(
        f"Source: {amap.get('source_method', 'n/a')} (median across {amap.get('n_runs', 0)} runs)."
    )

    # 5 Hz Latency & Cadence table
    lat_headers = [
        "Method",
        "Control Tick dt (s)",
        "Replan Period (s)",
        "p50 (ms)",
        "p95 (ms)",
        "p99 (ms)",
        "Max (ms)",
        "Deadline Misses (>200 ms)",
        "Fallbacks",
        "Real-Time Factor",
        "Max Energy Residual (µW)",
    ]
    lat_rows: list[list[str]] = []
    for row in summary.get("latency", []):
        replan = row.get("decision_period_s")
        replan_str = f"{float(replan):.2f} s" if replan is not None else "open-loop / N/A"
        lat_rows.append(
            [
                html.escape(str(row.get("method", ""))),
                _fmt_num(row.get("dt_control_s", 0.2), 2),
                html.escape(replan_str),
                _fmt_num(row.get("tick_latency_p50_ms"), 3),
                _fmt_num(row.get("tick_latency_p95_ms"), 3),
                _fmt_num(row.get("tick_latency_p99_ms"), 3),
                _fmt_num(row.get("tick_latency_max_ms"), 3),
                str(row.get("total_deadline_misses", 0)),
                str(row.get("total_fallbacks", 0)),
                _fmt_num(row.get("mean_real_time_factor"), 1, "x"),
                _fmt_num(row.get("max_energy_ledger_uW"), 4),
            ]
        )

    # Negative Findings & Failure Boundaries
    neg_findings = summary.get("negative_findings", [])
    if neg_findings:
        neg_html = (
            "<ul>"
            + "".join(
                f"<li><strong>[{html.escape(str(nf.get('category', 'finding')))}]</strong> "
                f"{html.escape(str(nf.get('message', '')))}</li>"
                for nf in neg_findings
            )
            + "</ul>"
        )
    else:
        neg_html = '<p class="muted">No negative findings triggered on this scenario subset.</p>'

    git_sha = html.escape(str(manifest.get("git_sha", "unknown")))
    mode = html.escape(str(manifest.get("mode", "unknown")))
    ts = html.escape(str(manifest.get("timestamp_utc", "")))
    sd_grid = ", ".join(f"{float(x):.2f} W" for x in manifest.get("target_sd_grid", []))
    qual = html.escape(str(manifest.get("scenario_parameters_qualification", "test_only")))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>OED2 M6 Benchmark Report ({mode})</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #0f172a; background: #f8fafc; margin: 0; padding: 24px; line-height: 1.5;
  }}
  .container {{ max-width: 1220px; margin: 0 auto; }}
  header {{
    background: #0f172a; color: #f8fafc; padding: 22px 28px; border-radius: 10px;
    margin-bottom: 20px;
  }}
  header h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  .meta {{ font-size: 13px; color: #cbd5e1; display: flex; flex-wrap: wrap; gap: 16px; }}
  .badge {{
    display: inline-block; background: #f59e0b; color: #0f172a; font-weight: 700;
    padding: 2px 8px; border-radius: 4px; font-size: 11px; text-transform: uppercase;
  }}
  section {{
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 20px 24px; margin-bottom: 20px;
  }}
  h2 {{ margin: 0 0 12px 0; font-size: 17px; color: #0f172a; border-bottom: 1px solid #e2e8f0; padding-bottom: 6px; }}
  h3 {{ margin: 16px 0 8px 0; font-size: 14px; color: #1e293b; }}
  .muted {{ color: #64748b; font-size: 13px; }}
  .callout {{
    background: #f1f5f9; border-left: 4px solid #334155; padding: 10px 14px;
    font-size: 13px; margin: 10px 0; border-radius: 4px;
  }}
  .warn {{
    background: #fef2f2; border-left: 4px solid #dc2626; padding: 12px 16px;
    border-radius: 4px; font-size: 13.5px;
  }}
  .table-wrap {{ overflow-x: auto; margin-top: 8px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 12.5px; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 6px 8px; text-align: right; white-space: nowrap; }}
  th {{ background: #f8fafc; font-weight: 600; color: #1e293b; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  tr:nth-child(even) {{ background: #fcfcfd; }}
  .chart-box {{ margin: 12px 0; text-align: center; }}
  ul {{ margin: 8px 0; padding-left: 20px; }}
  li {{ margin-bottom: 6px; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>OED2 Independent Benchmark &amp; Verification Report (M6)</h1>
    <div class="meta">
      <span><strong>Mode:</strong> {mode}</span>
      <span><strong>Git SHA:</strong> <code>{git_sha[:12]}</code></span>
      <span><strong>Target SD Grid:</strong> {html.escape(sd_grid)}</span>
      <span><strong>UTC:</strong> {ts}</span>
      <span class="badge">Scenario Params: {qual}</span>
    </div>
  </header>

  <section>
    <h2>1. Unified External Certification &amp; Physical Boundary Contract</h2>
    <div class="callout">
      All methods (<code>B0</code>, <code>B1</code>, <code>B2</code>, <code>B2_preopt</code>, <code>B3</code>, and ablations)
      are evaluated post-hoc under <strong>ONE identical external certification rule</strong>:
      mandatory cold-end (<code>4.5 K</code>) and warm-end (<code>280 K</code>) reach &amp; recovery,
      continuous domain coverage <code>min(linear, log-T) &gt;= 95%</code>,
      <code>max_sd &lt;= target_sd_w</code> across all knots, <code>miscalibration_flag == False</code>,
      <code>RMSE &lt;= 1.5 * target_sd_w</code>, and pointwise <code>90% coverage &gt;= 70%</code>.
      Censored / incomplete runs remain in every denominator.
      Apparent fixture balance <code>P_h - dH_fix/dt = q_c - B_obj</code>, contact flow <code>q_c</code>,
      net cooling <code>N = Q_2 - B_total</code>, and gross capacity <code>Q_2</code> are tracked separately.
    </div>
  </section>

  <section>
    <h2>2. Speed–Accuracy Pareto Frontier &amp; Two-Track Comparison</h2>
    <div class="chart-box">{pareto_svg}</div>
    <h3>Track A — Shared M2 Bayesian Estimator Across Load Programs</h3>
    {_html_table(track_headers, shared_m2_rows, "Shared M2 track not present in this run.")}
    <h3>Track B — Native Estimator Pipelines</h3>
    {_html_table(track_headers, native_rows, "Native track not present in this run.")}
    <h3>Track C — Joint Assembly Identification Addendum (4-Way Comparison)</h3>
    <p class="muted">
      Compares (1) <code>fixed_assembly_prior</code> (frozen assembly retaining prior SD in Q2 bands),
      (2) <code>joint_assembly_fixed_prog</code> (joint inference on same fixed program),
      (3) <code>joint_assembly_adaptive_oed2 (B3_oed2)</code> (joint inference + adaptive windows &amp; heating),
      and (4) <code>oracle_known_assembly</code> (<strong>evaluator-only diagnostic upper bound</strong>;
      exact assembly truth NEVER passed to any working policy).
    </p>
    {_html_table(track_headers, addendum_rows, "Joint assembly addendum track not present in this run.")}
  </section>

  <section>
    <h2>3. Paired Speedup &amp; Equal-Time Accuracy Ratios (B3_oed2 vs Baselines)</h2>
    <p class="muted">
      <code>T(B3)/T(Bi) &lt; 1.0</code> indicates B3 is faster; <code>RMSE_eq(B3)/RMSE_eq(Bi) &lt; 1.0</code>
      indicates lower Q2 error at equal elapsed time <code>min(T_B3, T_Bi)</code>.
      When a method does not certify, pairs are reported explicitly as <code>censored</code> or <code>infeasible</code>
      (never infinite speedup).
    </p>
    {_html_table(paired_headers, paired_rows, "No paired comparisons available.")}
  </section>

  <section>
    <h2>4. Accuracy &amp; Empirical 90% Coverage Across Splits (dev / held_out / stress)</h2>
    <div class="chart-box">{coverage_svg}</div>
    {_html_table(split_headers, split_rows, "No split breakdown available.")}
  </section>

  <section>
    <h2>5. Ablation Analysis (Load Program vs M2 Estimator vs Adaptive Windows)</h2>
    {_html_table(ablation_headers, ablation_rows, "No ablation runs included (pass --include-ablations).")}
  </section>

  <section>
    <h2>6. Prior vs Posterior: Physical Assembly Parameters &amp; Identifiability</h2>
    <p class="muted">{asm_source_note}</p>
    <h3>Assembly Parameter Prior vs Posterior &amp; Q2 Sensitivity</h3>
    {_html_table(asm_headers, asm_rows, "No assembly parameter diagnostics reported.")}
    <h3>Schur Conditional Q2 SD Gain by Parameter Group (mW)</h3>
    <div class="callout">{schur_note}</div>
    {_html_table(schur_headers, schur_rows, "No Schur conditional SD gains reported.")}
    <h3>Top Posterior Parameter Correlations</h3>
    {_html_table(corr_headers, corr_rows, "No top parameter correlations reported by estimator.")}
    <h3>Unidentifiable / Prior-Dominated Parameters</h3>
    <p class="muted">Quantities below remained prior-dominated and could NOT be independently identified from the run without external physical anchors:</p>
    {unident_html}
    <h3>Gauge Shift Counterexample: Common Shift of Q2 and Background</h3>
    <p class="muted">{gauge_conclusion}</p>
    {_html_table(gauge_headers, gauge_rows, "Gauge counterexample not computed.")}
  </section>

  <section>
    <h2>6b. Achievability Map by Temperature Band (vs Watt-Reference Gain Lower Bounds)</h2>
    <p class="muted">{ach_source}</p>
    {_html_table(ach_headers, ach_rows, "No achievability map available.")}
  </section>

  <section>
    <h2>7. 5 Hz Real-Time Latency, Replanning Cadence &amp; Energy Conservation</h2>
    <p class="muted">
      Inner control loop executes at <code>dt_control_s = 0.20 s</code> (5 Hz, 200 ms engineering deadline);
      adaptive menu replanning cadence (<code>decision_period_s</code>) is recorded separately.
      Signed enthalpy ledger residual target: <code>&lt;= 1.0 µW</code>.
    </p>
    {_html_table(lat_headers, lat_rows, "No latency records available.")}
  </section>

  <section>
    <h2>8. Negative Findings &amp; Failure Boundaries</h2>
    <div class="warn">
      {neg_html}
    </div>
  </section>
</div>
</body>
</html>
"""


def render_markdown_report(
    *,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    pareto: dict[str, Any],
) -> str:
    """Build concise Markdown companion report matching `report.html`."""
    lines: list[str] = [
        f"# OED2 Independent Benchmark & Verification Report (M6 — `{manifest.get('mode', 'unknown')}`)",
        "",
        f"- **Git SHA:** `{str(manifest.get('git_sha', 'unknown'))[:12]}`",
        f"- **UTC Timestamp:** `{manifest.get('timestamp_utc', '')}`",
        f"- **Target SD Grid:** `{manifest.get('target_sd_grid', [])}` W",
        f"- **Scenario Parameter Qualification:** `{manifest.get('scenario_parameters_qualification', 'test_only')}`",
        "",
        "## 1. Unified External Certification & Physical Boundaries",
        "All methods are judged by ONE identical external certification gate: mandatory cold-end (`4.5 K`) and warm-end (`280 K`) reach & recovery, continuous domain coverage `min(linear, log-T) >= 95%`, `max_sd <= target_sd_w` on all knots, `miscalibration_flag == False`, `RMSE <= 1.5 * target_sd_w`, and `coverage_90 >= 70%`. Censored/incomplete runs stay in every denominator. Apparent fixture balance `q_c - B_obj`, contact flow `q_c`, net cooling `N = Q_2 - B_total`, and gross capacity `Q_2` are tracked separately.",
        "",
    ]

    track_headers = [
        "Method",
        "Target SD",
        "N",
        "Succeeded",
        "Ext. Cert.",
        "Med. Time",
        "RMTC",
        "Cont. Heat+",
        "Protocol Adherence",
        "RMSE vs Ref (W)",
        "RMSE vs Path (W)",
        "Physical Departure [mW]",
        "MAE (W)",
        "Max Err (W)",
        "Bias (W)",
        "Mean SD (W)",
        "90% Cov",
        "Simul 90%",
        "False Conf",
        "Min T2",
        "T_min_initial [K]",
        "Q2 Recovered",
        "Cont. Cov",
    ]
    lines.append("## 2. Track A — Shared M2 Bayesian Estimator")
    lines.append(
        _md_table(
            track_headers,
            _build_track_rows(
                summary.get("tracks", {}).get("shared_m2_estimator", []),
                escape_html=False,
            ),
        )
    )
    lines.append("")
    lines.append("## 3. Track B — Native Estimator Pipelines")
    lines.append(
        _md_table(
            track_headers,
            _build_track_rows(
                summary.get("tracks", {}).get("native_estimator", []),
                escape_html=False,
            ),
        )
    )
    lines.append("")
    lines.append("## 3b. Track C — Joint Assembly Identification Addendum (4-Way Comparison)")
    lines.append(
        "_Note: `oracle_known_assembly` is an **evaluator-only diagnostic upper bound** (hidden assembly truth is NEVER passed to any working policy)._"
    )
    lines.append(
        _md_table(
            track_headers,
            _build_track_rows(
                summary.get("tracks", {}).get("joint_assembly_addendum", []),
                escape_html=False,
            ),
        )
    )
    lines.append("")

    # Paired comparisons
    lines.append("## 4. Paired Speedup & Equal-Time Error Ratios (B3_oed2 vs Baselines)")
    paired_headers = [
        "Target SD",
        "Comparison",
        "Pairs",
        "Both Succ",
        "Bi Censored",
        "B3 Censored",
        "T(B3)/T(Bi) Cert [95% CI]",
        "T(B3)/T(Bi) All [95% CI]",
        "RMSE_eq(B3)/RMSE_eq(Bi) [95% CI]",
        "Status",
    ]
    paired_rows: list[list[str]] = []
    for p in pareto.get("paired_comparisons", []):
        paired_rows.append(
            [
                _fmt_num(p.get("target_sd_w"), 2, " W"),
                f"B3_oed2 vs {p.get('baseline_method', '')}",
                str(p.get("n_pairs", 0)),
                str(p.get("n_both_succeeded", 0)),
                str(p.get("n_bi_censored_or_infeasible", 0)),
                str(p.get("n_b3_censored_or_infeasible", 0)),
                _fmt_ci(
                    p.get("certified_time_ratio_median"),
                    p.get("certified_time_ratio_ci95_low"),
                    p.get("certified_time_ratio_ci95_high"),
                    str(p.get("certified_status", "censored")),
                ),
                _fmt_ci(
                    p.get("all_runs_time_ratio_median"),
                    p.get("all_runs_time_ratio_ci95_low"),
                    p.get("all_runs_time_ratio_ci95_high"),
                    "ok",
                ),
                _fmt_ci(
                    p.get("equal_time_rmse_ratio_median"),
                    p.get("equal_time_rmse_ratio_ci95_low"),
                    p.get("equal_time_rmse_ratio_ci95_high"),
                    str(p.get("equal_time_status", "n/a")),
                ),
                str(p.get("certified_status", "censored")),
            ]
        )
    lines.append(_md_table(paired_headers, paired_rows))
    lines.append("")

    # Prior vs Posterior Physical Assembly Parameters & Identifiability
    asm = summary.get("prior_vs_posterior_assembly", {}) or {}
    lines.append("## 5. Prior vs Posterior: Physical Assembly Parameters & Identifiability")
    lines.append(str(asm.get("source_note", "")))
    lines.append("")
    asm_headers = [
        "Parameter",
        "Prior (mean ± SD)",
        "Posterior (mean ± SD)",
        "Compression (σ_post/σ_prior)",
        "Q2 Sensitivity (W/SD)",
        "Status",
    ]
    asm_rows: list[list[str]] = []
    for pr in asm.get("parameters", []):
        prior_str = (
            f"{_fmt_num(pr.get('prior_mean'), 4)} ± {_fmt_num(pr.get('prior_sd'), 4)}"
            if pr.get("prior_mean") is not None
            else "—"
        )
        post_str = (
            f"{_fmt_num(pr.get('post_mean'), 4)} ± {_fmt_num(pr.get('post_sd'), 4)}"
            if pr.get("post_mean") is not None
            else "—"
        )
        asm_rows.append(
            [
                str(pr.get("name", "")),
                prior_str,
                post_str,
                _fmt_num(pr.get("sd_ratio"), 3),
                _fmt_num(pr.get("q2_sensitivity_w_per_sd"), 4),
                "Unidentifiable/Prior-dominated" if pr.get("unidentifiable") else "Data-informed",
            ]
        )
    lines.append(_md_table(asm_headers, asm_rows))
    lines.append("")

    schur_map = asm.get("q2_conditional_sd_gain_by_group_mw", {}) or {}
    schur_rows_md = [
        [str(g), _fmt_num(val, 2, " mW")]
        for g, val in sorted(schur_map.items(), key=lambda kv: -(float(kv[1]) if kv[1] is not None else -1.0))
    ]
    lines.append("### Schur Conditional Q2 SD Gain by Parameter Group (mW)")
    lines.append(
        f"> **Non-additivity warning:** {asm.get('schur_gain_non_additive_note', 'Correlated groups overlap and are NOT additive.')}"
    )
    lines.append("")
    lines.append(_md_table(["Parameter Group", "Schur Conditional Q2 SD Gain (mW)"], schur_rows_md))
    lines.append("")

    corr_rows = [
        [str(c.get("param_a", "")), str(c.get("param_b", "")), _fmt_num(c.get("corr"), 3)]
        for c in asm.get("param_corr_top", [])
    ]
    lines.append("### Top Posterior Parameter Correlations")
    lines.append(_md_table(["Param A", "Param B", "Corr (r)"], corr_rows))
    lines.append("")

    unident_list = asm.get("unidentifiable_params", [])
    lines.append("### Unidentifiable / Prior-Dominated Parameters")
    if unident_list:
        for p in unident_list:
            lines.append(f"- `{p}`")
    else:
        lines.append("- None flagged.")
    lines.append("")

    gauge = summary.get("gauge_counterexample", {}) or {}
    lines.append("### Gauge Shift Counterexample (Common Shift of Q2 and Background)")
    if gauge:
        lines.append(str(gauge.get("conclusion", "")))
        lines.append("")
        g_rows_md: list[list[str]] = []
        for label, key in (("Short wait", "short_wait"), ("Long wait (3x)", "long_wait")):
            g = gauge.get(key)
            if isinstance(g, dict):
                g_rows_md.append(
                    [
                        label,
                        _fmt_num(g.get("horizon_s"), 0),
                        str(g.get("n_windows", 0)),
                        f"{_fmt_num(g.get('net_rmse_twin_a_w'), 4)} / {_fmt_num(g.get('net_rmse_twin_b_w'), 4)}",
                        _fmt_num(g.get("net_mean_sd_w"), 4),
                        _fmt_num(g.get("q2_rmse_twin_b_w"), 4),
                        _fmt_num(g.get("q2_mean_sd_w"), 4),
                        "YES" if g.get("q2_certified_twin_b_at_target") else "NO",
                    ]
                )
        lines.append(
            _md_table(
                [
                    "Wait Regime",
                    "Horizon (s)",
                    "Windows",
                    "Net N RMSE A/B (W)",
                    "Net N SD (W)",
                    "Q2 RMSE Shifted B (W)",
                    "Q2 Mean SD (W)",
                    "Twin B Certified?",
                ],
                g_rows_md,
            )
        )
        lines.append("")

    # Achievability Map by Temperature Band
    amap = summary.get("achievability_map", {}) or {}
    lines.append("## 5b. Achievability Map by Temperature Band")
    lines.append(
        f"_Source: `{amap.get('source_method', 'n/a')}` (median across {amap.get('n_runs', 0)} runs)._"
    )
    lines.append("")
    ach_md_rows: list[list[str]] = []
    for b in amap.get("bands", []):
        gb = b.get("watt_ref_gain_sd_bounds_mw") or {}
        ach_md_rows.append(
            [
                str(b.get("band", "")),
                str(b.get("n_knots", 0)),
                _fmt_num(b.get("mean_sd_mw"), 1),
                _fmt_num(b.get("max_sd_mw"), 1),
                _fmt_num(b.get("rel_sd_pct"), 2, "%"),
                _fmt_num(b.get("rmse_mw"), 1),
                _fmt_pct(b.get("visited_knot_frac")),
                _fmt_num(b.get("local_temp_resolution_k"), 2),
                _fmt_num(gb.get("gain_0.25pct_mw"), 1),
                _fmt_num(gb.get("gain_0.50pct_mw"), 1),
                _fmt_num(gb.get("gain_1.00pct_mw"), 1),
            ]
        )
    lines.append(
        _md_table(
            [
                "Temp Band",
                "Knots",
                "Mean SD (mW)",
                "Max SD (mW)",
                "Rel SD (%)",
                "RMSE (mW)",
                "Visited",
                "Local Res (K)",
                "Gain 0.25% LB (mW)",
                "Gain 0.50% LB (mW)",
                "Gain 1.00% LB (mW)",
            ],
            ach_md_rows,
        )
    )
    lines.append("")

    # 5 Hz Latency & Energy Ledger
    lines.append("## 6. 5 Hz Latency, Replanning Cadence & Energy Conservation")
    lat_headers = [
        "Method",
        "dt_control (s)",
        "decision_period (s)",
        "p50 (ms)",
        "p95 (ms)",
        "p99 (ms)",
        "Max (ms)",
        "Misses (>200ms)",
        "Fallbacks",
        "RT Factor",
        "Max Energy Resid (µW)",
    ]
    lat_rows: list[list[str]] = []
    for row in summary.get("latency", []):
        replan = row.get("decision_period_s")
        lat_rows.append(
            [
                str(row.get("method", "")),
                _fmt_num(row.get("dt_control_s", 0.2), 2),
                f"{float(replan):.2f}" if replan is not None else "open-loop",
                _fmt_num(row.get("tick_latency_p50_ms"), 3),
                _fmt_num(row.get("tick_latency_p95_ms"), 3),
                _fmt_num(row.get("tick_latency_p99_ms"), 3),
                _fmt_num(row.get("tick_latency_max_ms"), 3),
                str(row.get("total_deadline_misses", 0)),
                str(row.get("total_fallbacks", 0)),
                _fmt_num(row.get("mean_real_time_factor"), 1, "x"),
                _fmt_num(row.get("max_energy_ledger_uW"), 4),
            ]
        )
    lines.append(_md_table(lat_headers, lat_rows))
    lines.append("")

    # Negative findings
    lines.append("## 7. Negative Findings & Failure Boundaries")
    neg_findings = summary.get("negative_findings", [])
    if neg_findings:
        for nf in neg_findings:
            lines.append(f"- **[{nf.get('category', 'finding')}]** {nf.get('message', '')}")
    else:
        lines.append("- No negative findings triggered on this scenario subset.")
    lines.append("")
    return "\n".join(lines)


def generate_reports(
    output_dir: str | Path,
    *,
    manifest: dict[str, Any],
    summary: dict[str, Any],
    pareto: dict[str, Any],
) -> tuple[Path, Path]:
    """Write `report.html` and `report.md` into `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    html_text = render_html_report(manifest=manifest, summary=summary, pareto=pareto)
    md_text = render_markdown_report(manifest=manifest, summary=summary, pareto=pareto)
    html_path = out / "report.html"
    md_path = out / "report.md"
    html_path.write_text(html_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")
    return html_path, md_path


def generate_reports_from_dir(input_dir: str | Path) -> tuple[Path, Path]:
    """Load `manifest.json`, `summary.json`, and `pareto.json` from `input_dir` and build reports."""
    base = Path(input_dir)
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((base / "summary.json").read_text(encoding="utf-8"))
    pareto = json.loads((base / "pareto.json").read_text(encoding="utf-8"))
    return generate_reports(base, manifest=manifest, summary=summary, pareto=pareto)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate self-contained HTML and Markdown M6 benchmark reports from benchmark artifacts."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing manifest.json, summary.json, and pareto.json",
    )
    args = parser.parse_args(argv)
    html_path, md_path = generate_reports_from_dir(args.input)
    print(f"Generated {html_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "generate_reports",
    "generate_reports_from_dir",
    "main",
    "render_html_report",
    "render_markdown_report",
]
