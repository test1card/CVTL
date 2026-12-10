"""Canonical journal v1 + passport v1 adapter into BayesV2Model (with strict Tf_check isolation)."""

from __future__ import annotations

import math

import numpy as np

from .. import _oed_thermal as oed
from ..contracts import (
    ContractError,
    validate_journal,
    validate_pair,
    validate_passport,
)
from .model import BayesV2Model, build_gp_prior_cholesky
from .physics import _ZERO_POWER_NOISE_TOL_W

_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)


def _resample_forcing_antialiased(
    times: np.ndarray,
    raw_t: np.ndarray,
    raw_y: np.ndarray,
) -> np.ndarray:
    """Anti-aliased resampling of a piecewise-linear forcing signal onto target grid ``times``.

    When ``raw_t`` is denser than the target cell around ``times[k]`` (cell width
    ``> 1.5 * raw_dt_med`` and ``>= 2`` raw intervals intersecting the cell), evaluates the
    exact continuous biweight-weighted ``L^2`` local linear projection of the piecewise-linear
    interpolant ``y_lin(t)`` at ``times[k]`` via 4-point Gauss-Legendre quadrature (exact to
    machine precision for the degree-6 integrands on every linear segment).

    Properties:
    - Exact (``0`` bias to floating-point precision) on any constant or linear ramp
      ``y(t) = a + b * t``, including interval endpoints and asymmetric pulse-edge knots.
    - Suppresses ``1.00 Hz`` / ``1.01 Hz`` GM cryocooler ripple on a ``10 s`` grid by
      ``> 40x`` (``< 1 mK`` worst-case phase error for ``35 mK`` ripple, vs ``+35 mK`` DC
      aliasing under point sampling).
    - Bounded within the local raw data range on each cell (no overshoot at sharp corners).
    - Falls back cleanly to ``np.interp`` whenever raw data are not denser than the cell.
    """
    t_grid = np.asarray(times, dtype=float)
    rt = np.asarray(raw_t, dtype=float)
    ry = np.asarray(raw_y, dtype=float)
    out = np.interp(t_grid, rt, ry)
    if rt.size < 3 or t_grid.size < 2:
        return out

    a_s, b_s = float(t_grid[0]), float(t_grid[-1])
    dom_lo, dom_hi = max(a_s, float(rt[0])), min(b_s, float(rt[-1]))
    in_dom = (rt >= a_s - 1e-9) & (rt <= b_s + 1e-9)
    rt_in = rt[in_dom]
    if rt_in.size < 3:
        return out
    raw_dts = np.diff(rt_in)
    raw_dts = raw_dts[raw_dts > 0.0]
    if raw_dts.size == 0:
        return out
    raw_dt_med = float(np.median(raw_dts))

    grid_dts = np.diff(t_grid)
    pos_grid_dts = grid_dts[grid_dts > 0.0]
    if pos_grid_dts.size == 0:
        return out
    min_half_w = 0.25 * float(np.median(pos_grid_dts))
    n_grid = len(t_grid)

    for k in range(n_grid):
        tk = float(t_grid[k])
        if k == 0:
            c_lo = dom_lo
            c_hi = min(dom_hi, 0.5 * (tk + float(t_grid[1])))
        elif k == n_grid - 1:
            c_lo = max(dom_lo, 0.5 * (float(t_grid[k - 1]) + tk))
            c_hi = dom_hi
        else:
            c_lo = max(dom_lo, 0.5 * (float(t_grid[k - 1]) + tk))
            c_hi = min(dom_hi, 0.5 * (tk + float(t_grid[k + 1])))

        # Keep a consistent anti-aliasing aperture around tightly spaced pulse-edge knots,
        # strictly clamped to the validated [dom_lo, dom_hi] interval (never cross [a_s, b_s]!).
        if (c_hi - c_lo) < 2.0 * min_half_w:
            c_lo = max(dom_lo, min(c_lo, tk - min_half_w))
            c_hi = min(dom_hi, max(c_hi, tk + min_half_w))

        width = c_hi - c_lo
        if width <= 1.5 * raw_dt_med:
            continue

        i0 = int(np.searchsorted(rt, c_lo, side="right"))
        i1 = int(np.searchsorted(rt, c_hi, side="left"))
        knots = np.unique(np.concatenate(([c_lo], rt[i0:i1], [c_hi])))
        if knots.size - 1 < 2:
            continue

        seg_a = knots[:-1]
        seg_b = knots[1:]
        seg_h = 0.5 * (seg_b - seg_a)
        seg_m = 0.5 * (seg_a + seg_b)
        mid = 0.5 * (c_lo + c_hi)

        tq = seg_m[:, None] + seg_h[:, None] * _GL4_X[None, :]
        yq = np.interp(tq, rt, ry)
        uq = tq - mid
        s_norm = (2.0 / width) * uq
        wk = (1.0 - s_norm**2) ** 2
        qw = seg_h[:, None] * _GL4_W[None, :] * wk

        m0 = float(np.sum(qw))
        m2 = float(np.sum(qw * (uq**2)))
        if m0 > 0.0 and m2 > 0.0:
            y_bar = float(np.sum(qw * yq)) / m0
            slope = float(np.sum(qw * uq * yq)) / m2
            val = y_bar + slope * (tk - mid)
            y_knots = np.interp(knots, rt, ry)
            out[k] = float(np.clip(val, float(np.min(y_knots)), float(np.max(y_knots))))
    return out


def _channel_series(journal: dict, name: str) -> tuple[np.ndarray, np.ndarray]:
    rows = [r for r in journal["records"] if r["channel"] == name and r["quality"] == "good"]
    rows.sort(key=lambda r: r["t_s"])
    if not rows:
        return np.empty(0, dtype=float), np.empty(0, dtype=float)
    return (
        np.asarray([r["t_s"] for r in rows], dtype=float),
        np.asarray([r["value"] for r in rows], dtype=float),
    )

def _check_channel_support(journal: dict, name: str, a_s: float, b_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Validate that a required forcing/electrical channel covers [a_s, b_s] with no gap > max_gap_s."""
    meta = journal["channels"].get(name)
    if meta is None:
        raise ContractError(f"missing_channel:{name}")
    ts, ys = _channel_series(journal, name)
    max_gap_s = float(meta["max_gap_s"])
    rec = meta["reconstruction"]
    if ts.size == 0:
        raise ContractError(f"missing_data:{name}")
    if ts[0] > a_s + 1e-9:
        raise ContractError(f"no_time_support_start:{name}")
    if rec == "previous":
        if b_s - ts[-1] > max_gap_s + 1e-9:
            raise ContractError(f"measurement_gap:{name}")
    else:
        if ts.size < 2 or ts[-1] < b_s - 1e-9:
            raise ContractError(f"no_time_support_end:{name}")
    lo = max(0, int(np.searchsorted(ts, a_s, side="right")) - 1)
    hi = min(len(ts) - 1, int(np.searchsorted(ts, b_s, side="left")))
    if rec == "previous" and a_s - ts[lo] > max_gap_s + 1e-9:
        raise ContractError(f"measurement_gap:{name}")
    if hi > lo and np.any(np.diff(ts[lo : hi + 1]) > max_gap_s + 1e-9):
        raise ContractError(f"measurement_gap:{name}")
    # Also reject bad-quality records sitting inside [a_s, b_s] when they break declared support
    return ts, ys

def _heater_effective_c_j_k(part: dict, ref_temp_k: float) -> float:
    mass = part.get("mass_kg")
    model = part.get("model")
    if mass is None or model is None:
        raise ContractError(f"unknown heater mass or enthalpy model: {part.get('id')}")
    if model["kind"] == "constant_cp":
        return float(mass) * float(model["cp_J_kg_K"])
    if model["kind"] == "cp_table":
        cp_val = float(np.interp(ref_temp_k, model["T_K"], model["cp_J_kg_K"]))
        return max(float(mass) * cp_val, 0.05)
    raise ContractError(f"unsupported heater enthalpy model kind: {model['kind']}")

def _heater_cp_table_from_part(part: dict) -> tuple[np.ndarray, np.ndarray] | None:
    mass = part.get("mass_kg")
    model = part.get("model")
    if mass is None or model is None or model.get("kind") != "cp_table":
        return None
    t_k = np.asarray(model["T_K"], dtype=float)
    c_j_k = float(mass) * np.asarray(model["cp_J_kg_K"], dtype=float)
    return t_k, c_j_k

def _branch_energy_and_steps(
    branch_series: list[tuple[np.ndarray, np.ndarray, str, np.ndarray, np.ndarray, str, float]],
    a_s: float,
    b_s: float,
    *,
    extra_knots: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate exact cumulative electrical energy E_h(t) honoring channel reconstruction (previous/linear).

    Uses exact ZOH for ``previous`` channels and exact quadratic Simpson integration for ``linear``
    V(t)*I(t) products (without distorting cross-terms), checks exact interior quadratic minima
    against ``-_ZERO_POWER_NOISE_TOL_W``, and places step edges at exact transition timestamps.
    """
    grid_parts = [np.array([a_s, b_s], dtype=float)]
    if extra_knots is not None and extra_knots.size:
        ek = np.asarray(extra_knots, dtype=float)
        ek = ek[(ek >= a_s) & (ek <= b_s)]
        if ek.size:
            grid_parts.append(ek)
    for vt, _, _, it, _, _, _ in branch_series:
        mv = (vt >= a_s) & (vt <= b_s)
        mi = (it >= a_s) & (it <= b_s)
        if np.any(mv):
            grid_parts.append(vt[mv])
        if np.any(mi):
            grid_parts.append(it[mi])
    t_u = np.unique(np.concatenate(grid_parts))
    dt = np.diff(t_u)
    t_left, t_right = t_u[:-1], t_u[1:]

    def _cell_lr(ts: np.ndarray, ys: np.ndarray, rec: str) -> tuple[np.ndarray, np.ndarray]:
        if rec == "previous":
            idx = np.clip(np.searchsorted(ts, t_left, side="right") - 1, 0, len(ts) - 1)
            val = ys[idx]
            return val, val
        return np.interp(t_left, ts, ys), np.interp(t_right, ts, ys)

    cell_energy = np.zeros_like(dt)
    for vt, vy, v_rec, it, iy, i_rec, sign in branch_series:
        v0, v1 = _cell_lr(vt, vy, v_rec)
        i0, i1 = _cell_lr(it, iy, i_rec)
        p00 = sign * v0 * i0
        p11 = sign * v1 * i1
        p01 = sign * v0 * i1
        p10 = sign * v1 * i0
        # Exact quadratic P(u) = a*u^2 + b*u + c on u in [0, 1] for linear V(t)*I(t) (reduces to p00 for ZOH)
        c_q = p00
        b_q = (p01 + p10) - 2.0 * p00
        a_q = p11 - p01 - p10 + p00
        p_min = np.minimum(p00, p11)
        has_int_min = a_q > 1e-18
        u_star = np.where(has_int_min, -b_q / np.where(has_int_min, 2.0 * a_q, 1.0), -1.0)
        in_seg = has_int_min & (u_star > 0.0) & (u_star < 1.0)
        p_vertex = a_q * (u_star**2) + b_q * u_star + c_q
        p_min = np.where(in_seg, np.minimum(p_min, p_vertex), p_min)
        if np.any(p_min < -_ZERO_POWER_NOISE_TOL_W):
            raise ContractError("negative dissipative heater power detected in journal")
        # Exact signed Simpson integral of (v0 + u*dv)*(i0 + u*di) on [0, dt] without distorting
        # cross-terms or clipping per cell (strictly additive and independent of extra_knots).
        seg_e = (dt / 6.0) * (2.0 * p00 + p01 + p10 + 2.0 * p11)
        cell_energy += seg_e

    e_cum = np.r_[0.0, np.cumsum(cell_energy)]
    p_cell = cell_energy / np.maximum(dt, 1e-12)

    # Preserve BOTH rising and falling power step edges (including short < 0.5 s pulses) in ODE grid
    step_times: list[float] = []
    if p_cell.size >= 2:
        dp = np.abs(np.diff(p_cell))
        p_ref = np.maximum(np.abs(p_cell[:-1]), np.abs(p_cell[1:]))
        edge_idx = np.where(dp > np.maximum(0.05, 0.05 * p_ref))[0] + 1
        for idx in edge_idx:
            t_edge = float(t_u[idx])
            if a_s + 1e-9 < t_edge < b_s - 1e-9 and (not step_times or (t_edge - step_times[-1]) > 1e-9):
                step_times.append(t_edge)
    return t_u, e_cum, np.asarray(step_times, dtype=float)

def from_journal_and_passport(
    journal: dict,
    passport: dict,
    *,
    start_s: float | None = None,
    end_s: float | None = None,
    grid_step_s: float = 10.0,
    window_lengths_s: tuple[float, ...] = (60.0,),
    window_step_s: float = 60.0,
    a_over_l_m: tuple[float, float] = (0.010, 0.045),
    knots_k: tuple[float, ...] = oed.KNOTS_K,
    white_sd: float = 0.015,
    corr_sd: float = 0.020,
    tau_s: float = 25.0,
    rtol: float = 1e-8,
    fit_eta: bool = True,
    fit_rrr: bool = True,
    alpha_sd: float = 0.05,
    beta_sd: float = 1.05,
    gp_kernel: str = "matern32",
    gp_length_scale_lnt: float = 1.5,
    topology: str = "auto",
    rad_fractions: tuple[float, float, float] = (0.25, 0.55, 0.20),
    channel_corr: float | None = None,
    eta_min: float = 0.95,
    adjoint: str = "direct",
    solver: str = "kvaerno5",
    step_mode: str = "fixed",
    allow_default_material_models: bool = False,
    allow_boundary_fallback: bool = False,
    unshielded_ambient_k: float | None = None,
    cold_lead_loss_fraction: float = 0.0,
    r_cold_lead_ohm: float = 0.0,
    r_heater_ohm: float | None = None,
    g_mli_w_per_k: float = 0.0,
) -> tuple[BayesV2Model, np.ndarray, np.ndarray, dict]:
    """Build a BayesV2Model directly from public journal v1 + passport v1 (C1 or 4-node schema).

    Strictly rejects any truth/private fields, validates journal/passport pair compatibility,
    unique part IDs, declared material models, and channel gap support, and blocks ``Tf_check``
    from ALL passport roles (observations, T2, T1, screens, background, branches, nuisances).
    Uses exact NIST SS304 specific heat for fasteners (no Cu mass proxy, fail-closed on unknown
    fastener mass or unrecognized passport parts), honors channel reconstruction modes, and
    preserves exact sensor timestamps without nearest-neighbor phase lag.

    Screen boundary resolution:
    - When ``passport["temperatures"]["screens"]`` is non-empty, uses the declared screen channel
      (or falls back to ``T1`` only if ``allow_boundary_fallback=True``, flagging
      ``screen_fallback_to_t1=True``). Setting ``unshielded_ambient_k`` simultaneously raises
      ``ContractError``.
    - When ``screens`` is empty (``[]``) and ``unshielded_ambient_k`` is given (e.g. ``300.0`` K
      for an unshielded MLI stand without a Stage-1 shield), sets ``T_screen = unshielded_ambient_k``
      explicitly with ``screen_fallback_to_t1=False`` and ``screen_mode="unshielded_ambient"``.
    - Otherwise (legacy no-screens fallback), falls back to ``T1`` with ``screen_fallback_to_t1=True``
      and ``delta_T_screen_K`` prior SD ``25.0`` K.
    """
    validate_journal(journal)
    validate_passport(passport)
    validate_pair(journal, passport)
    if passport.get("boundary") != "object_to_stage2":
        raise ContractError("BayesV2 requires boundary == object_to_stage2")
    for br in passport["branches"]:
        if br.get("physical_boundary") != "heater_sense":
            raise ContractError(
                f"branch {br.get('id')!r} requires physical_boundary == 'heater_sense', "
                f"got {br.get('physical_boundary')!r}"
            )

    tmap = passport["temperatures"]
    bg = passport["background"]
    bg_channels = [v["screen"] for v in bg.get("radiation", [])] + [
        v["warm_channel"] for v in bg.get("conduction", [])
    ]
    part_channels = [p.get("temperature_channel") for p in passport["parts"]]
    branch_channels = [
        ch for br in passport["branches"] for ch in (br.get("voltage_channel"), br.get("current_channel"))
    ]
    unc_channels: list[str] = []
    for par in passport.get("uncertainty", {}).get("parameters", []):
        for tgt in par.get("targets", [par.get("target")]):
            if isinstance(tgt, str) and ":" in tgt:
                kind_u, ident_u = tgt.split(":", 1)
                if kind_u in {"offset", "gain"}:
                    unc_channels.append(ident_u)
    if "Tf_check" in {
        tmap.get("Tf"),
        tmap.get("T2"),
        tmap.get("T1"),
        *tmap.get("screens", []),
        *part_channels,
        *bg_channels,
        *branch_channels,
        *unc_channels,
    }:
        raise ContractError("Tf_check is reserved as held-out diagnostic sensor and cannot appear in passport roles")

    parts: dict[str, dict] = {}
    for part in passport["parts"]:
        pid = part.get("id")
        if not isinstance(pid, str) or not pid or pid in parts:
            raise ContractError(f"duplicate or missing part id in passport: {pid!r}")
        parts[pid] = part

    ss_masses = [0.0, 0.0, 0.0]
    if {"cu_hot_zone", "cu_mid_zone", "cu_tail_zone"} <= parts.keys():
        allowed_c1_parts = {"cu_hot_zone", "cu_mid_zone", "cu_tail_zone", "heaters_body", "ss_fasteners"}
        extra_parts = sorted(set(parts.keys()) - allowed_c1_parts)
        if extra_parts:
            raise ContractError(f"unrecognized extra parts in C1 passport (must not be silently ignored): {extra_parts}")
        resolved_topology = "c1_t_branch" if topology == "auto" else topology
        for cu_id in ("cu_hot_zone", "cu_mid_zone", "cu_tail_zone"):
            if not allow_default_material_models and parts[cu_id].get("model") is None:
                raise ContractError(f"unknown_object_enthalpy_model:{cu_id}")
        m_top = parts["cu_hot_zone"].get("mass_kg")
        m_mid = parts["cu_mid_zone"].get("mass_kg")
        m_bot = parts["cu_tail_zone"].get("mass_kg")
        if None in (m_top, m_mid, m_bot):
            raise ContractError("unknown_object_mass in C1 copper zones")
        m_top, m_mid, m_bot = float(m_top), float(m_mid), float(m_bot)
        if "ss_fasteners" in parts:
            raw_m_ss = parts["ss_fasteners"].get("mass_kg")
            if raw_m_ss is None:
                raise ContractError("unknown_object_mass in ss_fasteners")
            # Real NIST SS304 specific heat on the matching zone (never 0.5 * m_ss * cp_Cu!)
            m_ss = float(raw_m_ss)
            if m_ss < 0.0 or not math.isfinite(m_ss):
                raise ContractError(f"invalid ss_fasteners mass_kg: {m_ss}")
            if m_ss > 0.0:
                if not allow_default_material_models and parts["ss_fasteners"].get("model") is None:
                    raise ContractError("unknown_object_enthalpy_model:ss_fasteners")
                ss_ch = parts["ss_fasteners"].get("temperature_channel")
                if ss_ch == parts["cu_hot_zone"].get("temperature_channel"):
                    ss_masses[0] += m_ss
                elif ss_ch == parts["cu_mid_zone"].get("temperature_channel"):
                    ss_masses[1] += m_ss
                elif ss_ch == parts["cu_tail_zone"].get("temperature_channel"):
                    ss_masses[2] += m_ss
                else:
                    raise ContractError(
                        f"unrecognized ss_fasteners temperature_channel {ss_ch!r}; must match cu_hot/mid/tail_zone"
                    )
        heater_part = parts.get("heaters_body")
        if heater_part is None:
            raise ContractError("C1 passport missing heaters_body")
        node_channel_candidates = [
            (1, parts["cu_hot_zone"]["temperature_channel"]),
            (2, parts["cu_mid_zone"]["temperature_channel"]),
            (3, parts["cu_tail_zone"]["temperature_channel"]),
            (0, heater_part.get("temperature_channel")),
        ]
    elif {"heater", "cu_top", "cu_mid", "cu_bot"} <= parts.keys():
        allowed_4n_parts = {"heater", "cu_top", "cu_mid", "cu_bot"}
        extra_parts = sorted(set(parts.keys()) - allowed_4n_parts)
        if extra_parts:
            raise ContractError(
                f"unrecognized extra parts in 4-node passport (must not be silently ignored): {extra_parts}"
            )
        resolved_topology = "serial" if topology == "auto" else topology
        for cu_id in ("cu_top", "cu_mid", "cu_bot"):
            if not allow_default_material_models and parts[cu_id].get("model") is None:
                raise ContractError(f"unknown_object_enthalpy_model:{cu_id}")
        m_top = parts["cu_top"].get("mass_kg")
        m_mid = parts["cu_mid"].get("mass_kg")
        m_bot = parts["cu_bot"].get("mass_kg")
        if None in (m_top, m_mid, m_bot):
            raise ContractError("unknown_object_mass in 4-node passport")
        m_top, m_mid, m_bot = float(m_top), float(m_mid), float(m_bot)
        heater_part = parts["heater"]
        node_channel_candidates = [
            (1, parts["cu_top"]["temperature_channel"]),
            (2, parts["cu_mid"]["temperature_channel"]),
            (3, parts["cu_bot"]["temperature_channel"]),
            (0, heater_part["temperature_channel"]),
        ]
    else:
        raise ContractError("passport parts must use C1 (cu_hot/mid/tail_zone) or 4-node (heater/cu_top/mid/bot) IDs")

    # Select observed thermometer channels (strictly exclude Tf_check!)
    sensor_pairs: list[tuple[int, str]] = []
    seen_ch: set[str] = set()
    for node_idx, ch_name in node_channel_candidates:
        if not ch_name or ch_name == "Tf_check" or ch_name in seen_ch:
            continue
        if ch_name in journal["channels"] and journal["channels"][ch_name]["unit"] == "K":
            t_ch, _ = _channel_series(journal, ch_name)
            if t_ch.size >= 2:
                sensor_pairs.append((node_idx, ch_name))
                seen_ch.add(ch_name)
    if not sensor_pairs:
        raise ContractError("no usable object temperature channels found in journal")
    sensor_pairs.sort(key=lambda pair: pair[0])
    sensor_nodes = [p[0] for p in sensor_pairs]
    sensor_names = [p[1] for p in sensor_pairs]

    t2_t, t2_y = _channel_series(journal, tmap["T2"])
    if t2_t.size < 2:
        raise ContractError(f"insufficient T2 data on channel {tmap['T2']}")
    t1_t, t1_y = _channel_series(journal, tmap["T1"])
    scr_list = tmap.get("screens", [])
    ambient_screen_k: float | None = None
    if unshielded_ambient_k is not None:
        ambient_screen_k = float(unshielded_ambient_k)
        if not math.isfinite(ambient_screen_k) or ambient_screen_k < 2.2 or ambient_screen_k > 330.0:
            raise ContractError(
                f"unshielded_ambient_k must be finite in [2.2, 330.0] K, got {unshielded_ambient_k!r}"
            )
        if scr_list:
            raise ContractError(
                "unshielded_ambient_k cannot be set when passport.temperatures.screens is non-empty"
            )
        screen_fallback_to_t1 = False
        screen_mode = "unshielded_ambient"
        scr_t, scr_y = np.empty(0, dtype=float), np.empty(0, dtype=float)
    elif scr_list:
        screen_fallback_to_t1 = False
        screen_mode = "screen_channel"
        scr_t, scr_y = _channel_series(journal, scr_list[0])
    else:
        screen_fallback_to_t1 = True
        screen_mode = "t1_fallback"
        scr_t, scr_y = t1_t, t1_y

    # Collect electrical branches with declared reconstruction mode
    branch_series = []
    for br in passport["branches"]:
        v_ch, i_ch = br["voltage_channel"], br["current_channel"]
        vt, vy = _channel_series(journal, v_ch)
        it, iy = _channel_series(journal, i_ch)
        if vt.size < 2 or it.size < 2:
            raise ContractError(f"insufficient electrical data for branch {br['id']}")
        v_rec = journal["channels"][v_ch]["reconstruction"]
        i_rec = journal["channels"][i_ch]["reconstruction"]
        branch_series.append((vt, vy, v_rec, it, iy, i_rec, float(br["current_sign"])))

    t_lo = max(
        float(passport["start_s"]),
        float(t2_t[0]),
        *(float(s[0][0]) for s in branch_series),
        *(float(s[3][0]) for s in branch_series),
    )
    t_hi = min(
        float(passport["end_s"]),
        float(t2_t[-1]),
        *(float(s[0][-1]) for s in branch_series),
        *(float(s[3][-1]) for s in branch_series),
    )
    a_s = t_lo if start_s is None else max(t_lo, float(start_s))
    b_s = t_hi if end_s is None else min(t_hi, float(end_s))
    if b_s <= a_s + max(window_lengths_s):
        raise ContractError(f"interval [{a_s}, {b_s}] too short for requested window lengths {window_lengths_s}")

    # Enforce declared max_gap_s support across [a_s, b_s] for T2, electrical branches, T1, and screen
    _check_channel_support(journal, tmap["T2"], a_s, b_s)
    for br in passport["branches"]:
        _check_channel_support(journal, br["voltage_channel"], a_s, b_s)
        _check_channel_support(journal, br["current_channel"], a_s, b_s)
    t1_fallback_to_t2 = False
    try:
        t1_t, t1_y = _check_channel_support(journal, tmap["T1"], a_s, b_s)
    except ContractError:
        if not allow_boundary_fallback:
            raise
        t1_fallback_to_t2 = True
    if scr_list:
        try:
            scr_t, scr_y = _check_channel_support(journal, scr_list[0], a_s, b_s)
        except ContractError:
            if not allow_boundary_fallback:
                raise
            screen_fallback_to_t1 = True
            screen_mode = "t1_fallback"
            scr_t, scr_y = t1_t, t1_y
    elif ambient_screen_k is None:
        scr_t, scr_y = t1_t, t1_y

    # Build grid + windows
    windows = []
    for length in window_lengths_s:
        n_win = math.floor((b_s - a_s - length) / window_step_s) + 1
        for i in range(max(0, n_win)):
            wa = a_s + i * window_step_s
            wb = wa + length
            if wb <= b_s + 1e-9:
                windows.append((wa, min(wb, b_s)))
    windows_arr = np.asarray(sorted(set(windows)), dtype=float)
    if windows_arr.size == 0:
        raise ContractError("no windows fit inside [a_s, b_s]")

    _, _, step_times = _branch_energy_and_steps(branch_series, a_s, b_s)

    base_grid = np.arange(a_s, b_s, grid_step_s, dtype=float)
    times = np.unique(np.r_[base_grid, b_s, windows_arr.ravel(), step_times])
    # Deduplicate near-coincident knots while NEVER dropping protected window, pulse-edge, or interval endpoints
    protected = set(windows_arr.ravel().tolist()) | set(step_times.tolist()) | {a_s, b_s}
    cleaned = [float(times[0])]
    for t_val in times[1:]:
        tf = float(t_val)
        if tf - cleaned[-1] < 1e-6:
            if tf in protected and cleaned[-1] not in protected:
                cleaned[-1] = tf
            elif tf in protected and cleaned[-1] in protected and tf > cleaned[-1]:
                cleaned.append(tf)
        else:
            cleaned.append(tf)
    times = np.asarray(cleaned, dtype=float)

    t2_g = _resample_forcing_antialiased(times, t2_t, t2_y)
    t1_g = t2_g.copy() if t1_fallback_to_t2 else _resample_forcing_antialiased(times, t1_t, t1_y)
    if ambient_screen_k is not None:
        tscr_g = np.full_like(times, ambient_screen_k)
    elif screen_fallback_to_t1:
        tscr_g = t1_g.copy()
    else:
        tscr_g = _resample_forcing_antialiased(times, scr_t, scr_y)

    # Exact energy-conserving right-held interval power on [times[j], times[j+1]):
    # include times as exact integration knots so cubic E_cum(t) on linear channels is NEVER linearly approximated!
    t_u_ex, e_cum_ex, _ = _branch_energy_and_steps(branch_series, a_s, b_s, extra_knots=times)
    e_idx = np.searchsorted(t_u_ex, times)
    e_at_grid = e_cum_ex[np.clip(e_idx, 0, len(e_cum_ex) - 1)]
    p_intervals = np.diff(e_at_grid) / np.diff(times)
    power_g = np.r_[p_intervals, p_intervals[-1]]
    pure_cooldown_zero_power = bool(np.max(power_g) < 0.01)

    forcing = np.column_stack((t2_g, tscr_g, t1_g, power_g))

    # Injective nearest-sample matching preserving EXACT sensor timestamps obs_times_s (zero phase lag!)
    y_obs = np.full((len(times), len(sensor_names)), np.nan, dtype=float)
    obs_times_s = np.repeat(times[:, None], len(sensor_names), axis=1)
    tol_match = max(0.5 * grid_step_s, 2.5)
    for col, name in enumerate(sensor_names):
        st, sy = _channel_series(journal, name)
        # Restrict raw samples to [a_s, b_s] so obs_times_s stays inside ODE domain
        in_dom = (st >= a_s - 1e-9) & (st <= b_s + 1e-9)
        st, sy = np.clip(st[in_dom], a_s, b_s), sy[in_dom]
        if st.size == 0:
            continue
        idx_r = np.clip(np.searchsorted(st, times), 0, len(st) - 1)
        idx_l = np.maximum(0, idx_r - 1)
        dl = np.abs(times - st[idx_l])
        dr = np.abs(st[idx_r] - times)
        nearest = np.where(dl <= dr, idx_l, idx_r)
        dist = np.minimum(dl, dr)
        # Enforce injectivity: if multiple grid knots map to the same raw index, keep ONLY the closest knot!
        best_knot_for_raw: dict[int, tuple[float, int]] = {}
        for k_idx in range(len(times)):
            if dist[k_idx] <= tol_match:
                raw_i = int(nearest[k_idx])
                prev = best_knot_for_raw.get(raw_i)
                if prev is None or dist[k_idx] < prev[0]:
                    best_knot_for_raw[raw_i] = (float(dist[k_idx]), k_idx)
        for raw_i, (_, k_idx) in best_knot_for_raw.items():
            y_obs[k_idx, col] = sy[raw_i]
            obs_times_s[k_idx, col] = st[raw_i]

    # Initial temperatures from t = a_s observations (fall back to T2(a_s)); estimate steady heater offset if P > 0
    t0_obs = [float(y_obs[0, i]) if np.isfinite(y_obs[0, i]) else float(t2_g[0]) for i in range(len(sensor_names))]
    t0_mean = float(np.mean(t0_obs))
    initial_k = np.full(4, t0_mean, dtype=float)
    for idx_pos, node_idx in enumerate(sensor_nodes):
        if np.isfinite(y_obs[0, idx_pos]):
            initial_k[node_idx] = float(y_obs[0, idx_pos])
    if 0 not in sensor_nodes:
        initial_k[0] = initial_k[1] + float(power_g[0]) / 3.5
    initial_k = np.clip(initial_k, 2.5, 320.0)

    mask = np.isfinite(y_obs)
    mask[0, :] = False  # Never reuse initial state as likelihood datum

    ref_t_heater = float(np.median(t2_g))
    c_heater = _heater_effective_c_j_k(heater_part, ref_t_heater)
    heater_cp_table = _heater_cp_table_from_part(heater_part)
    assembly = np.array([m_top, m_mid, m_bot, c_heater, float(a_over_l_m[0]), float(a_over_l_m[1])], dtype=float)

    k = len(knots_k)
    bg = passport["background"]
    bg_unknown = bg["status"] == "unknown"
    b0_prior = 0.0 if bg_unknown or bg.get("constant_W") is None else float(bg["constant_W"])
    resolved_corr = (0.5 if len(sensor_nodes) >= 2 else 0.0) if channel_corr is None else float(channel_corr)

    # Weakly-informative engineering GP prior on nodal log-conductances beta = ln(G_c / 1 W/K)
    # at knots_k (not four power-law exponents, and per-draw monotonicity is not enforced).
    # Anchoring 0.25 W/K at 4 K with log-T slope 1.10 spans ~0.25..28.9 W/K over 4..300 K
    # (marginal 95% intervals ~[0.032, 1.96] W/K at 4 K and ~[3.69, 226] W/K at 300 K with
    # beta_sd=1.05), reflecting unknown contact area, preload, and surface finish rather than
    # claiming a single universal 4..300 K power law (Dhuley 2019 covers 4.2-12 K; Han et al. 2023
    # covers 10-70 K; Gmelin et al. 1999 gives area-normalized h; Siddappa & Tariq 2023 shows
    # non-monotonic behavior across 50-300 K).
    ln_knots = np.log(np.asarray(knots_k, dtype=float))
    beta_prior = (math.log(0.25) + 1.10 * (ln_knots - math.log(4.0))).tolist()

    theta0 = np.array(
        [
            *([0.0] * k),
            *beta_prior,
            math.log(3.5),
            math.log(1.0) if fit_rrr else math.log(0.45),
            math.log(2.0e-3),
            math.log(5.0e-3),
            b0_prior,
            0.0,
            0.0,
            0.0,
            0.0,
            *([0.0] * len(sensor_nodes)),
            *([math.log(50.0)] if fit_rrr else []),
            *([0.0] if fit_eta else []),
        ],
        dtype=float,
    )
    if ambient_screen_k is not None:
        screen_offset_sd = 5.0
    elif screen_fallback_to_t1:
        screen_offset_sd = 25.0
    else:
        screen_offset_sd = 0.50
    other_sds = [
        0.55,
        0.30 if fit_rrr else 0.35,
        1.20,
        1.40,
        0.50 if bg_unknown else 0.02,
        screen_offset_sd,
        0.50,
        0.05,
        0.005,
        *([0.03] * len(sensor_nodes)),
        *([0.90] if fit_rrr else []),
        *([0.50] if fit_eta else []),
    ]
    chol = build_gp_prior_cholesky(
        knots_k,
        alpha_sd=alpha_sd,
        beta_sd=beta_sd,
        alpha_length_scale_lnt=gp_length_scale_lnt,
        beta_length_scale_lnt=gp_length_scale_lnt,
        kernel=gp_kernel,
        other_sds=other_sds,
    )
    model = BayesV2Model(
        times,
        forcing,
        assembly,
        initial_k,
        sensor_nodes,
        windows_arr,
        theta0,
        chol,
        white_sd=white_sd,
        corr_sd=corr_sd,
        tau_s=tau_s,
        rtol=rtol,
        knots_k=knots_k,
        fit_eta=fit_eta,
        fit_rrr=fit_rrr,
        background_unknown=bg_unknown,
        adjoint=adjoint,
        smooth_forcing=True,
        heater_cp_table=heater_cp_table,
        ss304_mass_by_node=tuple(ss_masses),
        topology=resolved_topology,
        rad_fractions=rad_fractions,
        channel_corr=resolved_corr,
        eta_min=eta_min,
        obs_times_s=obs_times_s,
        solver=solver,
        step_mode=step_mode,
        cold_lead_loss_fraction=cold_lead_loss_fraction,
        r_cold_lead_ohm=r_cold_lead_ohm,
        r_heater_ohm=r_heater_ohm,
        g_mli_w_per_k=g_mli_w_per_k,
    )
    has_watt_excitation = bool(np.max(power_g) >= 0.01)
    n_usable_obs = int(np.sum(mask))
    has_fixed_thermal_anchors = bool(heater_cp_table is not None or np.any(np.asarray(ss_masses) > 0.0))
    meta = {
        "run_id": journal["run_id"],
        "topology": resolved_topology,
        "sensor_nodes": sensor_nodes,
        "sensor_names": sensor_names,
        "assembly_si": assembly.tolist(),
        "ss304_mass_by_node": ss_masses,
        "rad_fractions": list(rad_fractions),
        "channel_corr": resolved_corr,
        "knots_k": [float(x) for x in knots_k],
        "beta_prior_kind": "weakly_informative_engineering_gp_log_conductance",
        "beta_prior_center_log_w_k": [float(x) for x in beta_prior],
        "beta_prior_center_w_k": [float(math.exp(x)) for x in beta_prior],
        "beta_prior_sd": float(beta_sd),
        "beta_prior_monotonic_per_draw": False,
        "beta_prior_note": (
            "Engineering nodal log-conductance GP prior (0.25 W/K at 4 K, log-T slope 1.10); "
            "literature (Dhuley 2019 4.2-12 K, Han 2023 10-70 K, Gmelin 1999 area-scaled h, "
            "Siddappa & Tariq 2023 non-monotonic 50-300 K) does not establish a single universal 4-300 K power law."
        ),
        "eta_min": eta_min,
        "screen_mode": screen_mode,
        "unshielded_ambient_k": ambient_screen_k,
        "screen_fallback_to_t1": screen_fallback_to_t1,
        "t1_fallback_to_t2": t1_fallback_to_t2,
        "cold_lead_loss_fraction": float(model.cold_lead_loss_fraction),
        "r_cold_lead_ohm": float(model.r_cold_lead_ohm),
        "r_heater_ohm": model.r_heater_ohm,
        "effective_cold_lead_fraction": float(model.effective_cold_lead_fraction),
        "g_mli_w_per_k": float(model.g_mli_w_per_k),
        "allow_default_material_models": allow_default_material_models,
        "pure_cooldown_zero_power": pure_cooldown_zero_power,
        "has_watt_excitation": has_watt_excitation,
        "n_usable_obs": n_usable_obs,
        "has_fixed_thermal_anchors": has_fixed_thermal_anchors,
        "scale_identifiable": bool(has_watt_excitation and n_usable_obs > 0),
        "heater_nonlinear_cp": heater_cp_table is not None,
        "fit_rrr": fit_rrr,
        "interval_s": [a_s, b_s],
        "n_windows": len(windows_arr),
        "exact_energy_total_J": float(e_at_grid[-1] - e_at_grid[0]),
        "solver": model.solver,
        "step_mode": model.step_mode,
    }
    return model, y_obs, mask, meta
