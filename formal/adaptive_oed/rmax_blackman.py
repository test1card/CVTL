"""Verify smoothed temperature rebound with a 6.75 s Blackman kernel at 8 Hz.

The operator, harmonic envelope and simultaneous contrasts come from the
audited Astra #38 prototype (SHA-256 prefix 7d818fff). Astra #45 fixes the
default GM band at 0.95–1.35 Hz and requires real buffers at both endpoints
in E1. E2 can establish a full-window failure from a certified interior rebound.
The 100 mK test at alpha 0.05 concerns temperature rebound. It establishes
no resolution bandwidth for Q.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import signal, sparse, stats

# =============================================================================
# Frozen Astra #38 Passport & Operator Constants (SI units: K, s, Hz)
# =============================================================================

DEFAULT_FS_HZ: float = 8.0
RMAX_RULE_ID = "astra38_blackman_6p75s_8hz_convex_contrasts_astra45"
DEFAULT_PROTOCOL: Literal["E1", "E2"] = "E1"
DEFAULT_IRREGULAR_CORRECTION: Literal["auto"] = "auto"
DEFAULT_WINDOW_DUR_S: float = 6.75
DEFAULT_HALF_WIN_S: float = 0.5 * DEFAULT_WINDOW_DUR_S  # 3.375 s
DEFAULT_RIDGE_EPS: float = 0.01  # 1 / lambda with lambda = 100
DEFAULT_F_BAND_HZ: tuple[float, float] = (0.95, 1.35)
DEFAULT_F_GRID_STEP_HZ: float = 0.001
DEFAULT_HARMONICS: tuple[int, ...] = (1, 2, 3)

# Conservative fixed noise & harmonic passport (ZERO oracle scenario access!)
PASSPORT_SIGMA_WHITE_K: float = 0.003
PASSPORT_SIGMA_OU_K: float = 0.007
PASSPORT_TAU_OU_S: float = 20.0
PASSPORT_A_GM_SUM_K: float = 0.035  # A_1 + A_2 + A_3 <= 35 mK
PASSPORT_HORIZON_S: float = 7200.0
PASSPORT_ALPHA: float = 0.05
PASSPORT_TOL_K: float = 0.10

# Verified local convex contrast parameters (Astra #38 §5)
CONTRAST_BASE_LO_S: float = 300.0
CONTRAST_BASE_HI_S: float = 35.0
CONTRAST_LAG_SHORT_S: float = 8.0
CONTRAST_LAG_MED_S: float = 16.0
CONTRAST_FACTORS: tuple[float, float, float] = (0.44, 0.60, 0.65)  # (a_8, a_16, a_B)

# Pre-calibrated full-range quantile q = 52.7 mK (N=16384, exact binomial rank 15675, mult=3)
CALIBRATED_Q_FULL_RANGE_K: float = 0.0527
MAX_QUALIFIED_GAP_S: float = 0.254


def rmax_protocol_manifest(mode: Literal["E1", "E2"] = DEFAULT_PROTOCOL) -> dict[str, Any]:
    """Canonical identity of the dispatcher's calibrated Blackman rule."""
    if mode not in ("E1", "E2"):
        raise ValueError(f"unsupported Blackman protocol: {mode}")
    return {
        "rmax_rule_id": RMAX_RULE_ID,
        "mode": mode,
        "fs_hz": DEFAULT_FS_HZ,
        "window_dur_s": DEFAULT_WINDOW_DUR_S,
        "required_buffer_s": DEFAULT_HALF_WIN_S,
        "f_band_hz": DEFAULT_F_BAND_HZ,
        "f_grid_step_hz": DEFAULT_F_GRID_STEP_HZ,
        "harmonics": DEFAULT_HARMONICS,
        "a_gm_sum_k": PASSPORT_A_GM_SUM_K,
        "alpha": PASSPORT_ALPHA,
        "q_k": CALIBRATED_Q_FULL_RANGE_K,
        "tol_k": PASSPORT_TOL_K,
        "horizon_s": PASSPORT_HORIZON_S,
        "max_qualified_gap_s": MAX_QUALIFIED_GAP_S,
        "correct_irregular": DEFAULT_IRREGULAR_CORRECTION,
        "ridge_eps": DEFAULT_RIDGE_EPS,
        "contrast_base_lo_s": CONTRAST_BASE_LO_S,
        "contrast_base_hi_s": CONTRAST_BASE_HI_S,
        "contrast_lag_short_s": CONTRAST_LAG_SHORT_S,
        "contrast_lag_med_s": CONTRAST_LAG_MED_S,
        "contrast_factors": CONTRAST_FACTORS,
    }


def nominal_blackman_second_moment_s2(
    fs_hz: float = DEFAULT_FS_HZ,
    window_dur_s: float = DEFAULT_WINDOW_DUR_S,
) -> float:
    """Exact nominal second moment `mu_2^0` [s^2] of the centered Blackman kernel."""
    half_n = round(0.5 * fs_hz * window_dur_s)
    tu = np.arange(-half_n, half_n + 1, dtype=np.float64) / fs_hz
    a = 2.0 * math.pi * tu / window_dur_s
    w0 = np.clip(0.42 + 0.50 * np.cos(a) + 0.08 * np.cos(2.0 * a), 0.0, None)
    return float((w0 @ (tu * tu)) / float(np.sum(w0)))


def correction_frequencies_hz(
    f_band_hz: tuple[float, float] = DEFAULT_F_BAND_HZ,
    harmonics: tuple[int, ...] = DEFAULT_HARMONICS,
) -> np.ndarray:
    """Astra #38 §3 harmonic basis frequencies `h * linspace(f_lo, f_hi, 2*h + 3)`."""
    f_lo, f_hi = float(f_band_hz[0]), float(f_band_hz[1])
    return np.concatenate(
        [np.linspace(f_lo, f_hi, 2 * h + 3, dtype=np.float64) * h for h in harmonics]
    )


@dataclass(frozen=True)
class BlackmanOperator:
    """Sparse row-wise representation of linear filter `W` mapping sample stream to centers.

    Each row `i` covers global sample indices `[row_lo[i], row_hi[i])` with weights packed in
    `row_weights[i]` (1D float64 array of length `row_hi[i] - row_lo[i]`). Storing variable-width
    rows avoids forcing fixed-stride grids while preserving exact `O(n * m_win)` speed.
    """

    sample_times_s: np.ndarray
    good_mask: np.ndarray
    centers_s: np.ndarray
    row_lo: np.ndarray
    row_hi: np.ndarray
    row_weights: list[np.ndarray]
    row_valid: np.ndarray
    is_interior: np.ndarray
    row_max_gap_s: np.ndarray
    row_norm_ratio: np.ndarray
    window_dur_s: float
    fs_hz: float
    mu2_nom_s2: float
    fosd_max_violation: float
    max_weight_sum_err: float
    min_weight: float
    max_masked_weight: float
    n_irregular_corrected: int
    has_unqualified_gaps: bool
    max_observed_gap_s: float
    _csr_mat: sparse.csr_matrix

    def apply(self, values: np.ndarray) -> np.ndarray:
        """Apply linear operator `W @ values` via C-speed CSR SpMV (`O(n * m_win)`)."""
        vals = np.asarray(values, dtype=np.float64)
        if vals.shape != self.sample_times_s.shape:
            raise ValueError(f"values shape {vals.shape} != sample_times shape {self.sample_times_s.shape}")
        out = np.asarray(self._csr_mat @ vals, dtype=np.float64)
        if not bool(np.all(self.row_valid)):
            out = np.where(self.row_valid, out, math.nan)
        return out

    def apply_dense_matrix(self) -> np.ndarray:
        """Materialize dense `(n_rows, n_samples)` matrix (for small-grid unit tests & verification)."""
        return np.asarray(self._csr_mat.toarray(), dtype=np.float64)


def _ridge_correct_row(
    w0: np.ndarray,
    u: np.ndarray,
    mask: np.ndarray,
    freqs_hz: np.ndarray,
    mu2_nom: float,
    ridge_eps: float,
) -> np.ndarray:
    """Astra #38 §3 deterministic ridge correction for one irregular/gapped row."""
    x = (2.0 * math.pi) * u[:, None] * freqs_hz[None, :]
    a_mat = np.concatenate(
        (
            np.cos(x),
            np.sin(x),
            (2.0 * u)[:, None],
            (u * u - mu2_nom)[:, None],
        ),
        axis=1,
    )
    wa = a_mat * w0[:, None]
    rhs = np.sum(wa, axis=0)
    gram = a_mat.T @ wa
    gram[np.diag_indices_from(gram)] += ridge_eps
    sol = np.linalg.solve(gram, rhs)
    v = w0 - wa @ sol
    v = np.where(mask, np.maximum(v, 0.0), 0.0)
    s = float(np.sum(v))
    if s > 1e-12:
        return v / s
    s0 = float(np.sum(w0))
    return (w0 / s0) if s0 > 1e-12 else np.zeros_like(w0)


def _check_row_is_strictly_regular(
    u: np.ndarray,
    mask: np.ndarray,
    fs_hz: float,
    half_win_s: float,
) -> bool:
    """True iff row matches exact unmasked regular grid `(-half_n..+half_n)/fs_hz`."""
    half_n = round(fs_hz * half_win_s)
    exp_len = 2 * half_n + 1
    if u.size != exp_len or not bool(np.all(mask)):
        return False
    u_exp = np.arange(-half_n, half_n + 1, dtype=np.float64) / fs_hz
    return float(np.max(np.abs(u - u_exp))) <= 1e-9


def build_blackman_operator(
    sample_times_s: np.ndarray,
    *,
    good_mask: np.ndarray | None = None,
    centers_s: np.ndarray | None = None,
    window_dur_s: float = DEFAULT_WINDOW_DUR_S,
    fs_hz: float = DEFAULT_FS_HZ,
    f_band_hz: tuple[float, float] = DEFAULT_F_BAND_HZ,
    harmonics: tuple[int, ...] = DEFAULT_HARMONICS,
    ridge_eps: float = DEFAULT_RIDGE_EPS,
    correct_irregular: Literal["auto", "always", "never"] = "auto",
    apply_monotone_projection: bool = True,
    max_qualified_gap_s: float = MAX_QUALIFIED_GAP_S,
) -> BlackmanOperator:
    """Build exact Astra #38 §3 Blackman 6.75 s operator `W` on arbitrary conversion timestamps."""
    t_samp = np.asarray(sample_times_s, dtype=np.float64)
    if t_samp.ndim != 1 or t_samp.size < 2:
        raise ValueError("sample_times_s must be a 1D array with at least 2 timestamps")
    if not bool(np.all(np.isfinite(t_samp))):
        raise ValueError("sample_times_s contains non-finite timestamps")
    if not bool(np.all(np.diff(t_samp) > 0.0)):
        raise ValueError("sample_times_s must be strictly increasing (unique physical conversion times)")

    n_samp = int(t_samp.size)
    if good_mask is None:
        mask = np.ones(n_samp, dtype=bool)
    else:
        mask = np.asarray(good_mask, dtype=bool)
        if mask.shape != t_samp.shape:
            raise ValueError("good_mask shape mismatch")

    half_win = 0.5 * float(window_dur_s)
    mu2_nom = nominal_blackman_second_moment_s2(fs_hz=fs_hz, window_dur_s=window_dur_s)
    freqs = correction_frequencies_hz(f_band_hz=f_band_hz, harmonics=harmonics)

    t_first = float(t_samp[0])
    t_last = float(t_samp[-1])
    if centers_s is None:
        dt_c = 1.0 / float(fs_hz)
        n_c = max(1, math.floor((t_last - t_first) / dt_c + 1e-9) + 1)
        c_arr = t_first + np.arange(n_c, dtype=np.float64) * dt_c
        c_arr = c_arr[c_arr <= t_last + 1e-9]
    else:
        c_arr = np.asarray(centers_s, dtype=np.float64)
        if c_arr.ndim != 1 or c_arr.size == 0:
            raise ValueError("centers_s must be a non-empty 1D array")
        if not bool(np.all(np.isfinite(c_arr))):
            raise ValueError("centers_s contains non-finite values")
        if c_arr.size >= 2 and not bool(np.all(np.diff(c_arr) > 0.0)):
            raise ValueError("centers_s must be strictly increasing")

    n_rows = int(c_arr.size)
    row_lo = np.searchsorted(t_samp, c_arr - half_win - 1e-12, side="left")
    row_hi = np.searchsorted(t_samp, c_arr + half_win + 1e-12, side="right")
    good_times = t_samp[mask]
    if good_times.size:
        is_interior = (
            (c_arr - good_times[0] >= half_win - 1e-9)
            & (good_times[-1] - c_arr >= half_win - 1e-9)
        )
    else:
        is_interior = np.zeros(n_rows, dtype=bool)

    row_valid = np.zeros(n_rows, dtype=bool)
    row_max_gap = np.zeros(n_rows, dtype=np.float64)
    row_w0_l2 = np.zeros(n_rows, dtype=np.float64)
    w_tilde_list: list[np.ndarray] = []
    n_corr = 0

    for i in range(n_rows):
        lo = int(row_lo[i])
        hi = int(row_hi[i])
        if hi <= lo:
            w_tilde_list.append(np.empty(0, dtype=np.float64))
            row_max_gap[i] = window_dur_s
            continue
        seg_t = t_samp[lo:hi]
        seg_m = mask[lo:hi]
        u = seg_t - float(c_arr[i])
        a = (2.0 * math.pi / window_dur_s) * u
        k_raw = np.clip(0.42 + 0.50 * np.cos(a) + 0.08 * np.cos(2.0 * a), 0.0, None)
        k_masked = np.where(seg_m & (np.abs(u) <= half_win + 1e-12), k_raw, 0.0)
        s0 = float(np.sum(k_masked))
        if s0 <= 1e-15:
            w_tilde_list.append(np.zeros(hi - lo, dtype=np.float64))
            row_max_gap[i] = window_dur_s
            continue

        w0 = k_masked / s0
        row_w0_l2[i] = float(np.dot(w0, w0))
        row_valid[i] = True

        # Max gap between consecutive good samples inside the window (incl. boundary margins on interior rows)
        good_t = seg_t[seg_m]
        if good_t.size >= 2:
            gap_in = float(np.max(np.diff(good_t)))
            if bool(is_interior[i]):
                g_left = max(0.0, float(good_t[0]) - (float(c_arr[i]) - half_win))
                g_right = max(0.0, (float(c_arr[i]) + half_win) - float(good_t[-1]))
                row_max_gap[i] = max(gap_in, g_left, g_right)
            else:
                row_max_gap[i] = gap_in
        else:
            row_max_gap[i] = window_dur_s

        do_corr = False
        if correct_irregular == "always":
            do_corr = True
        elif correct_irregular == "auto":
            do_corr = not _check_row_is_strictly_regular(u, seg_m, fs_hz, half_win)

        if do_corr:
            w_c = _ridge_correct_row(w0, u, seg_m, freqs, mu2_nom, ridge_eps)
            n_corr += 1
            w_tilde_list.append(w_c)
        else:
            w_tilde_list.append(w0)

    # Exact O(n * m_win) cumulative monotone FOSD projection:
    # F_i(k) = min_{r <= i} G_r(k), w_{ik} = F_i(k) - F_i(k-1)
    # Automatically preserves W >= 0, W 1 = 1, and zero weights on masked samples!
    final_weights: list[np.ndarray] = []
    fosd_max_viol = 0.0
    if apply_monotone_projection:
        prev_lo = 0
        prev_hi = 0
        prev_f = np.empty(0, dtype=np.float64)
        has_prev = False
        for i in range(n_rows):
            if not row_valid[i]:
                final_weights.append(w_tilde_list[i])
                continue
            lo = int(row_lo[i])
            hi = int(row_hi[i])
            w_t = w_tilde_list[i]
            g_cur = np.clip(np.cumsum(w_t), 0.0, 1.0)
            g_cur[-1] = 1.0
            if has_prev:
                # Overlap of [lo, hi) with [prev_lo, prev_hi)
                ov_lo = max(lo, prev_lo)
                ov_hi = min(hi, prev_hi)
                if ov_lo < ov_hi:
                    g_cur[ov_lo - lo : ov_hi - lo] = np.minimum(
                        g_cur[ov_lo - lo : ov_hi - lo],
                        prev_f[ov_lo - prev_lo : ov_hi - prev_lo],
                    )
                # Ensure non-decreasing & last = 1.0 against float roundoff
                g_cur = np.maximum.accumulate(g_cur)
                g_cur[-1] = 1.0
                # Verify FOSD: F_i(k) <= F_{i-1}(k) on overlap
                if ov_lo < ov_hi:
                    viol = float(
                        np.max(
                            np.maximum(
                                0.0,
                                g_cur[ov_lo - lo : ov_hi - lo] - prev_f[ov_lo - prev_lo : ov_hi - prev_lo],
                            )
                        )
                    )
                    fosd_max_viol = max(fosd_max_viol, viol)
            w_proj = np.diff(g_cur, prepend=0.0)
            # Enforce exact mask zeroing & tiny negative roundoff cleanup
            seg_m = mask[lo:hi]
            w_proj = np.where(seg_m, np.maximum(w_proj, 0.0), 0.0)
            s_p = float(np.sum(w_proj))
            if s_p > 1e-12:
                w_proj /= s_p
            final_weights.append(w_proj)
            # Recompute exact projected CDF for next row
            prev_f = np.clip(np.cumsum(w_proj), 0.0, 1.0)
            prev_f[-1] = 1.0
            prev_lo = lo
            prev_hi = hi
            has_prev = True
    else:
        final_weights = w_tilde_list
        # Still measure FOSD violation for audit reporting
        prev_lo = 0
        prev_hi = 0
        prev_f = np.empty(0, dtype=np.float64)
        has_prev = False
        for i in range(n_rows):
            if not row_valid[i]:
                continue
            lo = int(row_lo[i])
            hi = int(row_hi[i])
            g_cur = np.clip(np.cumsum(final_weights[i]), 0.0, 1.0)
            g_cur[-1] = 1.0
            if has_prev:
                ov_lo = max(lo, prev_lo)
                ov_hi = min(hi, prev_hi)
                if ov_lo < ov_hi:
                    viol = float(
                        np.max(
                            np.maximum(
                                0.0,
                                g_cur[ov_lo - lo : ov_hi - lo] - prev_f[ov_lo - prev_lo : ov_hi - prev_lo],
                            )
                        )
                    )
                    fosd_max_viol = max(fosd_max_viol, viol)
            prev_f = g_cur
            prev_lo = lo
            prev_hi = hi
            has_prev = True

    # Post-condition verification (§3): W >= 0, W 1 = 1, masked weights == 0, norm ratios
    min_w = math.inf
    max_sum_err = 0.0
    max_masked_w = 0.0
    norm_ratios = np.ones(n_rows, dtype=np.float64)
    for i in range(n_rows):
        if not row_valid[i]:
            continue
        w_i = final_weights[i]
        lo = int(row_lo[i])
        hi = int(row_hi[i])
        min_w = min(min_w, float(np.min(w_i)))
        max_sum_err = max(max_sum_err, abs(float(np.sum(w_i)) - 1.0))
        seg_m = mask[lo:hi]
        if np.any(~seg_m):
            max_masked_w = max(max_masked_w, float(np.max(np.abs(w_i[~seg_m]))))
        if row_w0_l2[i] > 1e-18:
            norm_ratios[i] = math.sqrt(float(np.dot(w_i, w_i)) / row_w0_l2[i])

    max_obs_gap = float(np.max(np.diff(good_times))) if good_times.size >= 2 else window_dur_s
    has_unqual_gaps = bool(np.any(row_max_gap[row_valid] > max_qualified_gap_s + 1e-9)) if np.any(row_valid) else True

    # Build exact C-speed CSR matrix for arbitrary variable-width rows
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    for i in range(n_rows):
        indptr[i + 1] = indptr[i] + (int(row_hi[i] - row_lo[i]) if row_valid[i] else 0)
    nnz = int(indptr[-1])
    indices = np.empty(nnz, dtype=np.int64)
    data = np.empty(nnz, dtype=np.float64)
    for i in range(n_rows):
        if not row_valid[i]:
            continue
        p0 = int(indptr[i])
        p1 = int(indptr[i + 1])
        indices[p0:p1] = np.arange(int(row_lo[i]), int(row_hi[i]), dtype=np.int64)
        data[p0:p1] = final_weights[i]
    csr_mat = sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_samp), dtype=np.float64)

    return BlackmanOperator(
        sample_times_s=t_samp,
        good_mask=mask,
        centers_s=c_arr,
        row_lo=row_lo,
        row_hi=row_hi,
        row_weights=final_weights,
        row_valid=row_valid,
        is_interior=is_interior,
        row_max_gap_s=row_max_gap,
        row_norm_ratio=norm_ratios,
        window_dur_s=float(window_dur_s),
        fs_hz=float(fs_hz),
        mu2_nom_s2=mu2_nom,
        fosd_max_violation=fosd_max_viol,
        max_weight_sum_err=max_sum_err,
        min_weight=min_w if math.isfinite(min_w) else 0.0,
        max_masked_weight=max_masked_w,
        n_irregular_corrected=n_corr,
        has_unqualified_gaps=has_unqual_gaps,
        max_observed_gap_s=max_obs_gap,
        _csr_mat=csr_mat,
    )


# =============================================================================
# 2. Exact Per-Row Harmonic Interference Envelope b_i (Astra #38 §4)
# =============================================================================


def compute_harmonic_bounds(
    op: BlackmanOperator,
    *,
    a_gm_sum_k: float = PASSPORT_A_GM_SUM_K,
    a_harmonics_k: tuple[float, float, float] | None = None,
    f_band_hz: tuple[float, float] = DEFAULT_F_BAND_HZ,
    df_hz: float = DEFAULT_F_GRID_STEP_HZ,
    harmonics: tuple[int, ...] = DEFAULT_HARMONICS,
    timestamp_err_s: float = 0.0,
    max_freq_drift_hz_per_s: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute exact per-row harmonic residual bound `b_i` [K] on `[f_lo, f_hi]` with `eps_{ih}`.

    When `a_harmonics_k is None`, uses the unified sum-budget formula (Astra #38 §4):
        `b_i = A_sum * max_{h in harmonics} sup_{f in F} (|H_{ih}(f)| + eps_{ih} + dphi_{ih})`
    When `a_harmonics_k` is provided, uses:
        `b_i = sup_{f in F} sum_{h} A_h * (|H_{ih}(f)| + eps_{ih} + dphi_{ih})`.
    """
    f_lo, f_hi = float(f_band_hz[0]), float(f_band_hz[1])
    n_f = round((f_hi - f_lo) / df_hz) + 1
    f_grid = np.linspace(f_lo, f_hi, n_f, dtype=np.float64)
    df_eff = float(f_grid[1] - f_grid[0]) if n_f > 1 else df_hz
    n_h = len(harmonics)
    omega = (2.0 * math.pi) * np.concatenate([f_grid * h for h in harmonics])  # shape (n_h * n_f,)
    h_arr = np.asarray(harmonics, dtype=np.float64)
    eps_coeff = ((2.0 * math.pi * df_eff) ** 2 / 8.0) * (h_arr * h_arr)

    n_rows = int(op.centers_s.size)
    b_out = np.full(n_rows, math.inf, dtype=np.float64)
    max_h_by_harm = np.zeros(n_h, dtype=np.float64)

    # Deduplicate identical regular rows via fast cache key (exact for regular grids -> <1 ms!)
    half_n = round(0.5 * op.fs_hz * op.window_dur_s)
    u_nom = np.arange(-half_n, half_n + 1, dtype=np.float64) / op.fs_hz
    phi_nom = omega[:, None] * u_nom[None, :]
    c_nom = np.cos(phi_nom)
    s_nom = np.sin(phi_nom)
    max_omega = float(np.max(omega))
    exp_len = int(u_nom.size)

    regular_cache_b: float | None = None
    regular_cache_h: np.ndarray | None = None
    regular_cache_weights: np.ndarray | None = None

    # Partition valid rows into: (1) exact regular unmasked, (2) small-jitter same-len (Taylor6), (3) general exact
    small_jitter_idx: list[int] = []
    general_idx: list[int] = []
    for i in range(n_rows):
        if not op.row_valid[i]:
            continue
        lo = int(op.row_lo[i])
        hi = int(op.row_hi[i])
        u = op.sample_times_s[lo:hi] - float(op.centers_s[i])
        w = op.row_weights[i]
        if u.size == exp_len:
            dv_max = float(np.max(np.abs(u - u_nom)))
            if (
                dv_max == 0.0
                and bool(np.all(op.good_mask[lo:hi]))
                and (regular_cache_weights is None or np.array_equal(w, regular_cache_weights))
            ):
                if regular_cache_b is None:
                    regular_cache_weights = w
                    re_v = c_nom @ w
                    im_v = s_nom @ w
                    h_mag = np.hypot(re_v, im_v).reshape(n_h, n_f)
                    v2 = float(np.dot(w, u * u))
                    h_tot = h_mag + (eps_coeff * v2)[:, None]
                    if timestamp_err_s > 0.0 or max_freq_drift_hz_per_s > 0.0:
                        for hi_idx, h_val in enumerate(harmonics):
                            dphi = (
                                2.0 * math.pi * h_val * f_hi * timestamp_err_s
                                + math.pi * h_val * max_freq_drift_hz_per_s * (u * u)
                            )
                            h_tot[hi_idx] += float(np.dot(w, np.minimum(2.0, dphi)))
                    regular_cache_h = np.max(h_tot, axis=1)
                    if a_harmonics_k is None:
                        regular_cache_b = float(a_gm_sum_k * float(np.max(regular_cache_h)))
                    else:
                        a_vec = np.asarray(a_harmonics_k, dtype=np.float64)
                        regular_cache_b = float(np.max(a_vec @ h_tot))
                b_out[i] = regular_cache_b
                if regular_cache_h is not None:
                    max_h_by_harm = np.maximum(max_h_by_harm, regular_cache_h)
                continue
            if dv_max * max_omega <= 0.25:
                small_jitter_idx.append(i)
                continue
        general_idx.append(i)

    # Batch order-6 exact Taylor evaluation for small-jitter rows (remainder <= (0.25)^7 / 5040 = 1.2e-8!)
    if small_jitter_idx:
        sj_arr = np.asarray(small_jitter_idx, dtype=np.int64)
        w_mat = np.vstack([op.row_weights[i] for i in sj_arr])
        u_mat = np.vstack(
            [op.sample_times_s[int(op.row_lo[i]) : int(op.row_hi[i])] - float(op.centers_s[i]) for i in sj_arr]
        )
        v_mat = u_mat - u_nom[None, :]
        v2_all = np.sum(w_mat * (u_mat * u_mat), axis=1)
        rem_all = (np.max(np.abs(v_mat), axis=1) * max_omega) ** 7 / 5040.0
        trig_re = (c_nom, -s_nom, -c_nom, s_nom)
        trig_im = (s_nom, c_nom, -s_nom, -c_nom)
        omega_pows = [omega**ell for ell in range(1, 7)]
        for start in range(0, sj_arr.size, 512):
            end = min(start + 512, sj_arr.size)
            sl_w = w_mat[start:end]
            sl_v = v_mat[start:end]
            r = sl_w.copy()
            re_m = r @ c_nom.T
            im_m = r @ s_nom.T
            for ell in range(1, 7):
                r = r * (sl_v / ell)
                opw = omega_pows[ell - 1][:, None]
                re_m += r @ (trig_re[ell % 4] * opw).T
                im_m += r @ (trig_im[ell % 4] * opw).T
            h_mag = np.hypot(re_m, im_m).reshape(end - start, n_h, n_f)
            h_tot = h_mag + (v2_all[start:end, None, None] * eps_coeff[None, :, None]) + rem_all[start:end, None, None]
            if timestamp_err_s > 0.0 or max_freq_drift_hz_per_s > 0.0:
                sl_u = u_mat[start:end]
                for hi_idx, h_val in enumerate(harmonics):
                    dphi = (
                        2.0 * math.pi * h_val * f_hi * timestamp_err_s
                        + math.pi * h_val * max_freq_drift_hz_per_s * (sl_u * sl_u)
                    )
                    h_tot[:, hi_idx, :] += np.sum(sl_w * np.minimum(2.0, dphi), axis=1)[:, None]
            h_max_row = np.max(h_tot, axis=2)
            max_h_by_harm = np.maximum(max_h_by_harm, np.max(h_max_row, axis=0))
            if a_harmonics_k is None:
                b_sl = a_gm_sum_k * np.max(h_max_row, axis=1)
            else:
                a_vec = np.asarray(a_harmonics_k, dtype=np.float64)
                b_sl = np.max(np.einsum("h,rhf->rf", a_vec, h_tot), axis=1)
            b_out[sj_arr[start:end]] = b_sl

    # Direct exact complex-exponential evaluation for arbitrary truncated/gapped/general rows
    for i in general_idx:
        lo = int(op.row_lo[i])
        hi = int(op.row_hi[i])
        u = op.sample_times_s[lo:hi] - float(op.centers_s[i])
        w = op.row_weights[i]
        phi = omega[:, None] * u[None, :]
        re_v = np.cos(phi) @ w
        im_v = np.sin(phi) @ w
        h_mag = np.hypot(re_v, im_v).reshape(n_h, n_f)
        v2 = float(np.dot(w, u * u))
        h_tot = h_mag + (eps_coeff * v2)[:, None]
        if timestamp_err_s > 0.0 or max_freq_drift_hz_per_s > 0.0:
            for hi_idx, h_val in enumerate(harmonics):
                dphi = (
                    2.0 * math.pi * h_val * f_hi * timestamp_err_s
                    + math.pi * h_val * max_freq_drift_hz_per_s * (u * u)
                )
                h_tot[hi_idx] += float(np.dot(w, np.minimum(2.0, dphi)))
        h_row_max = np.max(h_tot, axis=1)
        max_h_by_harm = np.maximum(max_h_by_harm, h_row_max)
        if a_harmonics_k is None:
            b_out[i] = float(a_gm_sum_k * float(np.max(h_row_max)))
        else:
            a_vec = np.asarray(a_harmonics_k, dtype=np.float64)
            b_out[i] = float(np.max(a_vec @ h_tot))

    valid_b = b_out[op.row_valid]
    int_b = b_out[op.row_valid & op.is_interior]
    meta = {
        "f_band_hz": [f_lo, f_hi],
        "df_hz": df_eff,
        "harmonics": list(harmonics),
        "a_gm_sum_k": a_gm_sum_k,
        "max_h_by_harmonic": [float(x) for x in max_h_by_harm],
        "b_max_all_mk": float(np.max(valid_b) * 1e3) if valid_b.size else None,
        "b_median_all_mk": float(np.median(valid_b) * 1e3) if valid_b.size else None,
        "b_max_interior_mk": float(np.max(int_b) * 1e3) if int_b.size else None,
        "b_median_interior_mk": float(np.median(int_b) * 1e3) if int_b.size else None,
    }
    return b_out, meta


# =============================================================================
# 3. Fast O(n) Global & Local Convex Contrasts (C_8, C_16, C_B) + (L, U)
# =============================================================================


@dataclass(frozen=True)
class ContrastIndexMap:
    """Precomputed `O(n)` index lookup for baseline `B_j` and lags `8 s`, `16 s`."""

    base_lo: np.ndarray
    base_hi: np.ndarray
    base_valid: np.ndarray
    idx_lag8: np.ndarray
    lag8_valid: np.ndarray
    idx_lag16: np.ndarray
    lag16_valid: np.ndarray


def build_contrast_index_map(
    centers_s: np.ndarray,
    *,
    base_lo_s: float = CONTRAST_BASE_LO_S,
    base_hi_s: float = CONTRAST_BASE_HI_S,
    lag8_s: float = CONTRAST_LAG_SHORT_S,
    lag16_s: float = CONTRAST_LAG_MED_S,
    lag_tol_s: float = 0.0626,
) -> ContrastIndexMap:
    """Precompute exact index bounds for `B_j` (`[s_j - 300, s_j - 35)`) and lags `8 s`, `16 s`."""
    c = np.asarray(centers_s, dtype=np.float64)
    n = int(c.size)
    if n == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_b = np.empty(0, dtype=bool)
        return ContrastIndexMap(empty_i, empty_i, empty_b, empty_i, empty_b, empty_i, empty_b)

    t0 = float(c[0])
    b_lo = np.searchsorted(c, c - base_lo_s - 1e-9, side="left")
    b_hi = np.searchsorted(c, c - base_hi_s - 1e-9, side="left")
    b_valid = (c - t0 >= base_lo_s - 1e-9) & (b_hi > b_lo)

    def _match_lag(lag_s: float) -> tuple[np.ndarray, np.ndarray]:
        target = c - lag_s
        pos = np.searchsorted(c, target, side="left")
        pos_l = np.clip(pos - 1, 0, n - 1)
        pos_r = np.clip(pos, 0, n - 1)
        d_l = np.abs(c[pos_l] - target)
        d_r = np.abs(c[pos_r] - target)
        best = np.where(d_l <= d_r, pos_l, pos_r)
        best_d = np.minimum(d_l, d_r)
        ok = (best < np.arange(n)) & (best_d <= lag_tol_s)
        return best.astype(np.int64), ok

    idx8, ok8 = _match_lag(lag8_s)
    idx16, ok16 = _match_lag(lag16_s)
    return ContrastIndexMap(
        base_lo=b_lo,
        base_hi=b_hi,
        base_valid=b_valid,
        idx_lag8=idx8,
        lag8_valid=ok8 & b_valid,
        idx_lag16=idx16,
        lag16_valid=ok16 & b_valid,
    )


def compute_contrasts_fast(
    y: np.ndarray,
    b: np.ndarray,
    cmap: ContrastIndexMap,
    *,
    q_k: float,
    contrast_factors: tuple[float, float, float] = CONTRAST_FACTORS,
) -> dict[str, Any]:
    """Exact `O(n)` global `(L_0, U)` and local convex contrasts `(C_8, C_16, C_B)` (Astra #38 §5)."""
    y_a = np.asarray(y, dtype=np.float64)
    b_a = np.asarray(b, dtype=np.float64)
    n = int(y_a.size)
    if n < 2:
        return {
            "r_max_raw_smoothed_k": 0.0,
            "l0_global_k": 0.0,
            "l_c8_k": 0.0,
            "l_c16_k": 0.0,
            "l_cb_k": 0.0,
            "l_total_k": 0.0,
            "u_total_k": float("inf"),
            "max_abs_c8_k": 0.0,
            "max_abs_c16_k": 0.0,
            "max_abs_cb_k": 0.0,
            "full_range_k": 0.0,
        }

    # Global O(n) running minima
    run_min_y = np.minimum.accumulate(y_a)
    r_max_sm = float(np.max(y_a[1:] - run_min_y[:-1]))
    r_max_sm = max(0.0, r_max_sm)

    yp = y_a + b_a
    ym = y_a - b_a
    min_yp = np.minimum.accumulate(yp)
    min_ym = np.minimum.accumulate(ym)
    l0 = float(np.max(ym[1:] - min_yp[:-1])) - float(q_k)
    u_val = max(0.0, float(np.max(yp[1:] - min_ym[:-1])) + float(q_k))

    # Prefix sums for O(n) baseline B_j(Y) and B_j(b)
    cs_y = np.concatenate(([0.0], np.cumsum(y_a, dtype=np.float64)))
    cs_b = np.concatenate(([0.0], np.cumsum(b_a, dtype=np.float64)))
    a8, a16, ab = float(contrast_factors[0]), float(contrast_factors[1]), float(contrast_factors[2])

    l_c8 = -math.inf
    l_c16 = -math.inf
    l_cb = -math.inf
    max_abs_c8 = 0.0
    max_abs_c16 = 0.0
    max_abs_cb = 0.0

    if np.any(cmap.base_valid):
        jb = np.flatnonzero(cmap.base_valid)
        cnt_b = (cmap.base_hi[jb] - cmap.base_lo[jb]).astype(np.float64)
        base_y = (cs_y[cmap.base_hi[jb]] - cs_y[cmap.base_lo[jb]]) / cnt_b
        base_b = (cs_b[cmap.base_hi[jb]] - cs_b[cmap.base_lo[jb]]) / cnt_b
        cb_y = y_a[jb] - base_y
        cb_beta = b_a[jb] + base_b
        l_cb = float(np.max(cb_y - cb_beta - ab * q_k))
        max_abs_cb = float(np.max(np.abs(cb_y)))

    if np.any(cmap.lag8_valid):
        j8 = np.flatnonzero(cmap.lag8_valid)
        cnt8 = (cmap.base_hi[j8] - cmap.base_lo[j8]).astype(np.float64)
        base_y8 = (cs_y[cmap.base_hi[j8]] - cs_y[cmap.base_lo[j8]]) / cnt8
        base_b8 = (cs_b[cmap.base_hi[j8]] - cs_b[cmap.base_lo[j8]]) / cnt8
        i8 = cmap.idx_lag8[j8]
        c8_y = y_a[j8] - 0.75 * y_a[i8] - 0.25 * base_y8
        c8_beta = b_a[j8] + 0.75 * b_a[i8] + 0.25 * base_b8
        l_c8 = float(np.max(c8_y - c8_beta - a8 * q_k))
        max_abs_c8 = float(np.max(np.abs(c8_y)))

    if np.any(cmap.lag16_valid):
        j16 = np.flatnonzero(cmap.lag16_valid)
        cnt16 = (cmap.base_hi[j16] - cmap.base_lo[j16]).astype(np.float64)
        base_y16 = (cs_y[cmap.base_hi[j16]] - cs_y[cmap.base_lo[j16]]) / cnt16
        base_b16 = (cs_b[cmap.base_hi[j16]] - cs_b[cmap.base_lo[j16]]) / cnt16
        i16 = cmap.idx_lag16[j16]
        c16_y = y_a[j16] - 0.50 * y_a[i16] - 0.50 * base_y16
        c16_beta = b_a[j16] + 0.50 * b_a[i16] + 0.50 * base_b16
        l_c16 = float(np.max(c16_y - c16_beta - a16 * q_k))
        max_abs_c16 = float(np.max(np.abs(c16_y)))

    l_tot = max(0.0, l0, l_c8, l_c16, l_cb)
    return {
        "r_max_raw_smoothed_k": r_max_sm,
        "l0_global_k": max(0.0, l0),
        "l_c8_k": max(0.0, l_c8),
        "l_c16_k": max(0.0, l_c16),
        "l_cb_k": max(0.0, l_cb),
        "l_total_k": l_tot,
        "u_total_k": u_val,
        "max_abs_c8_k": max_abs_c8,
        "max_abs_c16_k": max_abs_c16,
        "max_abs_cb_k": max_abs_cb,
        "full_range_k": float(np.ptp(y_a)),
    }


def compute_contrasts_direct_naive(
    y: np.ndarray,
    b: np.ndarray,
    centers_s: np.ndarray,
    *,
    q_k: float,
    contrast_factors: tuple[float, float, float] = CONTRAST_FACTORS,
) -> dict[str, float]:
    """Direct `O(n^2)` reference oracle for unit-testing exact parity with `compute_contrasts_fast`."""
    y_a = np.asarray(y, dtype=np.float64)
    b_a = np.asarray(b, dtype=np.float64)
    c = np.asarray(centers_s, dtype=np.float64)
    n = int(y_a.size)
    a8, a16, ab = contrast_factors

    best_sm = 0.0
    best_l0 = -math.inf
    best_u = -math.inf
    for i in range(n):
        for j in range(i + 1, n):
            best_sm = max(best_sm, float(y_a[j] - y_a[i]))
            best_l0 = max(best_l0, float(y_a[j] - b_a[j] - (y_a[i] + b_a[i])))
            best_u = max(best_u, float(y_a[j] + b_a[j] - (y_a[i] - b_a[i])))

    t0 = float(c[0])
    best_c8 = -math.inf
    best_c16 = -math.inf
    best_cb = -math.inf
    for j in range(n):
        if c[j] - t0 < CONTRAST_BASE_LO_S - 1e-9:
            continue
        ib = [i for i in range(j) if CONTRAST_BASE_LO_S + 1e-9 >= (c[j] - c[i]) > CONTRAST_BASE_HI_S + 1e-9]
        if not ib:
            continue
        by = float(np.mean(y_a[ib]))
        bb = float(np.mean(b_a[ib]))
        best_cb = max(best_cb, float(y_a[j] - by - (b_a[j] + bb) - ab * q_k))

        i8 = int(np.argmin(np.abs(c[:j] - (c[j] - CONTRAST_LAG_SHORT_S))))
        if abs(c[i8] - (c[j] - CONTRAST_LAG_SHORT_S)) <= 0.0626:
            best_c8 = max(
                best_c8,
                float(y_a[j] - 0.75 * y_a[i8] - 0.25 * by - (b_a[j] + 0.75 * b_a[i8] + 0.25 * bb) - a8 * q_k),
            )
        i16 = int(np.argmin(np.abs(c[:j] - (c[j] - CONTRAST_LAG_MED_S))))
        if abs(c[i16] - (c[j] - CONTRAST_LAG_MED_S)) <= 0.0626:
            best_c16 = max(
                best_c16,
                float(y_a[j] - 0.50 * y_a[i16] - 0.50 * by - (b_a[j] + 0.50 * b_a[i16] + 0.50 * bb) - a16 * q_k),
            )

    l0 = best_l0 - q_k
    l_tot = max(0.0, l0, best_c8, best_c16, best_cb)
    u_tot = max(0.0, best_u + q_k)
    return {
        "r_max_raw_smoothed_k": best_sm,
        "l0_global_k": max(0.0, l0),
        "l_c8_k": max(0.0, best_c8),
        "l_c16_k": max(0.0, best_c16),
        "l_cb_k": max(0.0, best_cb),
        "l_total_k": l_tot,
        "u_total_k": u_tot,
    }


# =============================================================================
# 4. Exact Full-Range Joint Quantile Calibration (Astra #38 §5)
# =============================================================================


def _simulate_irregular_ou_white(
    sample_times_s: np.ndarray,
    *,
    sigma_white_k: float,
    sigma_ou_k: float,
    tau_ou_s: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Exact OU + white Gaussian process on arbitrary irregular sample timestamps `t_k`."""
    t = sample_times_s
    dt = np.diff(t, prepend=-math.inf)
    # Exact conditional variance: sigma_ou^2 * (1 - exp(-2*dt/tau))
    sd_innov = sigma_ou_k * np.sqrt(-np.expm1(-2.0 * dt / tau_ou_s))
    innov = rng.normal(size=t.size) * sd_innov
    # Fast exact O(n) IIR recurrence for irregular OU via rescaled exponential factor!
    dt_med = float(np.median(dt[1:])) if t.size > 1 else 0.125
    rho = math.exp(-dt_med / tau_ou_s)
    t_reg = t[0] + np.arange(t.size, dtype=np.float64) * dt_med
    # Check if jitter is small enough for rescaled lfilter (exp(-delta_t/tau) safe within [1e-6, 1e6])
    delta_t = t - t_reg
    if float(np.max(np.abs(delta_t))) / tau_ou_s < 5.0:
        phi_c = np.exp(-delta_t / tau_ou_s)
        ou = phi_c * signal.lfilter([1.0], [1.0, -rho], innov / phi_c)
    else:
        # Exact direct recurrence for arbitrary large gaps
        ou = np.empty(t.size, dtype=np.float64)
        ou[0] = innov[0]
        dec = np.exp(-np.diff(t) / tau_ou_s)
        for k in range(1, t.size):
            ou[k] = dec[k - 1] * ou[k - 1] + innov[k]
    return ou + rng.normal(0.0, sigma_white_k, size=t.size)


def calibrate_full_range_q(
    op: BlackmanOperator,
    *,
    row_indices: np.ndarray | None = None,
    n_cal: int = 1024,
    alpha: float = PASSPORT_ALPHA,
    delta_mc: float = 0.001,
    multiplicity: int = 1,
    sigma_white_k: float = PASSPORT_SIGMA_WHITE_K,
    sigma_ou_k: float = PASSPORT_SIGMA_OU_K,
    tau_ou_s: float = PASSPORT_TAU_OU_S,
    contrast_factors: tuple[float, float, float] = CONTRAST_FACTORS,
    seed: int = 38881,
) -> dict[str, Any]:
    """Calibrate joint full-range `Q(Z)` quantile `q` with exact binomial rank (Astra #38 §5)."""
    if type(n_cal) is not int or n_cal <= 0 or type(multiplicity) is not int or multiplicity <= 0:
        raise ValueError("n_cal and multiplicity must be positive integers")
    if not 0 < delta_mc < alpha < 1:
        raise ValueError("calibration requires 0 < delta_mc < alpha < 1")
    p_target = 1.0 - alpha + delta_mc
    rank_0based = int(stats.binom.ppf(1.0 - delta_mc / multiplicity, n_cal, p_target))
    if rank_0based >= n_cal:
        raise ValueError(f"insufficient n_cal={n_cal} for requested calibration rank {rank_0based + 1}")

    if row_indices is None:
        idx_keep = np.flatnonzero(op.row_valid & op.is_interior)
    else:
        idx_keep = np.asarray(row_indices, dtype=np.int64)
    if idx_keep.size < 2:
        raise ValueError("Need at least 2 valid rows for full-range calibration")

    centers = op.centers_s[idx_keep]
    cmap = build_contrast_index_map(centers)
    a8, a16, ab = float(contrast_factors[0]), float(contrast_factors[1]), float(contrast_factors[2])
    csr_sub = op._csr_mat[idx_keep]

    rng = np.random.default_rng(seed)
    q_samples = np.empty(n_cal, dtype=np.float64)
    jb = np.flatnonzero(cmap.base_valid)
    cnt_b = (cmap.base_hi[jb] - cmap.base_lo[jb]).astype(np.float64) if jb.size else np.empty(0)
    j8 = np.flatnonzero(cmap.lag8_valid)
    cnt8 = (cmap.base_hi[j8] - cmap.base_lo[j8]).astype(np.float64) if j8.size else np.empty(0)
    i8 = cmap.idx_lag8[j8] if j8.size else np.empty(0, dtype=np.int64)
    j16 = np.flatnonzero(cmap.lag16_valid)
    cnt16 = (cmap.base_hi[j16] - cmap.base_lo[j16]).astype(np.float64) if j16.size else np.empty(0)
    i16 = cmap.idx_lag16[j16] if j16.size else np.empty(0, dtype=np.int64)

    for k in range(n_cal):
        z_raw = _simulate_irregular_ou_white(
            op.sample_times_s,
            sigma_white_k=sigma_white_k,
            sigma_ou_k=sigma_ou_k,
            tau_ou_s=tau_ou_s,
            rng=rng,
        )
        z_sm = np.asarray(csr_sub @ z_raw, dtype=np.float64)
        val = float(np.ptp(z_sm))
        if jb.size:
            cs = np.concatenate(([0.0], np.cumsum(z_sm, dtype=np.float64)))
            base_b = (cs[cmap.base_hi[jb]] - cs[cmap.base_lo[jb]]) / cnt_b
            val = max(val, float(np.max(np.abs(z_sm[jb] - base_b))) / ab)
            if j8.size:
                base_8 = (cs[cmap.base_hi[j8]] - cs[cmap.base_lo[j8]]) / cnt8
                val = max(val, float(np.max(np.abs(z_sm[j8] - 0.75 * z_sm[i8] - 0.25 * base_8))) / a8)
            if j16.size:
                base_16 = (cs[cmap.base_hi[j16]] - cs[cmap.base_lo[j16]]) / cnt16
                val = max(val, float(np.max(np.abs(z_sm[j16] - 0.50 * z_sm[i16] - 0.50 * base_16))) / a16)
        q_samples[k] = val

    q_samples.sort()
    q_raw_k = float(q_samples[rank_0based])
    q_ceil_0p1mk_k = math.ceil(q_raw_k * 1e4) / 1e4
    return {
        "n_cal": int(n_cal),
        "alpha": float(alpha),
        "delta_mc": float(delta_mc),
        "multiplicity": int(multiplicity),
        "rank_1based": int(rank_0based + 1),
        "q_raw_mk": round(q_raw_k * 1e3, 4),
        "q_ceil_mk": round(q_ceil_0p1mk_k * 1e3, 4),
        "q_k": q_ceil_0p1mk_k,
        "q95_empirical_mk": round(float(np.quantile(q_samples, 1.0 - alpha)) * 1e3, 4),
        "seed": int(seed),
    }


# =============================================================================
# 5. End-to-End Evaluator API (Panel C v2 & Dispatcher Entrypoint)
# =============================================================================


def _compute_raw_drawup_k(vals: np.ndarray) -> float:
    """Exact `max_{i < j}(vals[j] - vals[i])` in `O(n)`."""
    if vals.size < 2:
        return 0.0
    run_min = np.minimum.accumulate(vals)
    return max(0.0, float(np.max(vals[1:] - run_min[:-1])))


def evaluate_rmax_blackman_v2(
    sample_times_s: np.ndarray,
    sample_vals_k: np.ndarray,
    *,
    good_mask: np.ndarray | None = None,
    t_eval_start_s: float | None = None,
    t_eval_end_s: float | None = None,
    truth_times_s: np.ndarray | None = None,
    truth_vals_k: np.ndarray | None = None,
    protocol: Literal["E1", "E2"] = DEFAULT_PROTOCOL,
    fs_hz: float = DEFAULT_FS_HZ,
    window_dur_s: float = DEFAULT_WINDOW_DUR_S,
    q_k: float = CALIBRATED_Q_FULL_RANGE_K,
    tol_k: float = PASSPORT_TOL_K,
    a_gm_sum_k: float = PASSPORT_A_GM_SUM_K,
    f_band_hz: tuple[float, float] = DEFAULT_F_BAND_HZ,
    correct_irregular: Literal["auto", "always", "never"] = DEFAULT_IRREGULAR_CORRECTION,
    max_qualified_gap_s: float = MAX_QUALIFIED_GAP_S,
) -> dict[str, Any]:
    """Evaluate the predeclared interval using Astra #45 protocol E1 or E2.

    E1 requires usable conversions extending 3.375 s beyond both endpoints.
    A failed E1 coverage check leaves the full result unresolved. In E2, a
    certified interior failure also fails the full interval. Otherwise the E2
    full result is unresolved. Truth inputs are optional post-estimation
    diagnostics and never affect either verdict.
    """
    if protocol not in ("E1", "E2"):
        raise ValueError(f"unsupported Blackman protocol: {protocol}")

    half = 0.5 * window_dur_s
    operator_parameters = rmax_protocol_manifest(protocol) | {
        "fs_hz": float(fs_hz),
        "window_dur_s": float(window_dur_s),
        "required_buffer_s": float(half),
        "f_band_hz": tuple(f_band_hz),
        "a_gm_sum_k": float(a_gm_sum_k),
        "q_k": float(q_k),
        "tol_k": float(tol_k),
        "max_qualified_gap_s": float(max_qualified_gap_s),
        "correct_irregular": correct_irregular,
    }
    report: dict[str, Any] = {
        "standard": RMAX_RULE_ID,
        "protocol": protocol,
        "operator_parameters": operator_parameters,
        "uses_oracle_noise": False,
        "tol_k": float(tol_k),
        "alpha": PASSPORT_ALPHA,
        "q_interior_k": float(q_k),
        "verdict": "UNRESOLVED",
        "verdict_full": "UNRESOLVED",
        "verdict_interior": "UNRESOLVED",
        "rmax_full_status": "UNRESOLVED",
        "rmax_interior_status": "UNRESOLVED",
        "full_qualified": False,
        "interior_qualified": False,
        "edge_mode": "no_interior_rows",
        "n_centers_full": 0,
        "n_centers_interior": 0,
    }

    def _unresolved(reason: str) -> dict[str, Any]:
        return {**report, "reason": reason, "full_unqualified_reason": reason}

    if (
        fs_hz != DEFAULT_FS_HZ
        or window_dur_s != DEFAULT_WINDOW_DUR_S
        or q_k != CALIBRATED_Q_FULL_RANGE_K
        or tol_k != PASSPORT_TOL_K
        or a_gm_sum_k != PASSPORT_A_GM_SUM_K
        or not 0.0 < max_qualified_gap_s <= MAX_QUALIFIED_GAP_S
        or f_band_hz != DEFAULT_F_BAND_HZ
        or correct_irregular != DEFAULT_IRREGULAR_CORRECTION
    ):
        return _unresolved("operator_parameters_outside_calibrated_passport")

    times = np.asarray(sample_times_s, dtype=np.float64)
    values = np.asarray(sample_vals_k, dtype=np.float64)
    if times.ndim != 1 or values.shape != times.shape:
        raise ValueError("sample_times_s and sample_vals_k must be matching 1D arrays")
    if not np.all(np.isfinite(times)):
        return _unresolved("nonfinite_timestamps")
    if not np.all(np.diff(times) > 0.0):
        return _unresolved("non_increasing_timestamps")
    mask = np.isfinite(values)
    if good_mask is not None:
        supplied_mask = np.asarray(good_mask, dtype=bool)
        if supplied_mask.shape != times.shape:
            raise ValueError("good_mask shape mismatch")
        mask &= supplied_mask
    if np.count_nonzero(mask) < 20:
        return _unresolved("insufficient_samples")

    start = float(times[0]) if t_eval_start_s is None else float(t_eval_start_s)
    end = float(times[-1]) if t_eval_end_s is None else float(t_eval_end_s)
    duration = end - start
    if not math.isfinite(duration) or duration <= 1e-9:
        return _unresolved("empty_or_nonfinite_eval_interval")
    if duration > PASSPORT_HORIZON_S + 1e-9:
        return _unresolved("eval_interval_exceeds_calibrated_horizon")

    # Preserve the physical end even when it is off the 0.125 s center grid.
    centers = start + np.arange(math.floor(duration * fs_hz) + 1, dtype=np.float64) / fs_hz
    centers = centers[centers <= end + 1e-9]
    last_floor = float(centers[-1])
    right_appended = end - last_floor > 1e-9
    if right_appended:
        centers = np.append(centers, end)
    else:
        centers[-1] = end

    good_times = times[mask]
    first_good, last_good = good_times[[0, -1]]
    buffered = (centers - half >= first_good) & (centers + half <= last_good)
    interior = centers[buffered]
    report["n_centers_planned"] = int(centers.size)
    report["n_truncated_edge_rows"] = int(centers.size - interior.size)
    report["eval_window_s"] = [start, end]
    endpoint_audit = {
        "required_buffer_s": half,
        "requested_start_s": start,
        "requested_end_s": end,
        "left_buffer_s": float(start - first_good),
        "right_buffer_s": float(last_good - end),
        "left_buffer_ok": bool(buffered[0]),
        "right_buffer_ok": bool(buffered[-1]),
        "right_floor_gap_s": max(0.0, end - last_floor),
        "right_endpoint_appended": right_appended,
        "explicit_right_endpoint_evaluated": False,
    }
    report["eval_endpoint_audit"] = endpoint_audit
    if interior.size < 2:
        return _unresolved("insufficient_buffered_centers")

    # Include the observed intervals that straddle the mathematical buffer
    # edges. Measuring from an edge to the next sample can hide a real gap.
    brackets_lo = np.searchsorted(good_times, interior[0] - half, side="right") - 1
    brackets_hi = np.searchsorted(good_times, interior[-1] + half, side="left")
    report["observation_support_s"] = [float(good_times[brackets_lo]), float(good_times[brackets_hi])]
    support_gap_s = float(np.max(np.diff(good_times[brackets_lo : brackets_hi + 1])))
    report["max_qualified_support_gap_s"] = support_gap_s

    # Truncated rows never enter the FOSD projection or any scientific contrast.
    op = build_blackman_operator(
        times,
        good_mask=mask,
        centers_s=interior,
        window_dur_s=window_dur_s,
        fs_hz=fs_hz,
        f_band_hz=f_band_hz,
        correct_irregular=correct_irregular,
        max_qualified_gap_s=max_qualified_gap_s,
    )
    idx = np.flatnonzero(op.row_valid & op.is_interior)
    actual_centers = interior[idx]
    report["n_centers_interior"] = int(idx.size)
    if idx.size < 2:
        return _unresolved("insufficient_valid_interior_rows")

    endpoint_audit["explicit_right_endpoint_evaluated"] = bool(actual_centers[-1] == end)
    b, b_meta = compute_harmonic_bounds(op, a_gm_sum_k=a_gm_sum_k, f_band_hz=f_band_hz)
    y = op.apply(np.where(mask, values, 0.0))
    contrasts = compute_contrasts_fast(y[idx], b[idx], build_contrast_index_map(actual_centers), q_k=q_k)
    lower = contrasts["l_total_k"]
    upper = contrasts["u_total_k"]
    has_unqualified_gaps = op.has_unqualified_gaps or support_gap_s > max_qualified_gap_s
    int_qualified = (
        idx.size == interior.size and not has_unqualified_gaps
        and math.isfinite(lower) and math.isfinite(upper)
    )
    verdict_int = "UNRESOLVED"
    if int_qualified:
        if lower > tol_k:
            verdict_int = "FAIL"
        elif upper <= tol_k:
            verdict_int = "PASS"

    if protocol == "E2":
        full_reason = "e2_interior_only"
    elif interior.size != centers.size:
        full_reason = "eval_window_endpoint_buffer_lt_3p375s"
    elif has_unqualified_gaps:
        full_reason = "gap_exceeds_qualified_limit"
    elif not int_qualified:
        full_reason = "invalid_planned_center"
    else:
        full_reason = None
    full_qualified = full_reason is None
    verdict_full = verdict_int if full_qualified or (protocol == "E2" and verdict_int == "FAIL") else "UNRESOLVED"

    # Truth is applied only once the measured result and its qualification are fixed.
    r_truth_raw: float | None = None
    r_truth_sm: float | None = None
    if truth_times_s is not None and truth_vals_k is not None:
        truth_t = np.asarray(truth_times_s, dtype=np.float64)
        truth_v = np.asarray(truth_vals_k, dtype=np.float64)
        inside = (truth_t >= start - 1e-9) & (truth_t <= end + 1e-9) & np.isfinite(truth_v)
        if np.count_nonzero(inside) >= 2:
            r_truth_raw = _compute_raw_drawup_k(truth_v[inside])
        if truth_t.size >= 2:
            truth_at_samples = np.interp(times, truth_t, truth_v)
            y_truth = op.apply(np.where(mask, truth_at_samples, 0.0))
            r_truth_sm = _compute_raw_drawup_k(y_truth[idx])

    return {
        **report,
        "verdict": "FAIL" if verdict_int == "FAIL" else verdict_full,
        "verdict_full": verdict_full,
        "verdict_interior": verdict_int,
        "rmax_full_status": verdict_full,
        "rmax_interior_status": verdict_int,
        "full_qualified": full_qualified,
        "interior_qualified": int_qualified,
        "full_unqualified_reason": full_reason,
        "edge_mode": "buffered_full" if interior.size == centers.size else "truncated_edges_present",
        "first_center_s": float(actual_centers[0]),
        "last_center_s": float(actual_centers[-1]),
        "n_centers_full": int(idx.size) if full_qualified else 0,
        "r_max_obs_full_k": contrasts["r_max_raw_smoothed_k"] if full_qualified else None,
        "l_full_k": lower if full_qualified else None,
        "u_full_k": upper if full_qualified else None,
        "r_max_obs_interior_k": contrasts["r_max_raw_smoothed_k"],
        "l_interior_k": lower,
        "u_interior_k": upper if math.isfinite(upper) else None,
        "interior_contrast_components_mk": {
            "l0_global": round(contrasts["l0_global_k"] * 1e3, 3),
            "l_c8": round(contrasts["l_c8_k"] * 1e3, 3),
            "l_c16": round(contrasts["l_c16_k"] * 1e3, 3),
            "l_cb": round(contrasts["l_cb_k"] * 1e3, 3),
        },
        "r_max_truth_raw_k": r_truth_raw,
        "r_max_truth_smoothed_k": r_truth_sm,
        "operator_audit": {
            "window_dur_s": op.window_dur_s,
            "fs_hz": op.fs_hz,
            "mu2_nom_s2": round(op.mu2_nom_s2, 9),
            "min_weight": op.min_weight,
            "max_weight_sum_err": op.max_weight_sum_err,
            "max_masked_weight": op.max_masked_weight,
            "fosd_max_violation": op.fosd_max_violation,
            "max_norm_ratio": float(np.max(op.row_norm_ratio[idx])),
            "n_irregular_corrected": op.n_irregular_corrected,
            "max_observed_gap_s": round(op.max_observed_gap_s, 6),
            "max_qualified_gap_s": max_qualified_gap_s,
            "has_unqualified_gaps": has_unqualified_gaps,
        },
        "harmonic_bound_meta": b_meta,
    }


evaluate_rmax_blackman = evaluate_rmax_blackman_v2
