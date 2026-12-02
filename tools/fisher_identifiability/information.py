"""Fisher information for the 12-parameter VTN mean model.

Mathematics only: no ODE, server, UKF, hardware or file I/O.  The parameter
order is the project one

    xi12 = [af, a2, log_G, Bf_W, N0_W, NT_W, h_W,
            T20_K, Tf0_K, bias_T2_K, bias_Tf_K, gain_P]

Indices 0..6 are physical; 7..11 are nuisance (initial temperatures, the two
observation offsets, the electrical gain).  The fixed measurement covariance is

    Sigma = white_sd^2 I + drift_sd^2 z z^T,   z = min((source_time + t)/9000 s, 1)

with one row per temperature sample (the T2/Tf rows are interleaved, so the
common drift is repeated for both channels automatically).  ``source_time`` is
the absolute timestamp of the local time origin, so ``source_time + t`` is the
absolute row time required by the protocol.  The saturation at 1 is the
inherited generator law ``uniform(-5,5) mK * min(time/9000, 1)``
(``COMMON_S = 150 min``); pass ``saturate=False`` for a pure linear ramp.  Whitening uses a rank-one inverse
square root and never forms the N x N covariance; it accepts a matrix
``(N, 12)`` or a vector ``(N,)`` (used for whitened residuals).

``analyze`` returns ``(info, arrays)``: ``info`` is the JSON-able diagnostic
report, ``arrays`` holds the matrices saved to ``information.npz``.
``information_kind`` is ``mean_only_conditional_covariance``: the FIM is
``J^T Sigma^-1 J`` with Sigma frozen at the anchor.  The covariance-derivative
term and the electrical white-input term are *not* included; results are
conditional on known input except the common gain.
"""
import numpy as np

XI_NAMES = ("af", "a2", "log_G", "Bf_W", "N0_W", "NT_W", "h_W",
            "T20_K", "Tf0_K", "bias_T2_K", "bias_Tf_K", "gain_P")
N_PARAMS = 12
PHYSICAL_INDEX = tuple(range(7))
NUISANCE_INDEX = tuple(range(7, 12))
WHITE_SD_K = 0.002                  # per temperature sample
DRIFT_SD_K = 0.005 / np.sqrt(3.0)   # uniform[-5,+5] mK as equal-variance Gaussian
DRIFT_RAMP_S = 9000.0
COLUMN_ABS_EPS = 1e-6               # dimensionless, scaled coordinates
TARGET_U_W = 0.05                   # diagnostic target, not a physics acceptance
NULL_EXACT_REL = 1e-8


def whiten(J, t, white_sd=WHITE_SD_K, drift_sd=DRIFT_SD_K, source_time=0.0,
           ramp_s=DRIFT_RAMP_S, saturate=True):
    """Return ``Sigma^-1/2 J`` without forming ``Sigma``.

    ``Sigma = white_sd^2 (I + lam u u^T)`` with ``u = z/||z||`` and
    ``lam = (drift_sd/white_sd)^2 ||z||^2``, hence

        ``(I + lam u u^T)^-1/2 = I - (1 - 1/sqrt(1+lam)) u u^T``.

    Applying it costs ``O(N * columns)`` and allocates no N x N array.  ``z`` uses
    the absolute row time ``source_time + t``, divided by the 9000 s ramp and
    clipped to 1 (``saturate=True``), matching the inherited generator
    ``uniform(-5,5) mK * min(time/9000, 1)``.  ``J`` may be ``(N, 12)`` or a
    plain ``(N,)`` vector of whitened residuals.
    """
    J = np.asarray(J, float)
    tt = np.asarray(t, float).ravel()
    if J.ndim == 1:
        vector = True
        if J.size != tt.size:
            raise ValueError("t must have one value per row of J")
        cols = J[:, None]
    elif J.ndim == 2:
        vector = False
        if tt.size != J.shape[0]:
            raise ValueError("t must have one value per row of J")
        cols = J
    else:
        raise ValueError("J must be one- or two-dimensional")
    if not np.isfinite(cols).all() or not np.isfinite(tt).all():
        raise ValueError("J and t must be finite")
    if not white_sd > 0.0 or not ramp_s > 0.0 or drift_sd < 0.0:
        raise ValueError("white_sd and ramp_s must be positive, drift_sd non-negative")
    z = (float(source_time) + tt) / float(ramp_s)
    if saturate:
        z = np.clip(z, 0.0, 1.0)
    zz = float(z @ z)
    if drift_sd == 0.0 or zz == 0.0:
        out = cols / white_sd
    else:
        lam = (float(drift_sd) / float(white_sd)) ** 2 * zz
        beta = 1.0 - 1.0 / np.sqrt(1.0 + lam)
        out = (cols - beta * np.outer(z, z @ cols) / zz) / white_sd
    return out[:, 0] if vector else out


def gaussian_KL(mu0, S0, mu1, S1):
    """KL(N(mu0,S0) || N(mu1,S1)) in nats, scalars or vectors/matrices.

    ``0.5 [ tr(S1^-1 S0) + d^T S1^-1 d - k + log(det S1 / det S0) ]``.
    A scalar (0-d) input is treated as k = 1.  Identical Gaussians give 0.
    """
    mu0 = np.atleast_1d(np.asarray(mu0, float))
    mu1 = np.atleast_1d(np.asarray(mu1, float))
    if mu0.size != mu1.size:
        raise ValueError("mu0 and mu1 must have the same size")
    k = mu0.size
    S0 = np.asarray(S0, float).reshape(k, k)
    S1 = np.asarray(S1, float).reshape(k, k)
    sign0, ld0 = np.linalg.slogdet(S0)
    sign1, ld1 = np.linalg.slogdet(S1)
    if sign0 <= 0.0 or sign1 <= 0.0:
        raise ValueError("S0 and S1 must be positive definite")
    np.linalg.cholesky(S0)
    np.linalg.cholesky(S1)
    d = mu1 - mu0
    tr = float(np.trace(np.linalg.solve(S1, S0)))
    quad = float(d @ np.linalg.solve(S1, d))
    logdet = float(ld1 - ld0)
    value = 0.5 * (tr + quad - k + logdet)
    return 0.0 if -1e-12 < value < 0.0 else float(value)


def posterior_covariance(fim_physical, K0):
    """Local Gaussian posterior covariance and its diagnostics.

    With ``K0 = L0 L0^T`` and prior-whitened information ``It = L0^T I L0``,

        ``Kpost = L0 (I + It)^-1 L0^T``,

    solved by Cholesky rather than by inverting ``K0``.  The prior keeps every
    direction proper, so a known gauge does not become a zero-variance one.
    Returns ``(Kpost, info)``; ``info`` also carries ``It``, its eigenvalues and
    the expected variance factors ``1/(1+lam)``.
    """
    K0 = np.asarray(K0, float)
    K0 = 0.5 * (K0 + K0.T)
    info = {"approximation": "local_gaussian_laplace",
            "prior_conditioning": "cholesky"}
    # A bad prior must not be silently converted into a new, more informative one.
    L0 = np.linalg.cholesky(K0)
    It = L0.T @ np.asarray(fim_physical, float) @ L0
    It = 0.5 * (It + It.T)
    X = np.linalg.solve(np.eye(N_PARAMS) + It, np.eye(N_PARAMS))
    Kpost = L0 @ X @ L0.T
    Kpost = 0.5 * (Kpost + Kpost.T)
    eig = np.linalg.eigvalsh(Kpost)
    tol = 1e-12 * max(1.0, float(np.abs(Kpost).max()))
    info["psd_repaired"] = bool(eig[0] < -tol)
    if info["psd_repaired"]:
        raise FloatingPointError("Local posterior covariance lost positive semidefiniteness")
    lam = np.linalg.eigvalsh(It)
    info.update({
        "prior_whitened_info": It,
        "prior_whitened_eigenvalues": lam,
        "expected_variance_factors": 1.0 / (1.0 + np.clip(lam, 0.0, None)),
        "Kpost_eigmin": float(eig[0]),
        "Kpost_psd": bool(eig[0] >= -tol),
    })
    return Kpost, info


def default_target_gradients():
    """Fixed diagnostic targets at Tr: N = n0, Q = bf + n0 + h (W)."""
    N = np.zeros(N_PARAMS); N[4] = 1.0
    Q = np.zeros(N_PARAMS); Q[3] = Q[4] = Q[6] = 1.0
    return {"N_fixed_state_W": N, "Q_fixed_state_W": Q}


def to_jsonable(value):
    """Recursively convert numpy output to strict-JSON types; non-finite -> None."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return to_jsonable(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if np.isfinite(v) else None
    return value


def _null_stats(Aw, D, vector, s1):
    """Relative residual of a known analytic null direction, in scaled space."""
    v = np.asarray(vector, float).ravel()
    if v.size != N_PARAMS:
        raise ValueError(f"a null vector must have {N_PARAMS} entries")
    x = v / D
    nx = float(np.linalg.norm(x))
    if nx == 0.0:
        return {"residual_relative": 0.0, "singular_equivalent": 0.0,
                "exact": True, "zero_vector": True}
    sigma_v = float(np.linalg.norm(Aw @ x) / nx)
    rel = sigma_v / s1 if s1 > 0.0 else (0.0 if sigma_v == 0.0 else np.inf)
    return {"residual_relative": rel, "singular_equivalent": sigma_v,
            "exact": bool(rel <= NULL_EXACT_REL), "zero_vector": False}


def _target_report(gradient, Kprior, Kpost):
    c = np.asarray(gradient, float).ravel()
    if c.size != N_PARAMS:
        raise ValueError(f"a target gradient must have {N_PARAMS} entries")
    vp = float(c @ Kprior @ c)
    vl = float(c @ Kpost @ c)
    up = np.sqrt(max(vp, 0.0))
    ul = np.sqrt(max(vl, 0.0))
    return {"gradient": c.tolist(),
            "variance_prior": vp, "variance_local": vl,
            "variance_before": vp, "variance_after": vl,
            "u_prior": float(up), "u_local": float(ul),
            "sd_before": float(up), "sd_after": float(ul),
            "variance_factor": None if vp <= 0.0 else float(vl / vp),
            "sd_reduction_factor": None if vp <= 0.0 else float(ul / up)}


def analyze(J, J_coarse, t, scales, K0, target_gradients=None, source_time=0.0,
            zero_input=False, *, white_sd=WHITE_SD_K, drift_sd=DRIFT_SD_K,
            nulls=None, ramp_s=DRIFT_RAMP_S, saturate=True, col_rel_eps=1e-6,
            global_rel_eps=1e-2, eta_multiplier=10.0):
    """Full mean-only Fisher report for one condition.

    ``J`` is the retained Jacobian and drives the FIM; ``J_coarse`` is the other
    step size, used only for the convergence metric ``||W(J-J_coarse)D||``.
    That metric is symmetric in the pair, so which step (delta or delta/2) is
    retained is the caller's declared choice.  ``scales`` is D (12 positive parameter
    scales), ``K0`` the proper physical prior covariance.  ``nulls`` is an
    optional dict of known analytic null vectors in physical units (the
    project passes scale and h, plus gain_P at zero input).

    Nuisance indices 7..11 are projected out by an SVD of their whitened
    columns with a numerical threshold; the physical block is the Schur
    complement.  The posterior keeps all 12 parameters and the prior.
    """
    J = np.asarray(J, float)
    Jc = np.asarray(J_coarse, float)
    tt = np.asarray(t, float).ravel()
    D = np.asarray(scales, float).ravel()
    K0 = np.asarray(K0, float)
    if J.ndim != 2 or J.shape[1] != N_PARAMS:
        raise ValueError(f"J must have shape (N, {N_PARAMS})")
    if Jc.shape != J.shape:
        raise ValueError("J and J_coarse must have the same shape")
    n_rows = int(J.shape[0])
    if n_rows < 1 or tt.size != n_rows:
        raise ValueError("need at least one row and one time per row")
    if D.size != N_PARAMS or not np.isfinite(D).all() or np.any(D <= 0.0):
        raise ValueError("scales must be 12 positive finite values")
    if K0.shape != (N_PARAMS, N_PARAMS):
        raise ValueError(f"K0 must be ({N_PARAMS}, {N_PARAMS})")
    if not np.isfinite(J).all() or not np.isfinite(Jc).all():
        raise ValueError("J and J_coarse must be finite")
    if not np.isfinite(tt).all() or not np.isfinite(K0).all():
        raise ValueError("t and K0 must be finite")

    Aw = whiten(J, tt, white_sd, drift_sd, source_time, ramp_s, saturate) * D
    Awc = whiten(Jc, tt, white_sd, drift_sd, source_time, ramp_s, saturate) * D
    z_drift = (source_time + tt) / ramp_s
    if saturate:
        z_drift = np.clip(z_drift, 0.0, 1.0)
    E = Aw - Awc
    FIM = Aw.T @ Aw
    fim_physical = FIM / np.outer(D, D)

    _, s, Vt = np.linalg.svd(Aw, full_matrices=False)
    k = int(s.size)
    sv = np.zeros(N_PARAMS); sv[:k] = s
    V = np.zeros((N_PARAMS, N_PARAMS)); V[:, :k] = Vt.T
    s1 = float(sv[0])

    col_norm = np.linalg.norm(Aw, axis=0)
    col_err = np.linalg.norm(E, axis=0)
    eta_spec = float(np.linalg.norm(E, 2)) if n_rows > 1 else float(np.max(col_err))
    eta_frob = float(np.sqrt(np.sum(col_err ** 2)))
    col_rel = np.full(N_PARAMS, np.inf)
    nz = col_norm > 0.0
    col_rel[nz] = col_err[nz] / col_norm[nz]
    col_rel[(~nz) & (col_err <= COLUMN_ABS_EPS)] = 0.0
    col_ok = (col_rel <= col_rel_eps) | (col_err <= COLUMN_ABS_EPS)
    col_ok_1pct = (col_rel <= 1e-2) | (col_err <= COLUMN_ABS_EPS)
    global_rel = eta_spec / max(1.0, s1)

    eps = np.finfo(float).eps
    machine_cut = eps * max(n_rows, N_PARAMS) * s1
    tau = max(machine_cut, float(eta_multiplier) * eta_spec)
    resolved = int(np.sum(sv > tau))
    numerical_zero = int(np.sum(sv <= machine_cut))
    unresolved = int(np.sum((sv > machine_cut) & (sv <= tau)))
    declared_bound = 9 if zero_input else 10

    unit = np.divide(Aw, col_norm, out=np.zeros_like(Aw), where=nz)
    corr = unit.T @ unit
    corr[~nz, :] = np.nan
    corr[:, ~nz] = np.nan

    nu, th = list(NUISANCE_INDEX), list(PHYSICAL_INDEX)
    Anu, Ath = Aw[:, nu], Aw[:, th]
    Unu, snu, _ = np.linalg.svd(Anu, full_matrices=False)
    s1nu = float(snu[0]) if snu.size else 0.0
    eta_nu = float(np.linalg.norm(E[:, nu], 2)) if n_rows > 1 else float(np.max(col_err[nu]))
    tau_nu = max(eps * max(n_rows, len(nu)) * s1nu,
                 float(eta_multiplier) * eta_nu)
    nu_rank = int(np.sum(snu > tau_nu))
    Qn = Unu[:, :nu_rank]
    Aeff = Ath - Qn @ (Qn.T @ Ath)
    Ieff = Aeff.T @ Aeff
    energy = np.sum(Ath ** 2, axis=0)
    loss = np.divide(np.sum((Qn.T @ Ath) ** 2, axis=0), energy,
                     out=np.zeros(len(th)), where=energy > 0.0)

    null_checks = {}
    if nulls:
        for name, vector in nulls.items():
            null_checks[str(name)] = _null_stats(Aw, D, vector, s1)
    if zero_input:
        gain = np.eye(N_PARAMS)[11]
        duplicate = any(
            abs(float(np.asarray(v, float).ravel() @ gain))
            / max(float(np.linalg.norm(v)), 1e-300) > 1.0 - 1e-12
            for v in (nulls or {}).values())
        if not duplicate:
            null_checks.setdefault("gain_P_zero_input",
                                   _null_stats(Aw, D, gain, s1))
    exact_null_count = int(sum(v["exact"] for v in null_checks.values()))

    Kpost, post = posterior_covariance(fim_physical, K0)

    if target_gradients is None:
        target_gradients = default_target_gradients()
    targets = {str(name): _target_report(grad, K0, Kpost)
               for name, grad in target_gradients.items()}

    uh = float(np.sqrt(max(float(K0[6, 6]), 0.0)))
    off_h = float(np.linalg.norm(K0[6, :])) - abs(float(K0[6, 6]))
    h_independent = bool(off_h <= 1e-9 * max(1.0, abs(float(K0[6, 6]))))
    uQ = targets.get("Q_fixed_state_W")
    uQ_ge_uh = None if uQ is None else bool(
        uQ["variance_local"] >= uh * uh - 1e-12 * max(1.0, uh * uh))

    pass_1pct = bool(global_rel <= global_rel_eps and bool(col_ok_1pct.all()))
    pass_strict = bool(global_rel <= global_rel_eps and bool(col_ok.all()))

    arrays = {
        "Aw": Aw, "FIM": FIM, "fim_physical": fim_physical,
        "singular_values": sv, "spectrum": sv ** 2,
        "right_vectors_scaled": V, "right_vectors": D[:, None] * V,
        "column_norms": col_norm, "column_correlation": corr,
        "column_error": col_err, "column_relative_error": col_rel,
        "fim_effective": Ieff,
        "fim_effective_physical": Ieff / np.outer(D[th], D[th]),
        "nuisance_singular_values": snu, "nuisance_loss_fraction": loss,
        "prior_sd": np.sqrt(np.clip(np.diag(K0), 0.0, None)),
        "Kpost": Kpost,
        "prior_whitened_info": post["prior_whitened_info"],
        "prior_whitened_eigenvalues": post["prior_whitened_eigenvalues"],
        "expected_variance_factors": post["expected_variance_factors"],
    }
    info = {
        "information_kind": "mean_only_conditional_covariance",
        "approximation": "local_gaussian_laplace",
        "covariance_term_included": False,
        "covariance_term_note": ("Sigma frozen at the anchor (white + rank-1 common "
                                 "drift); no dSigma/dxi and no electrical white-input "
                                 "term, so uN/uQ/time-to-target are conditional on "
                                 "known input except the common gain."),
        "conditionals": ["known_input_except_common_gain",
                         "known_measurement_times_and_apertures",
                         "T1_history_external",
                         "fixed_covariance_without_parameter_dependence"],
        "xi_names": list(XI_NAMES),
        "physical_indices": list(PHYSICAL_INDEX),
        "nuisance_indices": list(NUISANCE_INDEX),
        "n_rows": n_rows, "n_params": N_PARAMS, "n_physical": len(th),
        "n_nuisance": len(nu),
        "white_sd_K": float(white_sd), "drift_sd_K": float(drift_sd),
        "ramp_s": float(ramp_s), "source_time_s": float(source_time),
        "drift_saturate": bool(saturate),
        "drift_z_min": float(np.min(z_drift)), "drift_z_max": float(np.max(z_drift)),
        "drift_saturated_fraction": float(np.mean(z_drift >= 1.0)),
        "zero_input": bool(zero_input),
        "eta_spectral": eta_spec, "eta_frobenius": eta_frob,
        "numerical_convergence": pass_1pct,
        "numerical_convergence_strict": pass_strict,
        "convergence": {
            "eta_spectral": eta_spec, "eta_frobenius": eta_frob,
            "max_column_error": float(np.max(col_err)),
            "global_relative": float(global_rel),
            "global_ok": bool(global_rel <= global_rel_eps),
            "col_rel_eps": float(col_rel_eps),
            "global_rel_eps": float(global_rel_eps),
            "column_abs_eps": COLUMN_ABS_EPS,
            "column_ok": col_ok.tolist(),
            "column_ok_1pct": col_ok_1pct.tolist(),
            "pass_strict": pass_strict, "pass_1pct": pass_1pct,
            "note": ("pass_1pct is the PROTOCOL gate (global 1% and per-column 1% "
                     "for non-negligible whitened signal, 1e-6 absolute otherwise) "
                     "and sets numerical_convergence; pass_strict additionally "
                     "requires the 1e-6 per-column relative gate"),
        },
        "rank": {
            "machine_cut": float(machine_cut), "threshold": float(tau),
            "resolved_rank": resolved, "numerical_zero_count": numerical_zero,
            "numerically_unresolved_count": unresolved,
            "declared_bound": declared_bound,
            "consistent_with_declared_bound": bool(resolved <= declared_bound),
            "smallest_resolved_singular": float(sv[resolved - 1]) if resolved else None,
            "weakest_resolved_vector": (D * V[:, resolved - 1]).tolist() if resolved else None,
        },
        "nulls": null_checks,
        "exact_null_count": exact_null_count,
        "nuisance": {
            "indices": nu, "rank": nu_rank, "threshold": float(tau_nu),
            "loss_fraction_max": float(np.max(loss)) if loss.size else None,
            "method": ("SVD projection of the whitened nuisance columns; equals the "
                       "Schur complement when those columns are full rank"),
        },
        "posterior": {
            "approximation": post["approximation"],
            "prior_conditioning": post["prior_conditioning"],
            "psd_repaired": post["psd_repaired"],
            "Kpost_eigmin": post["Kpost_eigmin"],
            "Kpost_psd": post["Kpost_psd"],
        },
        "targets": targets,
        "uN": targets.get("N_fixed_state_W"),
        "uQ": uQ,
        "uh_W": uh,
        "h_independent_in_prior": h_independent,
        "uQ_ge_uh": uQ_ge_uh,
        "thresholds": {
            "uN_target_W": TARGET_U_W, "uQ_target_W": TARGET_U_W,
            "uQ_status": ("unattainable_external_prior" if uh > TARGET_U_W
                          else "attainable_within_prior_floor"),
            "kind": "diagnostic_not_physics_acceptance",
        },
    }
    return info, arrays


def time_to_target(J, J_coarse, t, scales, K0, target_gradients=None,
                   deliveries=(), threshold=TARGET_U_W, available_at=None,
                   **analyze_kw):
    """First delivery time at which a target's local sd crosses ``threshold``.

    Each delivery is handled by a full re-analysis of the row prefix available
    up to that timestamp.  Prefix FIMs are never summed and their marginalised
    covariances are never treated as independent; the whole matrix (data plus
    prior, nuisance included) is rebuilt from the retained rows.  ``available_at``
    is the per-row delivery time if it differs from the measurement ``t``.
    """
    tt = np.asarray(t, float).ravel()
    av = tt if available_at is None else np.asarray(available_at, float).ravel()
    if av.size != tt.size:
        raise ValueError("available_at must have one value per row")
    tg = default_target_gradients() if target_gradients is None else target_gradients
    names = list(tg)
    series = {name: [] for name in names}
    first = {name: None for name in names}
    used, times = [], []
    for delivery in sorted(float(x) for x in deliveries):
        mask = av <= delivery
        times.append(delivery)
        if not np.any(mask):
            used.append(0)
            continue
        info, _ = analyze(J[mask], J_coarse[mask], tt[mask], scales, K0, tg,
                          **analyze_kw)
        used.append(int(np.sum(mask)))
        for name in names:
            item = info["targets"][name]
            series[name].append({"available_at_s": delivery,
                                 "n_rows": used[-1],
                                 "u_prior": item["u_prior"],
                                 "u_local": item["u_local"],
                                 "sd_before": item["sd_before"],
                                 "sd_after": item["sd_after"]})
            if (first[name] is None and item["sd_after"] is not None
                    and item["sd_before"] > threshold
                    and item["sd_after"] <= threshold):
                first[name] = delivery
    report = {"threshold_W": float(threshold), "deliveries_s": times,
              "prefix_rows": used,
              "method": "full re-analysis of each row prefix; prefixes are not summed",
              "targets": {}}
    for name in names:
        last = series[name][-1] if series[name] else None
        attainable = bool(last is not None and last["sd_before"] is not None
                          and last["sd_before"] > threshold)
        report["targets"][name] = {
            "series": series[name], "first_cross_s": first[name],
            "attainable": attainable,
            "status": None if attainable else "unattainable_external_prior",
        }
    return report
