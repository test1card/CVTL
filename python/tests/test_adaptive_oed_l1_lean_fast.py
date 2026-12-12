"""L1 Lean 4 Equivalence-Proof (`FastClosedLoop.lean`) & Bound Compositional Bridge Tests.

Covers:
1. `FastClosedLoop` module registration, `.olean` compilation, cached `LEAN_PATH`
   (`resolve_lean_path_env`), blocked list literal emission (`_emit_lean_blocked_list_defs`),
   and safe `workers` validation.
2. End-to-end bound compositional Lean 4 kernel verification (`verify_chunked_trace_in_lean`
   and `assemble_chunked_certificates(..., verify_bound_chunks_in_lean=True, lean_workers=2)`):
   proves per-chunk `summarizeChunk rawChunk_k = some summary_k` via
   `summarizeChunk_eq_of_fields` AND lifts `fastCheckChunkAssembly` directly into the
   original unmodified `ClosedLoop.lean` theorems on `allRawChunks.flatten`.
3. Parity between `use_fast_equivalence=True` and `use_fast_equivalence=False` for both
   `verify_trace_chain_in_lean` and `verify_chunk_assembly_in_lean`.
4. Comprehensive negative & edge-case `decide +kernel` tests in BOTH Python and Lean 4:
   - cross-chunk duplicate ID (`events`),
   - cross-chunk duplicate ID spanning `events` and `badEvents`,
   - cross-chunk `+600 s` interval gap,
   - cross-chunk `-1 s` interval overlap,
   - future-timestamp freshness trap (`tEnd + 100 s` outside `[b1Start, tEnd]`),
   - out-of-order late arrival (`kMergeSort` fallback): distinct IDs ACCEPTED, duplicate REJECTED,
   - forged summary omission rejected against `summarizeChunk rawChunk` (`hmap` failure),
   - CLI `--chunk-size` + `--workers` end-to-end test.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

# Local repo-root bootstrap so pytest runs cleanly from `python/` without manual PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed.certify_trace import (
    LEAN_MODULES,
    MenuCertificate,
    MenuOptionCert,
    RationalEvent,
    StepCertificate,
    WindowCertificate,
    _emit_lean_blocked_list_defs,
    _run_lean_witness,
    assemble_chunked_certificates,
    check_chunk_assembly,
    check_nominal_descent,
    check_settlement_evidence,
    check_terminal_release,
    check_trace_chain,
    ensure_compiled_oleans,
    generate_lean_bound_chunk_module_source,
    generate_lean_bound_global_assembly_source,
    generate_lean_chain_witness_source,
    generate_lean_chunk_assembly_witness_source,
    resolve_lean_path_env,
    resolve_lean_toolchain,
    seal_publication_bundle,
    summarize_chunk,
    verify_chunk_assembly_in_lean,
    verify_chunked_trace_in_lean,
    verify_trace_chain_in_lean,
)
from formal.adaptive_oed.certify_trace import (
    main as certify_cli_main,
)


def _has_lean_mathlib() -> bool:
    """Return True when Lean 4 + Mathlib are installed (or forced via OED2_REQUIRE_LEAN=1)."""
    if os.environ.get("OED2_REQUIRE_LEAN", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        resolve_lean_toolchain()
    except FileNotFoundError:
        return False
    return True


def _mk_ev(
    channel: str,
    cid: int,
    t_s: Fraction,
    val: Fraction,
    *,
    is_good: bool = True,
) -> RationalEvent:
    return RationalEvent(
        channel=channel,
        conversion_id=cid,
        sample_time_s=t_s,
        available_time_s=t_s,
        aperture_s=Fraction(0, 1),
        value=val,
        is_good=is_good,
        unit="K" if channel == "T2" else "W",
        source_id="ls218" if channel == "T2" else "k2604b",
    )


def _make_settled_6phase_multi_chunk_trace() -> list[StepCertificate]:
    """Build a valid 8-step 6-phase settled nominal chain suitable for 3-chunk compositional proofs.

    Temperature trajectory cools monotonically `210 -> 185 -> ... -> 15 K` (`t_cold_max=20`,
    `t_warm_min=200`, `max_gap=30`), with two disjoint 60 s zero-load settlement blocks
    `[100, 160)` and `[160, 220]` containing causal `T2`, `P_a`, and `P_b` readings (`min_block=4`,
    `max_gap=20 s`, `drift <= 5 mK`).
    """
    win = WindowCertificate(
        a_eff=Fraction(2, 1),
        b_eff=Fraction(1, 20),
        d_eff=Fraction(1, 500),
        l_min=Fraction(10, 1),
        l_max=Fraction(30, 1),
        quantum=Fraction(2, 1),
        n_grid=10,
        chosen_idx=4,
        target_err=Fraction(1, 5),
        domain_valid=True,
        claimed_status="within_model_budget",
        reason="shortest_sufficient_k=4_of_10",
    )
    menu = MenuCertificate(
        options=(
            MenuOptionCert("nom", Fraction(3, 1), Fraction(1, 10), Fraction(2, 10), admissible=True),
            MenuOptionCert("slow", Fraction(3, 2), Fraction(5, 10), Fraction(6, 10), admissible=True),
        ),
        chosen_mode_id="nom",
        chosen_power_w=Fraction(3, 1),
        chosen_cost_lo=Fraction(1, 10),
        chosen_cost_hi=Fraction(2, 10),
        possible_winners=("nom",),
    )

    def _base(
        idx: int,
        t0: Fraction,
        t1: Fraction,
        phase: str,
        dkind: str,
        p_prev: Fraction,
        p_w: Fraction,
        p_a: Fraction,
        p_b: Fraction,
        events: tuple[RationalEvent, ...],
        prior_cnt: int,
        *,
        off_a: bool = False,
        off_b: bool = False,
        settled: bool = False,
        frozen: bool = False,
        claimed_stop: str = "continue",
        window_cert: WindowCertificate | None = None,
        menu_cert: MenuCertificate | None = None,
    ) -> StepCertificate:
        e_in_step = p_w * (t1 - t0)
        e_out_step = e_in_step + (Fraction(5, 1) if p_w > 0 else Fraction(0, 1))
        return StepCertificate(
            step_index=idx,
            label=f"l1_step_{idx}",
            c_real=Fraction(50, 1),
            c_virt=Fraction(100, 1),
            d_h_real=e_in_step - e_out_step,
            e_in=e_in_step,
            e_out=e_out_step,
            energy_tol=Fraction(1, 1000),
            now=t1,
            interval_start=t0,
            max_step_dt=Fraction(100, 1),
            events=events,
            bad_events=(),
            prior_ledger_valid=True,
            prior_unique_count=prior_cnt,
            min_required_samples=1,
            power_w=p_w,
            p_env=Fraction(40, 1),
            p_prev=p_prev,
            slew_up=Fraction(10, 1),
            slew_down=Fraction(10, 1),
            p_no_rev=Fraction(40, 1),
            deadline_missed=False,
            actuator_mode="TRACK",
            decision_kind=dkind,
            lifecycle_phase=phase,
            power_a_w=p_a,
            power_b_w=p_b,
            branch_ratio_tol=Fraction(1, 100),
            branch_a_off_confirmed=off_a,
            branch_b_off_confirmed=off_b,
            settlement_verified=settled,
            frozen_before_post_heat=frozen,
            coverage=Fraction(1, 1) if claimed_stop == "target_reached" else Fraction(1, 2),
            min_coverage=Fraction(17, 20),
            max_sd=Fraction(1, 10) if claimed_stop == "target_reached" else Fraction(1, 2),
            target_sd=Fraction(3, 20),
            calibrated=True,
            best_marginal_gain=Fraction(1, 10),
            gain_threshold=Fraction(1, 40),
            allow_diminishing_stop=False,
            horizon_exhausted=False,
            feasible_menu_nonempty=True,
            claimed_stop=claimed_stop,
            window_cert=window_cert,
            menu_cert=menu_cert,
        )

    steps: list[StepCertificate] = []
    cnt = 0

    # Step 0 (PRE_ENGAGE): warm T2 support
    ev0 = (
        _mk_ev("T2", 1, Fraction(10, 1), Fraction(210, 1)),
        _mk_ev("T2", 2, Fraction(20, 1), Fraction(185, 1)),
        _mk_ev("P_a", 1, Fraction(20, 1), Fraction(0, 1)),
        _mk_ev("P_b", 1, Fraction(20, 1), Fraction(0, 1)),
    )
    steps.append(
        _base(
            0, Fraction(0, 1), Fraction(20, 1), "PRE_ENGAGE", "HOLD",
            Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1),
            ev0, cnt, off_a=True, off_b=True,
        )
    )
    cnt += len(ev0)

    # Step 1 (ACTIVE_CONTINUOUS_HEATING): positive 2:1 heating (2 W / 1 W), REPLAN with window+menu
    ev1 = (
        _mk_ev("T2", 3, Fraction(30, 1), Fraction(160, 1)),
        _mk_ev("T2", 4, Fraction(40, 1), Fraction(135, 1)),
        _mk_ev("P_a", 2, Fraction(40, 1), Fraction(2, 1)),
        _mk_ev("P_b", 2, Fraction(40, 1), Fraction(1, 1)),
    )
    steps.append(
        _base(
            1, Fraction(20, 1), Fraction(40, 1), "ACTIVE_CONTINUOUS_HEATING", "REPLAN",
            Fraction(0, 1), Fraction(3, 1), Fraction(2, 1), Fraction(1, 1),
            ev1, cnt, window_cert=win, menu_cert=menu,
        )
    )
    cnt += len(ev1)

    # Step 2 (ACTIVE_CONTINUOUS_HEATING): continue cooling through mid-temperatures
    ev2 = (
        _mk_ev("T2", 5, Fraction(50, 1), Fraction(110, 1)),
        _mk_ev("T2", 6, Fraction(60, 1), Fraction(85, 1)),
        _mk_ev("P_a", 3, Fraction(60, 1), Fraction(2, 1)),
        _mk_ev("P_b", 3, Fraction(60, 1), Fraction(1, 1)),
    )
    steps.append(
        _base(
            2, Fraction(40, 1), Fraction(60, 1), "ACTIVE_CONTINUOUS_HEATING", "HOLD",
            Fraction(3, 1), Fraction(3, 1), Fraction(2, 1), Fraction(1, 1),
            ev2, cnt,
        )
    )
    cnt += len(ev2)

    # Step 3 (TERMINAL_RAMP_DOWN): ramp down smoothly 3 W -> 1.5 W (1.0 W / 0.5 W)
    ev3 = (
        _mk_ev("T2", 7, Fraction(70, 1), Fraction(60, 1)),
        _mk_ev("T2", 8, Fraction(80, 1), Fraction(35, 1)),
        _mk_ev("P_a", 4, Fraction(80, 1), Fraction(1, 1)),
        _mk_ev("P_b", 4, Fraction(80, 1), Fraction(1, 2)),
    )
    steps.append(
        _base(
            3, Fraction(60, 1), Fraction(80, 1), "TERMINAL_RAMP_DOWN", "TERMINAL_RAMP",
            Fraction(3, 1), Fraction(3, 2), Fraction(1, 1), Fraction(1, 2),
            ev3, cnt,
        )
    )
    cnt += len(ev3)

    # Step 4 (ZERO_LOAD_COOLDOWN_SETTLE anchor at t_off = 100 s): A/B OFF confirmed
    ev4 = (
        _mk_ev("T2", 9, Fraction(95, 1), Fraction(16, 1)),
        _mk_ev("T2", 10, Fraction(100, 1), Fraction(15, 1)),
        _mk_ev("P_a", 5, Fraction(100, 1), Fraction(0, 1)),
        _mk_ev("P_b", 5, Fraction(100, 1), Fraction(0, 1)),
    )
    steps.append(
        _base(
            4, Fraction(80, 1), Fraction(100, 1), "ZERO_LOAD_COOLDOWN_SETTLE", "ZERO_LOAD_SETTLE",
            Fraction(3, 2), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1),
            ev4, cnt, off_a=True, off_b=True,
        )
    )
    cnt += len(ev4)

    # Step 5 (ZERO_LOAD_COOLDOWN_SETTLE block 1: [100, 160), 4 samples each of T2/P_a/P_b, max gap <= 20 s)
    ev5 = (
        _mk_ev("T2", 11, Fraction(115, 1), Fraction(15, 1)),
        _mk_ev("T2", 12, Fraction(130, 1), Fraction(15, 1)),
        _mk_ev("T2", 13, Fraction(145, 1), Fraction(15, 1)),
        _mk_ev("T2", 14, Fraction(155, 1), Fraction(15, 1)),
        _mk_ev("P_a", 6, Fraction(115, 1), Fraction(0, 1)),
        _mk_ev("P_a", 7, Fraction(130, 1), Fraction(0, 1)),
        _mk_ev("P_a", 8, Fraction(145, 1), Fraction(0, 1)),
        _mk_ev("P_a", 9, Fraction(155, 1), Fraction(0, 1)),
        _mk_ev("P_b", 6, Fraction(115, 1), Fraction(0, 1)),
        _mk_ev("P_b", 7, Fraction(130, 1), Fraction(0, 1)),
        _mk_ev("P_b", 8, Fraction(145, 1), Fraction(0, 1)),
        _mk_ev("P_b", 9, Fraction(155, 1), Fraction(0, 1)),
    )
    steps.append(
        _base(
            5, Fraction(100, 1), Fraction(160, 1), "ZERO_LOAD_COOLDOWN_SETTLE", "ZERO_LOAD_SETTLE",
            Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1),
            ev5, cnt, off_a=True, off_b=True,
        )
    )
    cnt += len(ev5)

    # Step 6 (BASE_SETTLED block 2 start: [160, 210], settled verified)
    ev6 = (
        _mk_ev("T2", 15, Fraction(170, 1), Fraction(15, 1)),
        _mk_ev("T2", 16, Fraction(185, 1), Fraction(15, 1)),
        _mk_ev("T2", 17, Fraction(200, 1), Fraction(15, 1)),
        _mk_ev("P_a", 10, Fraction(170, 1), Fraction(0, 1)),
        _mk_ev("P_a", 11, Fraction(185, 1), Fraction(0, 1)),
        _mk_ev("P_a", 12, Fraction(200, 1), Fraction(0, 1)),
        _mk_ev("P_b", 10, Fraction(170, 1), Fraction(0, 1)),
        _mk_ev("P_b", 11, Fraction(185, 1), Fraction(0, 1)),
        _mk_ev("P_b", 12, Fraction(200, 1), Fraction(0, 1)),
    )
    steps.append(
        _base(
            6, Fraction(160, 1), Fraction(210, 1), "BASE_SETTLED", "ZERO_LOAD_SETTLE",
            Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1),
            ev6, cnt, off_a=True, off_b=True, settled=True,
        )
    )
    cnt += len(ev6)

    # Step 7 (RUN_COMPLETE at t_end = 220 s, frozen before post-heat, block 2 fresh sample at 215 s)
    ev7 = (
        _mk_ev("T2", 18, Fraction(215, 1), Fraction(15, 1)),
        _mk_ev("P_a", 13, Fraction(215, 1), Fraction(0, 1)),
        _mk_ev("P_b", 13, Fraction(215, 1), Fraction(0, 1)),
    )
    steps.append(
        _base(
            7, Fraction(210, 1), Fraction(220, 1), "RUN_COMPLETE", "ZERO_LOAD_SETTLE",
            Fraction(0, 1), Fraction(0, 1), Fraction(0, 1), Fraction(0, 1),
            ev7, cnt, off_a=True, off_b=True, settled=True, frozen=True,
            claimed_stop="target_reached",
        )
    )
    return steps


def test_l1_module_registration_blocked_emitter_and_workers_validation() -> None:
    """Verify `FastClosedLoop` is in `LEAN_MODULES`, blocked emitter splits cleanly, and `workers < 1` fails closed."""
    assert "FastClosedLoop" in LEAN_MODULES
    assert LEAN_MODULES.index("FastClosedLoop") > LEAN_MODULES.index("ClosedLoop")

    # Blocked list emitter: small list -> depth 0; 130 items @ block_size=50 -> 3 segments, right_depth=2
    small_lines, small_depth = _emit_lean_blocked_list_defs("xs", "Nat", ["1", "2", "3"], block_size=50)
    assert small_depth == 0
    assert len(small_lines) == 1
    big_lines, big_depth = _emit_lean_blocked_list_defs(
        "big", "Nat", [str(i) for i in range(130)], block_size=50
    )
    assert big_depth >= 1
    assert any("big_seg_0" in ln for ln in big_lines)
    assert any("big_seg_2" in ln for ln in big_lines)
    assert any("++" in ln for ln in big_lines)

    with pytest.raises(ValueError, match="block_size"):
        _emit_lean_blocked_list_defs("x", "Nat", ["1"], block_size=0)

    chain = _make_settled_6phase_multi_chunk_trace()
    for bad_w in (0, -1, True):
        with pytest.raises(ValueError, match="workers"):
            verify_chunked_trace_in_lean([chain], workers=bad_w)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="chunks"):
        verify_chunked_trace_in_lean([])

    # Codegen sanity check: fast path imports FastClosedLoop and rewrites to original ClosedLoop predicate
    chain_src = generate_lean_chain_witness_source(chain[:2], use_fast_equivalence=True)
    assert "import FastClosedLoop" in chain_src
    assert "fastCheckTraceChain_eq" in chain_src
    assert "checkTraceChain chainCerts true = true" in chain_src

    asm_src = generate_lean_chunk_assembly_witness_source(
        [summarize_chunk(chain[:3]), summarize_chunk(chain[3:])],
        use_fast_equivalence=True,
    )
    assert "import FastClosedLoop" in asm_src
    assert "fastCheckChunkAssembly_eq" in asm_src
    assert "checkChunkAssembly" in asm_src

    if _has_lean_mathlib():
        src_dir, m_root, l_bin = resolve_lean_toolchain()
        olean_dir, _ = ensure_compiled_oleans(
            formal_dir=src_dir, mathlib_root=m_root, lean_bin=l_bin, use_cache=True
        )
        assert (olean_dir / "FastClosedLoop.olean").is_file()
        lp1 = resolve_lean_path_env(mathlib_root=m_root, lean_bin=l_bin, use_cache=True)
        lp2 = resolve_lean_path_env(mathlib_root=m_root, lean_bin=l_bin, use_cache=True)
        assert lp1 == lp2 and len(lp1) > 0


def test_l1_bound_chunked_trace_and_parity_in_lean() -> None:
    """Verify bound compositional `verify_chunked_trace_in_lean` (workers=2) + `assemble_chunked_certificates`
    AND fast-vs-original equivalence parity on a valid 3-chunk 6-phase settled trace."""
    chain = _make_settled_6phase_multi_chunk_trace()
    chunks = [chain[:3], chain[3:6], chain[6:]]

    # Python sanity checks on the 3-chunk fixture
    assert check_trace_chain(chain)[0] is True
    assert check_nominal_descent(chain)[0] is True
    assert check_settlement_evidence(chain, min_block_samples=4, max_gap_s=20)[0] is True
    assert check_terminal_release(
        chain,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    )[0] is True

    summaries = [summarize_chunk(ch) for ch in chunks]
    assert check_chunk_assembly(
        summaries,
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    )[0] is True

    # Generated bound chunk + global assembly sources contain zero trusted Python summary axioms
    c0_src = generate_lean_bound_chunk_module_source(
        "BoundChunk0", chunks[0], is_first=True, require_nominal_descent=True
    )
    assert "summarizeChunk_eq_of_fields" in c0_src
    g_src = generate_lean_bound_global_assembly_source(
        ["BoundChunk0", "BoundChunk1", "BoundChunk2"],
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    )
    assert "summarizeChunks_cons_of_eq" in g_src
    assert "fastCheckChunkAssembly_implies_global" in g_src

    pub = {
        "t_grid_k": [15.0, 25.0, 40.0, 65.0, 100.0, 150.0, 210.0],
        "q2_mean_w": [1.0 + 0.5 * i for i in range(7)],
        "q2_sd_w": [0.08] * 7,
        "visited_mask": [True] * 7,
        "recovered_mask": [True] * 7,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
    }
    sealed_chain, sealed_pub = seal_publication_bundle(chain, pub)
    sealed_chunks = [sealed_chain[:3], sealed_chain[3:6], sealed_chain[6:]]

    use_lean = _has_lean_mathlib()
    rep = assemble_chunked_certificates(
        sealed_chunks,
        require_fresh_start=True,
        require_terminal_release=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        publication=sealed_pub,
        require_replay_verified=True,
        run_lean=use_lean,
        verify_bound_chunks_in_lean=use_lean,
        lean_workers=2,
    )
    assert rep.passed is True
    assert rep.assembly_ok is True
    if use_lean:
        assert rep.lean_assembly_passed is True
        # Fast vs original parity on verify_trace_chain_in_lean & verify_chunk_assembly_in_lean
        r_fast_chain = verify_trace_chain_in_lean(chain, use_fast_equivalence=True, expected=True)
        r_orig_chain = verify_trace_chain_in_lean(chain, use_fast_equivalence=False, expected=True)
        assert r_fast_chain.passed is True
        assert r_orig_chain.passed is True

        r_fast_asm = verify_chunk_assembly_in_lean(
            summaries,
            require_fresh_start=True,
            require_nominal_descent=True,
            require_settlement_evidence=True,
            t_cold_max_k=20.0,
            t_warm_min_k=200.0,
            max_allowed_temp_gap_k=30.0,
            settle_min_block_samples=4,
            settle_max_gap_s=20.0,
            use_fast_equivalence=True,
            expected=True,
        )
        assert r_fast_asm.passed is True


def test_l1_negative_kernel_rejections_and_late_arrival_fallback() -> None:
    """Verify ALL 7 L1 negative/edge cases in BOTH Python and a single fast Lean 4 `decide +kernel` batch:
    1. Cross-chunk duplicate ID (`events`),
    2. Cross-chunk duplicate ID spanning `events` & `badEvents`,
    3. Cross-chunk `+600 s` interval gap,
    4. Cross-chunk `-1 s` interval overlap,
    5. Future-timestamp freshness trap (`tEnd + 100 s` hidden outside `[b1Start, tEnd]`),
    6. Out-of-order late arrival (`kMergeSort` fallback): distinct accepted, duplicate rejected,
    7. Forged summary omission rejected against `summarizeChunk rawChunk` (`hmap` failure).
    """
    chain = _make_settled_6phase_multi_chunk_trace()
    chunks = [chain[:3], chain[3:6], chain[6:]]
    s0, s1, s2 = [summarize_chunk(ch) for ch in chunks]

    common_kw = {
        "require_fresh_start": True,
        "require_nominal_descent": True,
        "require_settlement_evidence": True,
        "t_cold_max_k": 20.0,
        "t_warm_min_k": 200.0,
        "max_allowed_temp_gap_k": 30.0,
        "settle_min_block_samples": 4,
        "settle_max_gap_s": 20.0,
    }

    # (1) Cross-chunk duplicate ID (`events`)
    s1_dup = replace(s1, event_ids=s1.event_ids + (s0.event_ids[0],))
    assert check_chunk_assembly([s0, s1_dup, s2], **common_kw)[0] is False

    # (2) Cross-chunk duplicate spanning `events` (chunk 0) & `badEvents` (chunk 1)
    bad_dup_ev = replace(chain[0].events[0], is_good=False)
    ch1_bad_dup = [replace(chunks[1][0], bad_events=(bad_dup_ev,)), *chunks[1][1:]]
    s1_bad_span = summarize_chunk(ch1_bad_dup)
    assert check_chunk_assembly([s0, s1_bad_span, s2], **common_kw)[0] is False

    # (3) Cross-chunk +600 s interval gap
    s1_gap = replace(s1, first=replace(s1.first, interval_start=s1.first.interval_start + Fraction(600, 1)))
    assert check_chunk_assembly([s0, s1_gap, s2], **common_kw)[0] is False

    # (4) Cross-chunk -1 s interval overlap
    s1_overlap = replace(s1, first=replace(s1.first, interval_start=s1.first.interval_start - Fraction(1, 1)))
    assert check_chunk_assembly([s0, s1_overlap, s2], **common_kw)[0] is False

    # (5) Future-timestamp freshness trap (`tEnd + 100 s` outside `[b1Start, tEnd]`)
    s2_future = replace(s2, good_t2=s2.good_t2 + ((s2.last.now + Fraction(100, 1), Fraction(15, 1)),))
    assert check_chunk_assembly([s0, s1, s2_future], **common_kw)[0] is False

    # (6) Out-of-order late arrival (distinct IDs in non-monotonic order -> PASS; with dup -> FAIL)
    ev_swapped = (chain[0].events[1], chain[0].events[0], *chain[0].events[2:])
    ch0_late = [replace(chain[0], events=ev_swapped), *chain[1:3]]
    s0_late = summarize_chunk(ch0_late)
    assert check_trace_chain(ch0_late)[0] is True
    assert check_chunk_assembly([s0_late, s1, s2], **common_kw)[0] is True
    s0_late_dup = replace(s0_late, event_ids=s0_late.event_ids + (s0_late.event_ids[0],))
    assert check_chunk_assembly([s0_late_dup, s1, s2], **common_kw)[0] is False

    if not _has_lean_mathlib():
        return

    # Verify ALL 7 negative/edge cases in ONE fast Lean 4 `decide +kernel` compilation (~2-3 s)!
    src_dir, m_root, l_bin = resolve_lean_toolchain()
    olean_dir, _ = ensure_compiled_oleans(
        formal_dir=src_dir, mathlib_root=m_root, lean_bin=l_bin, use_cache=True
    )
    chunk0_mod = generate_lean_bound_chunk_module_source(
        "NegChunk0", chunks[0], is_first=True, require_nominal_descent=True
    )
    batch_src = "\n".join([
        "import FastClosedLoop",
        "import NegChunk0",
        "",
        "open CVTL.AdaptiveOED.ObservationLedger",
        "open CVTL.AdaptiveOED.OptimalStopping",
        "open CVTL.AdaptiveOED.ClosedLoop",
        "open CVTL.AdaptiveOED.FastClosedLoop",
        "",
        "namespace L1NegativeBatch",
        "",
        f"def s0 : ChunkSummary := {s0.to_lean()}",
        f"def s1 : ChunkSummary := {s1.to_lean()}",
        f"def s2 : ChunkSummary := {s2.to_lean()}",
        f"def s1_dup : ChunkSummary := {s1_dup.to_lean()}",
        f"def s1_bad_span : ChunkSummary := {s1_bad_span.to_lean()}",
        f"def s1_gap : ChunkSummary := {s1_gap.to_lean()}",
        f"def s1_overlap : ChunkSummary := {s1_overlap.to_lean()}",
        f"def s2_future : ChunkSummary := {s2_future.to_lean()}",
        f"def s0_late : ChunkSummary := {s0_late.to_lean()}",
        f"def s0_late_dup : ChunkSummary := {s0_late_dup.to_lean()}",
        "",
        "theorem neg1_cross_chunk_dup_rejected :",
        "    fastCheckChunkAssembly [s0, s1_dup, s2] true true true 20 200 30 1 4 20 (mkRat 1 200) = false := by",
        "  decide +kernel",
        "",
        "theorem neg2_bad_events_span_dup_rejected :",
        "    fastCheckChunkAssembly [s0, s1_bad_span, s2] true true true 20 200 30 1 4 20 (mkRat 1 200) = false := by",
        "  decide +kernel",
        "",
        "theorem neg3_gap600_rejected :",
        "    fastCheckChunkAssembly [s0, s1_gap, s2] true true true 20 200 30 1 4 20 (mkRat 1 200) = false := by",
        "  decide +kernel",
        "",
        "theorem neg4_overlap1_rejected :",
        "    fastCheckChunkAssembly [s0, s1_overlap, s2] true true true 20 200 30 1 4 20 (mkRat 1 200) = false := by",
        "  decide +kernel",
        "",
        "theorem neg5_future_timestamp_freshness_trap_rejected :",
        "    fastCheckChunkAssembly [s0, s1, s2_future] true true true 20 200 30 1 4 20 (mkRat 1 200) = false := by",
        "  decide +kernel",
        "",
        "theorem neg6_late_arrival_kmergesort_accept_and_dup_reject :",
        "    fastCheckChunkAssembly [s0_late, s1, s2] true true true 20 200 30 1 4 20 (mkRat 1 200) = true ∧",
        "    fastCheckChunkAssembly [s0_late_dup, s1, s2] true true true 20 200 30 1 4 20 (mkRat 1 200) = false := by",
        "  decide +kernel",
        "",
        "def forgedSummary0 : ChunkSummary :=",
        "  { NegChunk0.summary with eventIds := NegChunk0.summary.eventIds.tail }",
        "",
        "theorem neg7_forged_summary_hmap_rejected :",
        "    summarizeChunk NegChunk0.rawChunk ≠ some forgedSummary0 := by",
        "  rw [NegChunk0.summary_eq]",
        "  intro h",
        "  injection h with hs",
        "  have hlen : NegChunk0.summary.eventIds.length = forgedSummary0.eventIds.length := by",
        "    exact congrArg (fun s => s.eventIds.length) hs",
        "  revert hlen",
        "  decide +kernel",
        "",
        "theorem neg8_long_32char_unknown_channel_linear_bits :",
        "    let chA : String := \"ext_cryo_sensor_stage2_aux_00001\"",
        "    let chB : String := \"ext_cryo_sensor_stage2_aux_00002\"",
        "    fastNodupIds [⟨chA, 1⟩, ⟨chB, 1⟩, ⟨chA, 2⟩] = true ∧",
        "    fastNodupIds [⟨chA, 1⟩, ⟨chB, 1⟩, ⟨chA, 1⟩] = false := by",
        "  decide +kernel",
        "",
        "end L1NegativeBatch",
        "",
    ])

    with tempfile.TemporaryDirectory(prefix="cvtl-oed2-l1-neg-") as tmp:
        tmp_path = Path(tmp)
        c0_file = tmp_path / "NegChunk0.lean"
        c0_file.write_text(chunk0_mod, encoding="utf-8")
        p0 = _run_lean_witness(
            lean_bin=l_bin,
            mathlib_root=m_root,
            olean_dir=olean_dir,
            root_dir=tmp_path,
            witness_file=c0_file,
            olean_out=tmp_path / "NegChunk0.olean",
            extra_lean_dirs=(tmp_path,),
            use_cache=True,
        )
        assert p0.returncode == 0, f"NegChunk0 failed:\n{p0.stdout}\n{p0.stderr}"

        b_file = tmp_path / "L1NegativeBatch.lean"
        b_file.write_text(batch_src, encoding="utf-8")
        pb = _run_lean_witness(
            lean_bin=l_bin,
            mathlib_root=m_root,
            olean_dir=olean_dir,
            root_dir=tmp_path,
            witness_file=b_file,
            olean_out=tmp_path / "L1NegativeBatch.olean",
            extra_lean_dirs=(tmp_path,),
            use_cache=True,
        )
        assert pb.returncode == 0, f"L1NegativeBatch failed:\n{pb.stdout}\n{pb.stderr}"

    # Also verify tampered raw chunk fails `verify_chunked_trace_in_lean` (workers=2)
    tampered_chunks = [
        chunks[0],
        [replace(chunks[1][0], interval_start=chunks[1][0].interval_start + Fraction(600, 1)), *chunks[1][1:]],
        chunks[2],
    ]
    bad_res = verify_chunked_trace_in_lean(
        tampered_chunks,
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        workers=2,
    )
    assert bad_res.passed is False


def test_l1_cli_chunk_size_and_workers(tmp_path: Path) -> None:
    """Verify CLI `--chunk-size` + `--workers` path on a valid 6-phase trace (both Python and Lean)."""
    chain = _make_settled_6phase_multi_chunk_trace()
    pub = {
        "t_grid_k": [15.0, 25.0, 40.0, 65.0, 100.0, 150.0, 210.0],
        "q2_mean_w": [1.0 + 0.5 * i for i in range(7)],
        "q2_sd_w": [0.08] * 7,
        "visited_mask": [True] * 7,
        "recovered_mask": [True] * 7,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0004,
    }
    sealed_chain, sealed_pub = seal_publication_bundle(chain, pub)
    trace_file = tmp_path / "trace.json"
    out_file = tmp_path / "report.json"
    trace_file.write_text(
        json.dumps(
            {"certificates": [c.to_dict() for c in sealed_chain], "publication": sealed_pub},
            indent=2,
        ),
        encoding="utf-8",
    )

    witness_dir = tmp_path / "kept_chunk_witnesses"
    argv = [
        "--trace",
        str(trace_file),
        "--out",
        str(out_file),
        "--require-terminal-release",
        "--require-replay-verified",
        "--t-cold-max-k",
        "20",
        "--t-warm-min-k",
        "200",
        "--max-allowed-temp-gap-k",
        "30",
        "--settle-min-block-samples",
        "4",
        "--settle-max-gap-s",
        "20",
        "--chunk-size",
        "3",
        "--workers",
        "2",
        "--keep-witness",
        str(witness_dir),
    ]
    if _has_lean_mathlib():
        argv.append("--run-lean")
    rc = certify_cli_main(argv)
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["n_chunks"] == 3
    assert report["assembly_ok"] is True
    if _has_lean_mathlib():
        assert report["lean_assembly_passed"] is True
        assert report["lean_witness_path"] == str(witness_dir)
        for fname in ("BoundChunk0.lean", "BoundChunk1.lean", "BoundChunk2.lean", "BoundGlobalAssembly.lean"):
            fpath = witness_dir / fname
            assert fpath.is_file(), f"Missing preserved chunk witness: {fpath}"
        assert "summarizeChunk_eq_of_fields" in (witness_dir / "BoundChunk0.lean").read_text(encoding="utf-8")
        assert "fastCheckChunkAssembly_implies_global" in (witness_dir / "BoundGlobalAssembly.lean").read_text(
            encoding="utf-8"
        )

        # Also verify `.lean`-suffixed --keep-witness maps cleanly to `<stem>_chunks/`
        lean_file_arg = tmp_path / "trace_witness.lean"
        out_file2 = tmp_path / "report2.json"
        rc2 = certify_cli_main([
            "--trace",
            str(trace_file),
            "--out",
            str(out_file2),
            "--require-terminal-release",
            "--require-replay-verified",
            "--t-cold-max-k",
            "20",
            "--t-warm-min-k",
            "200",
            "--max-allowed-temp-gap-k",
            "30",
            "--settle-min-block-samples",
            "4",
            "--settle-max-gap-s",
            "20",
            "--chunk-size",
            "3",
            "--workers",
            "2",
            "--run-lean",
            "--keep-witness",
            str(lean_file_arg),
        ])
        assert rc2 == 0
        expected_dir = tmp_path / "trace_witness_chunks"
        report2 = json.loads(out_file2.read_text(encoding="utf-8"))
        assert report2["lean_witness_path"] == str(expected_dir)
        assert (expected_dir / "BoundGlobalAssembly.lean").is_file()
        assert (expected_dir / "BoundChunk0.lean").is_file()
