"""L1.1 Proved Pre-Settlement Chunk Pruning (`FastClosedLoop.lean`) & Bound Assembly Tests.

Covers BOTH execution modes:
1. Lean-less GitHub CI mode (`MATHLIB_ROOT=/nonexistent`, catching `(FileNotFoundError, RuntimeError)`
   from `resolve_lean_toolchain()` so CI without Mathlib passes 100% of Python parity & guard tests);
2. Full Lean 4 `decide +kernel` mode (`OED2_REQUIRE_LEAN=1` or local Mathlib install):
   - Astra #27 §4 mandatory integration boundary:
       * `assemble_chunked_certificates(..., verify_bound_chunks_in_lean=False, use_pruned_settlement=True)`
         fails closed (`ValueError`),
       * standalone `ChunkSummary` verification (`verify_chunk_assembly_in_lean`) retains full unpruned
         `fastCheckChunkAssembly` and REJECTS a forged future timestamp `tEnd + 1e-6` hidden in a
         pre-settlement chunk (`goodT2`, `goodPa`, `goodPb`),
       * bound chunk verification (`verify_chunked_trace_in_lean(..., use_pruned_settlement=True)`,
         `assemble_chunked_certificates(..., verify_bound_chunks_in_lean=True, use_pruned_settlement=True)`,
         and CLI `--chunk-size 3 --run-lean --prune-settlement-chunks`) emits
         `fastCheckChunkAssemblyPruned` + `fastCheckChunkAssemblyPruned_implies_global` and proves the
         original unmodified `ClosedLoop.lean` theorems over `allRawChunks.flatten`,
   - exact boundary condition `tMaxOf s == b1Start` (non-strict `<=` keeps boundary chunk; `1e-6` below
     prunes & rejects),
   - sub-microsecond freshness traps `tEnd + 1e-6` (`mkRat 1 1000000`) in pre-settlement and settlement
     chunks (`chunkPointsBoundedBy = false`, `fastCheckSettlementEvidencePruned = false`),
   - `#print axioms` audit strictly `[propext, Classical.choice, Quot.sound]`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

# Local repo-root bootstrap so pytest runs cleanly from `python/` without manual PYTHONPATH.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from formal.adaptive_oed import certify_trace as ct
from formal.adaptive_oed.certify_trace import (
    ChunkSummary,
    MenuCertificate,
    MenuOptionCert,
    RationalEvent,
    StepCertificate,
    WindowCertificate,
    _emit_lean_blocked_list_defs,
    assemble_chunked_certificates,
    check_chunk_assembly,
    check_settlement_evidence,
    generate_lean_bound_global_assembly_source,
    generate_lean_chunk_assembly_witness_source,
    resolve_lean_path_env,
    resolve_lean_toolchain,
    seal_publication_bundle,
    summarize_chunk,
    verify_chunk_assembly_in_lean,
    verify_chunked_trace_in_lean,
)
from formal.adaptive_oed.certify_trace import (
    main as certify_cli_main,
)


def _has_lean_mathlib() -> bool:
    """Return True when Lean 4 + Mathlib are installed (or forced via OED2_REQUIRE_LEAN=1).

    Explicitly catches BOTH `FileNotFoundError` and `RuntimeError` so Lean-less GitHub CI
    never crashes during toolchain discovery (PR #28 portability guard).
    """
    if os.environ.get("OED2_REQUIRE_LEAN", "").strip().lower() in ("1", "true", "yes"):
        return True
    try:
        resolve_lean_toolchain()
    except (FileNotFoundError, RuntimeError):
        return False
    return True


def _run_l1_1_lean_file(lean_src: str, *, mod_name: str = "L11Regression") -> subprocess.CompletedProcess[str]:
    """Compile a standalone Lean 4 witness against repo `FastClosedLoop.olean` (`-DwarningAsError=true`)."""
    formal_dir, mathlib_root, lean_bin = resolve_lean_toolchain()
    build_dir, _ = ct.ensure_compiled_oleans(
        formal_dir=formal_dir,
        mathlib_root=mathlib_root,
        lean_bin=lean_bin,
    )
    base_lp = resolve_lean_path_env(mathlib_root=mathlib_root, lean_bin=lean_bin)
    env = dict(os.environ)
    env["PATH"] = f"{lean_bin}:{env.get('PATH', '')}"
    env["LEAN_PATH"] = f"{build_dir}:{base_lp}"
    env["OPENBLAS_NUM_THREADS"] = "1"
    with tempfile.TemporaryDirectory(prefix="cvtl_l11_test_") as td:
        tmp = Path(td)
        src_path = tmp / f"{mod_name}.lean"
        src_path.write_text(lean_src, encoding="utf-8")
        return subprocess.run(
            [
                str(lean_bin / "lean"),
                "-DwarningAsError=true",
                "-R",
                str(tmp),
                str(src_path),
            ],
            cwd=str(tmp),
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )


def _mk_ev(channel: str, cid: int, t_s: Fraction, val: Fraction, *, is_good: bool = True) -> RationalEvent:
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


def _make_settled_3chunk_trace() -> list[list[StepCertificate]]:
    """Valid 8-step 6-phase settled nominal chain split into 3 chunks:
    - Chunk 0 (`[10..18]`): `PreEngage`, `ActiveContinuousHeating`, `TerminalRampDown` (`last.now = 18 < b1Start = 100`)
    - Chunk 1 (`[18..160]`): `ZeroLoadCooldownSettle` (`firstOff = 100`, block 1 `[100, 160)`)
    - Chunk 2 (`[160..220]`): `ZeroLoadCooldownSettle -> BaseSettled -> RunComplete` (block 2 `[160, 220]`, `tEnd = 220`).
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
    menu_zero = MenuCertificate(
        options=(MenuOptionCert("zero_load_settle", Fraction(0), Fraction(0), Fraction(0), True),),
        chosen_mode_id="zero_load_settle",
        chosen_power_w=Fraction(0),
        chosen_cost_lo=Fraction(0),
        chosen_cost_hi=Fraction(0),
        possible_winners=("zero_load_settle",),
    )
    menu_act = MenuCertificate(
        options=(
            MenuOptionCert("active_3w", Fraction(3), Fraction(4, 5), Fraction(9, 10), True),
            MenuOptionCert("active_2w", Fraction(2), Fraction(1, 1), Fraction(11, 10), True),
        ),
        chosen_mode_id="active_3w",
        chosen_power_w=Fraction(3),
        chosen_cost_lo=Fraction(4, 5),
        chosen_cost_hi=Fraction(9, 10),
        possible_winners=("active_3w",),
    )
    menu_ramp = MenuCertificate(
        options=(MenuOptionCert("ramp_1p5w", Fraction(3, 2), Fraction(4, 5), Fraction(9, 10), True),),
        chosen_mode_id="ramp_1p5w",
        chosen_power_w=Fraction(3, 2),
        chosen_cost_lo=Fraction(4, 5),
        chosen_cost_hi=Fraction(9, 10),
        possible_winners=("ramp_1p5w",),
    )

    def _base(
        *,
        t0: Fraction,
        t1: Fraction,
        evs: tuple[RationalEvent, ...],
        prior_cnt: int,
        p_prev: Fraction,
        p_w: Fraction,
        p_a: Fraction,
        p_b: Fraction,
        phase: str,
        dkind: str,
        off_ok: bool,
        settled: bool,
        frozen: bool,
        stop: str,
        menu: MenuCertificate,
    ) -> StepCertificate:
        return StepCertificate(
            c_real=Fraction(120),
            c_virt=Fraction(25),
            d_h_real=Fraction(-5),
            e_in=Fraction(10),
            e_out=Fraction(15),
            energy_tol=Fraction(1, 1000),
            now=t1,
            interval_start=t0,
            events=evs,
            bad_events=(),
            prior_ledger_valid=True,
            prior_unique_count=prior_cnt,
            min_required_samples=16,
            power_w=p_w,
            p_env=Fraction(38),
            p_prev=p_prev,
            slew_up=Fraction(4),
            slew_down=Fraction(2),
            p_no_rev=Fraction(12),
            deadline_missed=False,
            coverage=Fraction(1),
            min_coverage=Fraction(19, 20),
            max_sd=Fraction(1, 10),
            target_sd=Fraction(3, 20),
            calibrated=True,
            best_marginal_gain=Fraction(1, 100),
            gain_threshold=Fraction(1, 20),
            allow_diminishing_stop=False,
            horizon_exhausted=False,
            feasible_menu_nonempty=True,
            claimed_stop=stop,
            actuator_mode="TRACK",
            decision_kind=dkind,
            lifecycle_phase=phase,
            power_a_w=p_a,
            power_b_w=p_b,
            branch_a_off_confirmed=off_ok,
            branch_b_off_confirmed=off_ok,
            settlement_verified=settled,
            frozen_before_post_heat=frozen,
            window_cert=win,
            menu_cert=menu,
        )

    c0 = _base(
        t0=Fraction(10),
        t1=Fraction(12),
        evs=(_mk_ev("T2", 101, Fraction(10), Fraction(210)), _mk_ev("T2", 102, Fraction(11), Fraction(185))),
        prior_cnt=0,
        p_prev=Fraction(0),
        p_w=Fraction(0),
        p_a=Fraction(0),
        p_b=Fraction(0),
        phase="PRE_ENGAGE",
        dkind="HOLD",
        off_ok=False,
        settled=False,
        frozen=False,
        stop="continue",
        menu=menu_zero,
    )
    c1 = _base(
        t0=Fraction(12),
        t1=Fraction(15),
        evs=(
            _mk_ev("T2", 103, Fraction(13), Fraction(160)),
            _mk_ev("T2", 104, Fraction(14), Fraction(135)),
            _mk_ev("P_a", 201, Fraction(13), Fraction(2)),
            _mk_ev("P_b", 201, Fraction(13), Fraction(1)),
        ),
        prior_cnt=2,
        p_prev=Fraction(0),
        p_w=Fraction(3),
        p_a=Fraction(2),
        p_b=Fraction(1),
        phase="ACTIVE_CONTINUOUS_HEATING",
        dkind="REPLAN",
        off_ok=False,
        settled=False,
        frozen=False,
        stop="continue",
        menu=menu_act,
    )
    c2 = _base(
        t0=Fraction(15),
        t1=Fraction(18),
        evs=(_mk_ev("T2", 105, Fraction(16), Fraction(110)), _mk_ev("T2", 106, Fraction(17), Fraction(85))),
        prior_cnt=6,
        p_prev=Fraction(3),
        p_w=Fraction(3, 2),
        p_a=Fraction(1),
        p_b=Fraction(1, 2),
        phase="TERMINAL_RAMP_DOWN",
        dkind="TERMINAL_RAMP",
        off_ok=False,
        settled=False,
        frozen=False,
        stop="continue",
        menu=menu_ramp,
    )
    c3 = _base(
        t0=Fraction(18),
        t1=Fraction(100),
        evs=(_mk_ev("T2", 107, Fraction(40), Fraction(60)), _mk_ev("T2", 108, Fraction(80), Fraction(35))),
        prior_cnt=8,
        p_prev=Fraction(3, 2),
        p_w=Fraction(0),
        p_a=Fraction(0),
        p_b=Fraction(0),
        phase="ZERO_LOAD_COOLDOWN_SETTLE",
        dkind="ZERO_LOAD_SETTLE",
        off_ok=True,
        settled=False,
        frozen=False,
        stop="continue",
        menu=menu_zero,
    )

    def _settle_evs(times: list[int], vals: list[Fraction], base_cid: int) -> tuple[RationalEvent, ...]:
        out: list[RationalEvent] = []
        for idx, (ts, tv) in enumerate(zip(times, vals)):
            cid = base_cid + idx
            out.append(_mk_ev("T2", cid, Fraction(ts), tv))
            out.append(_mk_ev("P_a", 500 + cid, Fraction(ts), Fraction(0)))
            out.append(_mk_ev("P_b", 500 + cid, Fraction(ts), Fraction(0)))
        return tuple(out)

    ev4 = _settle_evs(
        [105, 120, 135, 150],
        [Fraction(15), Fraction(15001, 1000), Fraction(14999, 1000), Fraction(15)],
        110,
    )
    c4 = _base(
        t0=Fraction(100),
        t1=Fraction(160),
        evs=ev4,
        prior_cnt=10,
        p_prev=Fraction(0),
        p_w=Fraction(0),
        p_a=Fraction(0),
        p_b=Fraction(0),
        phase="ZERO_LOAD_COOLDOWN_SETTLE",
        dkind="ZERO_LOAD_SETTLE",
        off_ok=True,
        settled=False,
        frozen=False,
        stop="continue",
        menu=menu_zero,
    )
    ev5 = _settle_evs(
        [165, 180, 195],
        [Fraction(15), Fraction(14998, 1000), Fraction(15)],
        120,
    )
    c5 = _base(
        t0=Fraction(160),
        t1=Fraction(205),
        evs=ev5,
        prior_cnt=22,
        p_prev=Fraction(0),
        p_w=Fraction(0),
        p_a=Fraction(0),
        p_b=Fraction(0),
        phase="ZERO_LOAD_COOLDOWN_SETTLE",
        dkind="ZERO_LOAD_SETTLE",
        off_ok=True,
        settled=False,
        frozen=False,
        stop="continue",
        menu=menu_zero,
    )
    ev6 = _settle_evs([210], [Fraction(15)], 130)
    c6 = _base(
        t0=Fraction(205),
        t1=Fraction(215),
        evs=ev6,
        prior_cnt=31,
        p_prev=Fraction(0),
        p_w=Fraction(0),
        p_a=Fraction(0),
        p_b=Fraction(0),
        phase="BASE_SETTLED",
        dkind="ZERO_LOAD_SETTLE",
        off_ok=True,
        settled=True,
        frozen=False,
        stop="continue",
        menu=menu_zero,
    )
    ev7 = _settle_evs([218], [Fraction(14999, 1000)], 140)
    c7 = _base(
        t0=Fraction(215),
        t1=Fraction(220),
        evs=ev7,
        prior_cnt=34,
        p_prev=Fraction(0),
        p_w=Fraction(0),
        p_a=Fraction(0),
        p_b=Fraction(0),
        phase="RUN_COMPLETE",
        dkind="ZERO_LOAD_SETTLE",
        off_ok=True,
        settled=True,
        frozen=True,
        stop="target_reached",
        menu=menu_zero,
    )
    return [[c0, c1, c2], [c3, c4], [c5, c6, c7]]


def _chunk_points_bounded_by_py(summary: ChunkSummary, t_max: Fraction) -> bool:
    """Python mirror of `FastClosedLoop.chunkPointsBoundedBy`."""
    return (
        all(t <= t_max for t, _ in summary.good_t2)
        and all(t <= t_max for t, _ in summary.good_pa)
        and all(t <= t_max for t, _ in summary.good_pb)
    )


def _check_settlement_pruned_py(
    summaries: list[ChunkSummary],
    *,
    t_max_of: Any = None,
    min_block_samples: int = 4,
    max_gap_s: Fraction = Fraction(20),
    drift_tol_k: Fraction = Fraction(1, 200),
    min_block_dur_s: Fraction = Fraction(60),
    max_block_dur_s: Fraction = Fraction(300),
    off_power_tol_w: Fraction = Fraction(1, 1000),
) -> tuple[bool, tuple[str, ...]]:
    """Python mirror of `FastClosedLoop.fastCheckSettlementEvidencePruned`."""
    if not summaries:
        return False, ("settlement.empty_summaries",)
    fn_max = (lambda s: s.last.now) if t_max_of is None else t_max_of
    first_off = next((s.first_off for s in summaries if s.first_off is not None), None)
    if first_off is None:
        return False, ("settlement.no_zero_load_anchor",)
    t_end = summaries[-1].last.now
    block_l = min((t_end - first_off) * Fraction(1, 2), max_block_dur_s)
    if block_l < min_block_dur_s:
        return False, ("settlement.insufficient_duration",)
    b1_start = t_end - 2 * block_l
    active = [s for s in summaries if fn_max(s) >= b1_start]
    t2 = [p for s in active for p in s.good_t2]
    pa = [p for s in active for p in s.good_pa]
    pb = [p for s in active for p in s.good_pb]
    return ct._check_settlement_evidence_from(
        first_off=first_off,
        t_end=t_end,
        raw_t2_pts=t2,
        raw_pa_pts=pa,
        raw_pb_pts=pb,
        min_block_samples=min_block_samples,
        max_gap_s=max_gap_s,
        drift_tol_k=drift_tol_k,
        min_block_dur_s=min_block_dur_s,
        max_block_dur_s=max_block_dur_s,
        off_power_tol_w=off_power_tol_w,
    )


# ---------------------------------------------------------------------------
# 1. Lean-less GitHub CI portability & Astra #27 guard tests (ALWAYS run!)
# ---------------------------------------------------------------------------


def test_l1_1_has_lean_mathlib_handles_missing_toolchain_and_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #28 portability guard: `_has_lean_mathlib()` catches both FileNotFoundError and RuntimeError."""
    monkeypatch.delenv("OED2_REQUIRE_LEAN", raising=False)

    def _raise_fnf() -> tuple[Path, Path, Path]:
        raise FileNotFoundError("no lean")

    def _raise_rt() -> tuple[Path, Path, Path]:
        raise RuntimeError("broken mathlib root")

    monkeypatch.setattr(sys.modules[__name__], "resolve_lean_toolchain", _raise_fnf)
    assert _has_lean_mathlib() is False

    monkeypatch.setattr(sys.modules[__name__], "resolve_lean_toolchain", _raise_rt)
    assert _has_lean_mathlib() is False


def test_l1_1_python_pruning_parity_boundary_and_microsecond_freshness_trap() -> None:
    """Pure-Python L1.1 parity: valid pruning, `tMax == b1Start` boundary, and `tEnd + 1e-6` traps."""
    chunks = _make_settled_3chunk_trace()
    flat = [c for ch in chunks for c in ch]
    summaries = [summarize_chunk(ch) for ch in chunks]

    ok_full, fails_full = check_settlement_evidence(
        flat, min_block_samples=4, max_gap_s=Fraction(20), drift_tol_k=Fraction(1, 200)
    )
    ok_asm, fails_asm = check_chunk_assembly(
        summaries,
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=Fraction(20),
        t_warm_min_k=Fraction(200),
        max_allowed_temp_gap_k=Fraction(30),
        settle_min_block_samples=4,
        settle_max_gap_s=Fraction(20),
        settle_drift_tol_k=Fraction(1, 200),
    )
    ok_pruned, fails_pruned = _check_settlement_pruned_py(summaries)
    assert ok_full and not fails_full
    assert ok_asm and not fails_asm
    assert ok_pruned and not fails_pruned
    assert all(_chunk_points_bounded_by_py(s, s.last.now) for s in summaries)

    # Exact boundary `tMaxOf s == b1Start (= 100)`: boundary chunk MUST NOT be pruned!
    t_b1_start = Fraction(100)
    s0_boundary = replace(
        summaries[0],
        last=replace(summaries[0].last, now=t_b1_start),
        good_t2=summaries[0].good_t2 + ((t_b1_start, Fraction(15)),),
        good_pa=summaries[0].good_pa + ((t_b1_start, Fraction(0)),),
        good_pb=summaries[0].good_pb + ((t_b1_start, Fraction(0)),),
    )
    s1_trimmed = replace(
        summaries[1],
        good_t2=tuple(p for p in summaries[1].good_t2 if p[0] != Fraction(105)),
        good_pa=tuple(p for p in summaries[1].good_pa if p[0] != Fraction(105)),
        good_pb=tuple(p for p in summaries[1].good_pb if p[0] != Fraction(105)),
    )
    assert _chunk_points_bounded_by_py(s0_boundary, s0_boundary.last.now) is True
    ok_bnd, _ = _check_settlement_pruned_py([s0_boundary, s1_trimmed, summaries[2]])
    assert ok_bnd is True

    t_just_below = t_b1_start - Fraction(1, 1_000_000)
    s0_below = replace(
        summaries[0],
        last=replace(summaries[0].last, now=t_just_below),
        good_t2=summaries[0].good_t2 + ((t_just_below, Fraction(15)),),
        good_pa=summaries[0].good_pa + ((t_just_below, Fraction(0)),),
        good_pb=summaries[0].good_pb + ((t_just_below, Fraction(0)),),
    )
    ok_below, _ = _check_settlement_pruned_py([s0_below, s1_trimmed, summaries[2]])
    assert ok_below is False

    # Sub-microsecond freshness trap `tEnd + 1e-6` hidden in pre-settlement Chunk 0 (T2, Pa, Pb)
    t_future = summaries[-1].last.now + Fraction(1, 1_000_000)
    for field_name, val in (("good_t2", Fraction(15)), ("good_pa", Fraction(0)), ("good_pb", Fraction(0))):
        bad_s0 = replace(summaries[0], **{field_name: getattr(summaries[0], field_name) + ((t_future, val),)})
        assert _chunk_points_bounded_by_py(bad_s0, bad_s0.last.now) is False

        def _true_max(s: ChunkSummary, *, _bad: ChunkSummary = bad_s0, _tf: Fraction = t_future) -> Fraction:
            return _tf if s is _bad else s.last.now

        ok_trap, _ = _check_settlement_pruned_py([bad_s0, summaries[1], summaries[2]], t_max_of=_true_max)
        assert ok_trap is False


def test_l1_1_astra27_guard_and_witness_generation() -> None:
    """Astra #27 §4 integration contract (Lean-less safe):
    - `use_pruned_settlement=True` is strictly forbidden when `verify_bound_chunks_in_lean=False`.
    - Bound witness emits `fastCheckChunkAssemblyPruned` + `fastCheckChunkAssemblyPruned_implies_global`.
    - Standalone `ChunkSummary` witness strictly retains unpruned `fastCheckChunkAssembly` + `_eq`.
    """
    chunks = _make_settled_3chunk_trace()
    summaries = [summarize_chunk(ch) for ch in chunks]

    with pytest.raises(ValueError, match="verify_bound_chunks_in_lean=True"):
        assemble_chunked_certificates(
            chunks,
            run_lean=False,
            verify_bound_chunks_in_lean=False,
            use_pruned_settlement=True,
        )

    pruned_src = generate_lean_bound_global_assembly_source(
        ["BoundChunk0", "BoundChunk1", "BoundChunk2"],
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
        use_pruned_settlement=True,
    )
    assert "fastCheckChunkAssemblyPruned allSummaries (fun s => s.last.now)" in pruned_src
    assert "fastCheckChunkAssemblyPruned_implies_global allRawChunks allSummaries" in pruned_src

    standalone_src = generate_lean_chunk_assembly_witness_source(
        summaries,
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=20.0,
        t_warm_min_k=200.0,
        max_allowed_temp_gap_k=30.0,
        settle_min_block_samples=4,
        settle_max_gap_s=20.0,
    )
    assert "fastCheckChunkAssembly " in standalone_src
    assert "fastCheckChunkAssembly_eq" in standalone_src
    assert "fastCheckChunkAssemblyPruned" not in standalone_src


# ---------------------------------------------------------------------------
# 2. Lean 4 `decide +kernel` tests (run whenever Lean + Mathlib are present!)
# ---------------------------------------------------------------------------


def test_l1_1_lean_bound_chunked_trace_pruned_end_to_end(tmp_path: Path) -> None:
    """End-to-end bound chunk verification (`verify_chunked_trace_in_lean`, `assemble_chunked_certificates`,
    and CLI `--prune-settlement-chunks`) via `fastCheckChunkAssemblyPruned_implies_global`."""
    if not _has_lean_mathlib():
        pytest.skip("Lean 4 + Mathlib not installed (set OED2_REQUIRE_LEAN=1 to require)")

    chunks = _make_settled_3chunk_trace()
    flat = [c for ch in chunks for c in ch]

    witness_dir = tmp_path / "bound_pruned_witness"
    res = verify_chunked_trace_in_lean(
        chunks,
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=Fraction(20),
        t_warm_min_k=Fraction(200),
        max_allowed_temp_gap_k=Fraction(30),
        settle_min_block_samples=4,
        settle_max_gap_s=Fraction(20),
        settle_drift_tol_k=Fraction(1, 200),
        use_pruned_settlement=True,
        workers=2,
        keep_witness_dir=witness_dir,
    )
    assert res.passed is True, f"Bound pruned Lean verification failed:\n{res.stdout}\n{res.stderr}"
    global_text = (witness_dir / "BoundGlobalAssembly.lean").read_text(encoding="utf-8")
    assert "fastCheckChunkAssemblyPruned" in global_text
    assert "fastCheckChunkAssemblyPruned_implies_global" in global_text

    # Also verify CLI `--chunk-size 3 --run-lean --prune-settlement-chunks` end-to-end
    pub = {
        "t_grid_k": [15.0, 25.0, 40.0, 65.0, 100.0, 150.0, 210.0],
        "q2_mean_w": [1.0 + 0.5 * i for i in range(7)],
        "q2_sd_w": [0.08] * 7,
        "visited_mask": [True] * 7,
        "recovered_mask": [True] * 7,
        "replay_verified": True,
        "replay_max_mean_diff_w": 1e-5,
        "replay_min_sd_ratio": 0.9995,
        "replay_max_sd_ratio": 1.0005,
        "replay_visited_mask_match": True,
    }
    sealed_chain, sealed_pub = seal_publication_bundle(flat, pub)
    trace_file = tmp_path / "trace_pruned.json"
    out_file = tmp_path / "report_pruned.json"
    cli_witness_dir = tmp_path / "cli_pruned_witness"
    trace_file.write_text(
        json.dumps(
            {"certificates": [c.to_dict() for c in sealed_chain], "publication": sealed_pub},
            indent=2,
        ),
        encoding="utf-8",
    )
    rc = certify_cli_main(
        [
            "--trace",
            str(trace_file),
            "--out",
            str(out_file),
            "--require-terminal-release",
            "--require-replay-verified",
            "--require-settlement-evidence",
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
            "--prune-settlement-chunks",
            "--keep-witness",
            str(cli_witness_dir),
        ]
    )
    assert rc == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["passed"] is True
    assert report["lean_assembly_passed"] is True
    assert "fastCheckChunkAssemblyPruned_implies_global" in (
        cli_witness_dir / "BoundGlobalAssembly.lean"
    ).read_text(encoding="utf-8")


def test_l1_1_lean_pruned_assembly_and_symbolic_lift_to_closedloop() -> None:
    """Direct Lean 4 kernel proof using `fastCheckChunkAssemblyPruned_implies_global` + axiom audit."""
    if not _has_lean_mathlib():
        pytest.skip("Lean 4 + Mathlib not installed (set OED2_REQUIRE_LEAN=1 to require)")

    chunks = _make_settled_3chunk_trace()
    summaries = [summarize_chunk(ch) for ch in chunks]

    lines: list[str] = [
        "import FastClosedLoop",
        "open CVTL.AdaptiveOED.ObservationLedger",
        "open CVTL.AdaptiveOED.OptimalStopping",
        "open CVTL.AdaptiveOED.ClosedLoop",
        "open CVTL.AdaptiveOED.FastClosedLoop",
        "",
        "namespace L11BoundPrunedTest",
    ]
    for k, (ch, sm) in enumerate(zip(chunks, summaries)):
        blk_lines, _ = _emit_lean_blocked_list_defs(f"rawChunk{k}", "StepCertificate", [c.to_lean() for c in ch])
        lines.extend(blk_lines)
        lines.append(f"def sum{k} : ChunkSummary := {sm.to_lean()}")
        lines.append(f"theorem chain{k}_ok : fastCheckTraceChain rawChunk{k} false = true := by decide +kernel")
        lines.append(f"theorem nomSteps{k}_ok : rawChunk{k}.all nominalStepPhaseOk = true := by decide +kernel")
        lines.append(f"theorem nomLinks{k}_ok : checkNominalPhaseLinks rawChunk{k} = true := by decide +kernel")
        lines.append(f"theorem sum{k}_eq : summarizeChunk rawChunk{k} = some sum{k} := by rfl")
        lines.append("")

    lines.extend(
        [
            "def allRaw : List (List StepCertificate) := [rawChunk0, rawChunk1, rawChunk2]",
            "def allSums : List ChunkSummary := [sum0, sum1, sum2]",
            "",
            "theorem hmap : summarizeChunks allRaw = some allSums := by",
            "  refine summarizeChunks_cons_of_eq sum0_eq ?_",
            "  refine summarizeChunks_cons_of_eq sum1_eq ?_",
            "  exact summarizeChunks_cons_of_eq sum2_eq rfl",
            "",
            "theorem hchunks : ∀ ch ∈ allRaw,",
            "    fastCheckTraceChain ch false = true ∧",
            "    (true = true → ch.all nominalStepPhaseOk = true ∧ checkNominalPhaseLinks ch = true) := by",
            "  intro ch hc",
            "  simp only [allRaw, List.mem_cons, List.not_mem_nil, or_false] at hc",
            "  rcases hc with rfl | rfl | rfl",
            "  · exact ⟨chain0_ok, fun _ => ⟨nomSteps0_ok, nomLinks0_ok⟩⟩",
            "  · exact ⟨chain1_ok, fun _ => ⟨nomSteps1_ok, nomLinks1_ok⟩⟩",
            "  · exact ⟨chain2_ok, fun _ => ⟨nomSteps2_ok, nomLinks2_ok⟩⟩",
            "",
            "theorem pruned_assembly_ok :",
            "    fastCheckChunkAssemblyPruned allSums (fun s => s.last.now) true true true 20 200 30 1 4 20 (mkRat 1 200) = true := by",
            "  decide +kernel",
            "",
            "theorem original_closedloop_theorems_via_l1_1 :",
            "    checkTraceChain allRaw.flatten true = true ∧",
            "    checkNominalDescent allRaw.flatten = true ∧",
            "    hasColdWarmAndInteriorT2Support allRaw.flatten 20 200 30 = true ∧",
            "    hasCoolingDirection allRaw.flatten 20 200 1 = true ∧",
            "    checkSettlementEvidence allRaw.flatten 4 20 (mkRat 1 200) = true := by",
            "  have h := fastCheckChunkAssemblyPruned_implies_global allRaw allSums true true true",
            "    20 200 30 1 4 20 (mkRat 1 200) hmap hchunks pruned_assembly_ok",
            "  exact ⟨h.1, (h.2.1 rfl).1, (h.2.1 rfl).2.1, (h.2.1 rfl).2.2, h.2.2 rfl⟩",
            "",
            "#print axioms original_closedloop_theorems_via_l1_1",
            "end L11BoundPrunedTest",
            "",
        ]
    )

    res = _run_l1_1_lean_file("\n".join(lines), mod_name="L11BoundPrunedTest")
    assert res.returncode == 0, f"Lean failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "propext" in res.stdout and "Quot.sound" in res.stdout
    assert "sorryAx" not in res.stdout and "Lean.ofReduceBool" not in res.stdout and "Lean.trustCompiler" not in res.stdout


def test_l1_1_lean_boundary_tmax_eq_b1start_and_microsecond_freshness_traps() -> None:
    """Kernel-verify (`decide +kernel`) BOTH `tMaxOf s == b1Start` boundary AND `tEnd + 1e-6` freshness traps."""
    if not _has_lean_mathlib():
        pytest.skip("Lean 4 + Mathlib not installed (set OED2_REQUIRE_LEAN=1 to require)")

    chunks = _make_settled_3chunk_trace()
    summaries = [summarize_chunk(ch) for ch in chunks]

    lean_src = f"""
import FastClosedLoop
open CVTL.AdaptiveOED.ObservationLedger
open CVTL.AdaptiveOED.OptimalStopping
open CVTL.AdaptiveOED.ClosedLoop
open CVTL.AdaptiveOED.FastClosedLoop

namespace L11EdgeAndTrapTests

def s0 : ChunkSummary := {summaries[0].to_lean()}
def s1 : ChunkSummary := {summaries[1].to_lean()}
def s2 : ChunkSummary := {summaries[2].to_lean()}

-- 1. Exact boundary `tMaxOf s == b1Start (= 100)`: chunk MUST BE KEPT (non-strict `<=`)!
def s0Boundary : ChunkSummary :=
  {{ s0 with
    last := {{ s0.last with now := 100 }},
    goodT2 := s0.goodT2 ++ [(100, 15)],
    goodPa := s0.goodPa ++ [(100, 0)],
    goodPb := s0.goodPb ++ [(100, 0)] }}

def s1Trimmed : ChunkSummary :=
  {{ s1 with
    goodT2 := s1.goodT2.filter (fun p => decide (p.1 ≠ 105)),
    goodPa := s1.goodPa.filter (fun p => decide (p.1 ≠ 105)),
    goodPb := s1.goodPb.filter (fun p => decide (p.1 ≠ 105)) }}

def s0JustBelow : ChunkSummary :=
  {{ s0 with
    last := {{ s0.last with now := 100 - mkRat 1 1000000 }},
    goodT2 := s0.goodT2 ++ [(100 - mkRat 1 1000000, 15)],
    goodPa := s0.goodPa ++ [(100 - mkRat 1 1000000, 0)],
    goodPb := s0.goodPb ++ [(100 - mkRat 1 1000000, 0)] }}

theorem boundary_tmax_eq_b1Start_kept_and_below_pruned :
    chunkPointsBoundedBy s0Boundary s0Boundary.last.now = true ∧
    fastCheckSettlementEvidencePruned [s0Boundary, s1Trimmed, s2] (fun s => s.last.now) 4 20 (mkRat 1 200) = true ∧
    checkSettlementEvidenceFrom (summariesFirstOff [s0Boundary, s1Trimmed, s2]) s2.last.now
      ([s0Boundary, s1Trimmed, s2].flatMap (·.goodT2))
      ([s0Boundary, s1Trimmed, s2].flatMap (·.goodPa))
      ([s0Boundary, s1Trimmed, s2].flatMap (·.goodPb)) 4 20 (mkRat 1 200) = true ∧
    fastCheckSettlementEvidencePruned [s0JustBelow, s1Trimmed, s2] (fun s => s.last.now) 4 20 (mkRat 1 200) = false ∧
    checkSettlementEvidenceFrom (summariesFirstOff [s0JustBelow, s1Trimmed, s2]) s2.last.now
      ([s0JustBelow, s1Trimmed, s2].flatMap (·.goodT2))
      ([s0JustBelow, s1Trimmed, s2].flatMap (·.goodPa))
      ([s0JustBelow, s1Trimmed, s2].flatMap (·.goodPb)) 4 20 (mkRat 1 200) = false := by
  decide +kernel

-- 2. Sub-microsecond freshness trap `tEnd + 1e-6` (`220 + 1/1000000`) hidden in pre-settlement s0 & settle s2!
def tFutureUs : ℚ := s2.last.now + mkRat 1 1000000
def s0FutureT2 : ChunkSummary := {{ s0 with goodT2 := s0.goodT2 ++ [(tFutureUs, 15)] }}
def s0FuturePa : ChunkSummary := {{ s0 with goodPa := s0.goodPa ++ [(tFutureUs, 0)] }}
def s0FuturePb : ChunkSummary := {{ s0 with goodPb := s0.goodPb ++ [(tFutureUs, 0)] }}
def s2FutureT2 : ChunkSummary := {{ s2 with goodT2 := s2.goodT2 ++ [(tFutureUs, 15)] }}

def maxForBadPre (s : ChunkSummary) : ℚ :=
  if decide (s.last.now = s0.last.now) then tFutureUs else s.last.now

def maxForBadEnd (s : ChunkSummary) : ℚ :=
  if decide (s.last.now = s2.last.now) then tFutureUs else s.last.now

theorem microsecond_freshness_trap_tEnd_plus_1e6_rejected :
    chunkPointsBoundedBy s0FutureT2 s0FutureT2.last.now = false ∧
    chunkPointsBoundedBy s0FuturePa s0FuturePa.last.now = false ∧
    chunkPointsBoundedBy s0FuturePb s0FuturePb.last.now = false ∧
    chunkPointsBoundedBy s2FutureT2 s2FutureT2.last.now = false ∧
    fastCheckSettlementEvidencePruned [s0FutureT2, s1, s2] maxForBadPre 4 20 (mkRat 1 200) = false ∧
    fastCheckSettlementEvidencePruned [s0FuturePa, s1, s2] maxForBadPre 4 20 (mkRat 1 200) = false ∧
    fastCheckSettlementEvidencePruned [s0FuturePb, s1, s2] maxForBadPre 4 20 (mkRat 1 200) = false ∧
    fastCheckSettlementEvidencePruned [s0, s1, s2FutureT2] maxForBadEnd 4 20 (mkRat 1 200) = false ∧
    checkSettlementEvidenceFrom (summariesFirstOff [s0FutureT2, s1, s2]) s2.last.now
      ([s0FutureT2, s1, s2].flatMap (·.goodT2))
      ([s0FutureT2, s1, s2].flatMap (·.goodPa))
      ([s0FutureT2, s1, s2].flatMap (·.goodPb)) 4 20 (mkRat 1 200) = false := by
  decide +kernel

end L11EdgeAndTrapTests
"""
    res = _run_l1_1_lean_file(lean_src, mod_name="L11EdgeAndTrapTests")
    assert res.returncode == 0, f"Lean failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"


def test_l1_1_lean_standalone_chunk_summary_rejects_forged_future_tEnd_plus_1e6_astra27() -> None:
    """Astra #27 §4 mandatory standalone security test:
    An autonomous `ChunkSummary` list (WITHOUT bound raw chunks) where pre-settlement `s0`
    (`s0.last.now = 18 < b1Start = 100`) hides a forged future timestamp `tEnd + 1e-6` MUST be
    rejected by `verify_chunk_assembly_in_lean` (because standalone verification keeps full
    unpruned `fastCheckChunkAssembly`, NEVER pruning without a kernel-proved time bound!).
    """
    if not _has_lean_mathlib():
        pytest.skip("Lean 4 + Mathlib not installed (set OED2_REQUIRE_LEAN=1 to require)")

    chunks = _make_settled_3chunk_trace()
    summaries = [summarize_chunk(ch) for ch in chunks]
    t_future = summaries[-1].last.now + Fraction(1, 1_000_000)

    for field_name, val in (("good_t2", Fraction(15)), ("good_pa", Fraction(0)), ("good_pb", Fraction(0))):
        forged_s0 = replace(
            summaries[0],
            **{field_name: getattr(summaries[0], field_name) + ((t_future, val),)},
        )
        forged_summaries = [forged_s0, summaries[1], summaries[2]]

        # Python check rejects forged standalone summary
        py_ok, _ = check_chunk_assembly(
            forged_summaries,
            require_fresh_start=True,
            require_nominal_descent=True,
            require_settlement_evidence=True,
            t_cold_max_k=Fraction(20),
            t_warm_min_k=Fraction(200),
            max_allowed_temp_gap_k=Fraction(30),
            settle_min_block_samples=4,
            settle_max_gap_s=Fraction(20),
            settle_drift_tol_k=Fraction(1, 200),
        )
        assert py_ok is False

        # Lean standalone `verify_chunk_assembly_in_lean` proves `checkChunkAssembly ... = false`!
        res_false = verify_chunk_assembly_in_lean(
            forged_summaries,
            require_fresh_start=True,
            require_nominal_descent=True,
            require_settlement_evidence=True,
            t_cold_max_k=Fraction(20),
            t_warm_min_k=Fraction(200),
            max_allowed_temp_gap_k=Fraction(30),
            settle_min_block_samples=4,
            settle_max_gap_s=Fraction(20),
            settle_drift_tol_k=Fraction(1, 200),
            expected=False,
            use_fast_equivalence=True,
        )
        assert res_false.passed is True, (
            f"Standalone Lean assembly failed to reject forged {field_name} tEnd+1e-6:\n"
            f"{res_false.stdout}\n{res_false.stderr}"
        )

    # Also verify `expected=True` FAILS Lean compilation on forged good_t2 (proving no vacuous pass!)
    forged_t2_summaries = [
        replace(summaries[0], good_t2=summaries[0].good_t2 + ((t_future, Fraction(15)),)),
        summaries[1],
        summaries[2],
    ]
    res_true = verify_chunk_assembly_in_lean(
        forged_t2_summaries,
        require_fresh_start=True,
        require_nominal_descent=True,
        require_settlement_evidence=True,
        t_cold_max_k=Fraction(20),
        t_warm_min_k=Fraction(200),
        max_allowed_temp_gap_k=Fraction(30),
        settle_min_block_samples=4,
        settle_max_gap_s=Fraction(20),
        settle_drift_tol_k=Fraction(1, 200),
        expected=True,
        use_fast_equivalence=True,
    )
    assert res_true.passed is False
