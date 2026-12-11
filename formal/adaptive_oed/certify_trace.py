"""M5 — Lean 4 <-> Python Executable Certificate Bridge for OED2.

Converts real Python closed-loop step artifacts (`ObservationLedger` events,
`PlantConfig` limits, `PlantState`, `WindowDecision`, `ControlAction`,
`StoppingDecision`, `BeliefSnapshot`, finite-menu cost bounds, and signed
enthalpy step balances) into exact rational `StepCertificate` records matching
`formal/adaptive_oed/ClosedLoop.lean::checkStepCertificate`.

Provides:
1. Exact rational conversion & JSON serialization (`StepCertificate`,
   `WindowCertificate`, `MenuCertificate`, `RationalEvent`);
2. Fast bit-for-bit Python mirror validator (`check_step_certificate`);
3. Real Lean 4 kernel verifier (`verify_certificates_in_lean`) that generates
   a temporary `.lean` witness importing `ClosedLoop` and compiles it with
   `lean -DwarningAsError=true` using `decide +kernel`;
4. Campaign trace collector (`TraceCertificateCollector`) and audit entrypoints
   (`audit_certificates`) for M6 benchmark certificate auditing;
5. CLI:
   `python -m formal.adaptive_oed.certify_trace --trace <trace.json> --out <cert_report.json> [--run-lean]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from .contracts import (
    BeliefSnapshot,
    ControlAction,
    InputEvent,
    ObservationLedger,
    PlantConfig,
    PlantState,
    StoppingDecision,
    StoppingStatus,
    WindowDecision,
    WindowStatus,
)
from .physics import specific_heat_j_kg_k
from .windows import (
    ContinuousBudget,
    WindowPhysicsConfig,
    compute_dynamic_bounds,
    continuous_budget_coefficients,
)

RATIONAL_SCALE: int = 1_000_000_000  # 1e-9 (1 ns, 1 nW, 1 nJ precision)

LEAN_MODULES: tuple[str, ...] = (
    "ThermalState",
    "ObservationLedger",
    "PosteriorUpdate",
    "PredictiveRisk",
    "WindowOptimality",
    "ControlPolicy",
    "OptimalStopping",
    "ClosedLoop",
)

_STOPPING_TO_LEAN: dict[StoppingStatus, str] = {
    "continue": "StoppingStatus.Continue",
    "target_reached": "StoppingStatus.TargetReached",
    "diminishing_returns": "StoppingStatus.DiminishingReturns",
    "incomplete": "StoppingStatus.Incomplete",
}

_WINDOW_TO_LEAN: dict[WindowStatus, str] = {
    "within_model_budget": "WindowCertStatus.WithinModelBudget",
    "budget_unreachable": "WindowCertStatus.BudgetUnreachable",
    "span_unreachable": "WindowCertStatus.SpanUnreachable",
    "unresolved": "WindowCertStatus.Unresolved",
}

ActuatorMode = Literal["TRACK", "TRIP"]

_ACTUATOR_TO_LEAN: dict[ActuatorMode, str] = {
    "TRACK": "ActuatorMode.Track",
    "TRIP": "ActuatorMode.Trip",
}

RoundingMode = Literal["nearest", "ceil", "floor", "exact"]


# ---------------------------------------------------------------------------
# Exact rational conversion & Lean literal formatting
# ---------------------------------------------------------------------------


def to_rational(
    value: float | str | Fraction,
    *,
    scale: int = RATIONAL_SCALE,
    rounding: RoundingMode = "nearest",
) -> Fraction:
    """Convert a finite numeric value to an exact `Fraction` with monotone quantization."""
    if isinstance(value, Fraction):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a valid rational value")
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, str):
        return Fraction(value.strip())
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"cannot convert non-finite float to rational: {value!r}")
    if rounding == "exact":
        return Fraction(fval)
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}")
    scaled = fval * scale
    if rounding == "ceil":
        num = math.ceil(scaled)
    elif rounding == "floor":
        num = math.floor(scaled)
    elif rounding == "nearest":
        num = round(scaled)
    else:
        raise ValueError(f"unknown rounding mode: {rounding!r}")
    return Fraction(num, scale)


def fraction_to_json(q: Fraction) -> str:
    """Encode an exact `Fraction` losslessly for JSON."""
    return f"{q.numerator}/{q.denominator}" if q.denominator != 1 else str(q.numerator)


def fraction_from_json(raw: Any, *, scale: int = RATIONAL_SCALE) -> Fraction:
    """Decode a JSON rational from `'p/q'`, `{'num': p, 'den': q}`, `int`, or `float`."""
    if isinstance(raw, Fraction):
        return raw
    if isinstance(raw, dict) and "num" in raw and "den" in raw:
        return Fraction(int(raw["num"]), int(raw["den"]))
    return to_rational(raw, scale=scale)


def rat_to_lean(q: Fraction) -> str:
    """Render an exact `Fraction` as a Lean 4 `ℚ` expression."""
    num, den = q.numerator, q.denominator
    if den == 1:
        if num >= 0:
            return f"({num} : ℚ)"
        return f"(mkRat ({num}) 1)"
    num_s = f"({num})" if num < 0 else str(num)
    return f"(mkRat {num_s} {den})"


def str_to_lean(text: str) -> str:
    """Render a Python `str` as an escaped Lean 4 string literal."""
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def bool_to_lean(flag: bool) -> str:
    return "true" if flag else "false"


# ---------------------------------------------------------------------------
# Certificate dataclasses (1-to-1 with ClosedLoop.lean)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RationalEvent:
    """Exact rational measurement event mirroring `ObservationLedger.InputEvent ℚ`."""

    channel: str
    conversion_id: int
    sample_time_s: Fraction
    available_time_s: Fraction
    aperture_s: Fraction
    value: Fraction
    is_good: bool = True
    unit: str = ""
    source_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "conversion_id": self.conversion_id,
            "sample_time_s": fraction_to_json(self.sample_time_s),
            "available_time_s": fraction_to_json(self.available_time_s),
            "aperture_s": fraction_to_json(self.aperture_s),
            "value": fraction_to_json(self.value),
            "is_good": self.is_good,
            "unit": self.unit,
            "source_id": self.source_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RationalEvent:
        return cls(
            channel=str(data["channel"]),
            conversion_id=int(data["conversion_id"]),
            sample_time_s=fraction_from_json(data["sample_time_s"]),
            available_time_s=fraction_from_json(data["available_time_s"]),
            aperture_s=fraction_from_json(data["aperture_s"]),
            value=fraction_from_json(data["value"]),
            is_good=bool(data.get("is_good", True)),
            unit=str(data.get("unit", "")),
            source_id=str(data.get("source_id", "")),
        )

    @classmethod
    def from_input_event(
        cls,
        ev: InputEvent,
        *,
        scale: int = RATIONAL_SCALE,
    ) -> RationalEvent:
        val_q = to_rational(ev.value, scale=scale) if math.isfinite(ev.value) else Fraction(0, 1)
        is_good = (ev.quality == "good") and math.isfinite(ev.value)
        return cls(
            channel=ev.channel,
            conversion_id=int(ev.conversion_id),
            sample_time_s=to_rational(ev.sample_time_s, scale=scale),
            available_time_s=to_rational(ev.available_time_s, scale=scale),
            aperture_s=to_rational(ev.aperture_s, scale=scale),
            value=val_q,
            is_good=is_good,
            unit=ev.unit,
            source_id=ev.source_id,
        )

    def to_lean(self) -> str:
        return (
            f"{{ id := ⟨{str_to_lean(self.channel)}, {self.conversion_id}⟩, "
            f"sampleTime := {rat_to_lean(self.sample_time_s)}, "
            f"availableTime := {rat_to_lean(self.available_time_s)}, "
            f"aperture := {rat_to_lean(self.aperture_s)}, "
            f"value := {rat_to_lean(self.value)}, "
            f"isGood := {bool_to_lean(self.is_good)} }}"
        )


@dataclass(frozen=True)
class WindowCertificate:
    """Exact rational window-optimality certificate mirroring `ClosedLoop.WindowCertificate`."""

    a_eff: Fraction
    b_eff: Fraction
    d_eff: Fraction
    l_min: Fraction
    l_max: Fraction
    quantum: Fraction
    n_grid: int
    chosen_idx: int
    target_err: Fraction
    domain_valid: bool
    claimed_status: WindowStatus
    reason: str = ""

    def point(self, k: int) -> Fraction:
        return self.l_min + Fraction(k, 1) * self.quantum

    def eval_at(self, k: int) -> Fraction:
        length = self.point(k)
        return self.a_eff / length + self.b_eff + self.d_eff * length

    def to_dict(self) -> dict[str, Any]:
        return {
            "a_eff": fraction_to_json(self.a_eff),
            "b_eff": fraction_to_json(self.b_eff),
            "d_eff": fraction_to_json(self.d_eff),
            "l_min": fraction_to_json(self.l_min),
            "l_max": fraction_to_json(self.l_max),
            "quantum": fraction_to_json(self.quantum),
            "n_grid": self.n_grid,
            "chosen_idx": self.chosen_idx,
            "target_err": fraction_to_json(self.target_err),
            "domain_valid": self.domain_valid,
            "claimed_status": self.claimed_status,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WindowCertificate:
        return cls(
            a_eff=fraction_from_json(data["a_eff"]),
            b_eff=fraction_from_json(data["b_eff"]),
            d_eff=fraction_from_json(data["d_eff"]),
            l_min=fraction_from_json(data["l_min"]),
            l_max=fraction_from_json(data["l_max"]),
            quantum=fraction_from_json(data["quantum"]),
            n_grid=int(data["n_grid"]),
            chosen_idx=int(data["chosen_idx"]),
            target_err=fraction_from_json(data["target_err"]),
            domain_valid=bool(data["domain_valid"]),
            claimed_status=data["claimed_status"],
            reason=str(data.get("reason", "")),
        )

    def to_lean(self) -> str:
        lean_status = _WINDOW_TO_LEAN[self.claimed_status]
        return (
            "{\n"
            f"      aEff := {rat_to_lean(self.a_eff)}\n"
            f"      bEff := {rat_to_lean(self.b_eff)}\n"
            f"      dEff := {rat_to_lean(self.d_eff)}\n"
            f"      lMin := {rat_to_lean(self.l_min)}\n"
            f"      lMax := {rat_to_lean(self.l_max)}\n"
            f"      quantum := {rat_to_lean(self.quantum)}\n"
            f"      nGrid := {self.n_grid}\n"
            f"      chosenIdx := {self.chosen_idx}\n"
            f"      targetErr := {rat_to_lean(self.target_err)}\n"
            f"      domainValid := {bool_to_lean(self.domain_valid)}\n"
            f"      claimedStatus := {lean_status}\n"
            "    }"
        )


@dataclass(frozen=True)
class MenuOptionCert:
    """Finite-menu action candidate with rational cost interval `[cost_lo, cost_hi]`."""

    mode_id: str
    power_w: Fraction
    cost_lo: Fraction
    cost_hi: Fraction
    admissible: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode_id": self.mode_id,
            "power_w": fraction_to_json(self.power_w),
            "cost_lo": fraction_to_json(self.cost_lo),
            "cost_hi": fraction_to_json(self.cost_hi),
            "admissible": self.admissible,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MenuOptionCert:
        return cls(
            mode_id=str(data["mode_id"]),
            power_w=fraction_from_json(data["power_w"]),
            cost_lo=fraction_from_json(data["cost_lo"]),
            cost_hi=fraction_from_json(data["cost_hi"]),
            admissible=bool(data["admissible"]),
        )

    def to_lean(self) -> str:
        return (
            f"{{ modeId := {str_to_lean(self.mode_id)}, "
            f"powerW := {rat_to_lean(self.power_w)}, "
            f"costLo := {rat_to_lean(self.cost_lo)}, "
            f"costHi := {rat_to_lean(self.cost_hi)}, "
            f"admissible := {bool_to_lean(self.admissible)} }}"
        )


@dataclass(frozen=True)
class MenuCertificate:
    """Finite-menu interval-cost optimality certificate mirroring `ClosedLoop.MenuCertificate`.

    When candidate cost intervals overlap, `possible_winners` lists all non-dominated
    admissible options (`opt.cost_lo <= min_j(opt_j.cost_hi)`), and `tie_break_rule`
    documents the deterministic selector rule.
    """

    options: tuple[MenuOptionCert, ...]
    chosen_mode_id: str
    chosen_power_w: Fraction
    chosen_cost_lo: Fraction
    chosen_cost_hi: Fraction
    possible_winners: tuple[str, ...] = ()
    tie_break_rule: str = "deterministic_first_argmin_on_nominal_cost"

    def to_dict(self) -> dict[str, Any]:
        return {
            "options": [o.to_dict() for o in self.options],
            "chosen_mode_id": self.chosen_mode_id,
            "chosen_power_w": fraction_to_json(self.chosen_power_w),
            "chosen_cost_lo": fraction_to_json(self.chosen_cost_lo),
            "chosen_cost_hi": fraction_to_json(self.chosen_cost_hi),
            "possible_winners": list(self.possible_winners),
            "tie_break_rule": self.tie_break_rule,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MenuCertificate:
        opts = tuple(MenuOptionCert.from_dict(o) for o in data["options"])
        pw = tuple(str(x) for x in data.get("possible_winners", ()))
        if not pw:
            pw = compute_possible_winners(opts)
        return cls(
            options=opts,
            chosen_mode_id=str(data["chosen_mode_id"]),
            chosen_power_w=fraction_from_json(data["chosen_power_w"]),
            chosen_cost_lo=fraction_from_json(data["chosen_cost_lo"]),
            chosen_cost_hi=fraction_from_json(data["chosen_cost_hi"]),
            possible_winners=pw,
            tie_break_rule=str(
                data.get("tie_break_rule", "deterministic_first_argmin_on_nominal_cost")
            ),
        )

    def to_lean(self) -> str:
        opts_lean = ",\n        ".join(o.to_lean() for o in self.options)
        opts_block = f"[\n        {opts_lean}\n      ]" if self.options else "[]"
        return (
            "{\n"
            f"      options := {opts_block}\n"
            f"      chosenModeId := {str_to_lean(self.chosen_mode_id)}\n"
            f"      chosenPowerW := {rat_to_lean(self.chosen_power_w)}\n"
            f"      chosenCostLo := {rat_to_lean(self.chosen_cost_lo)}\n"
            f"      chosenCostHi := {rat_to_lean(self.chosen_cost_hi)}\n"
            "    }"
        )


@dataclass(frozen=True)
class ThermalStepLedger:
    """Thermal capacity and signed energy-balance step data (SI units: J/K and J)."""

    c_real_j_per_k: float
    c_virt_j_per_k: float
    d_h_real_j: float = 0.0
    e_in_j: float = 0.0
    e_out_j: float = 0.0
    energy_tol_j: float = 1e-6


@dataclass(frozen=True)
class StepCertificate:
    """Exact rational closed-loop step certificate mirroring `ClosedLoop.StepCertificate`."""

    # Thermal capacities & signed energy balance
    c_real: Fraction
    c_virt: Fraction
    d_h_real: Fraction
    e_in: Fraction
    e_out: Fraction
    energy_tol: Fraction
    # Causal deduplicated ledger & history link
    now: Fraction
    events: tuple[RationalEvent, ...]
    bad_events: tuple[RationalEvent, ...]
    prior_ledger_valid: bool
    prior_unique_count: int
    min_required_samples: int
    # Applied control, physical limits, & deadline-miss fallback flag
    power_w: Fraction
    p_env: Fraction
    p_prev: Fraction
    slew_up: Fraction
    slew_down: Fraction
    p_no_rev: Fraction
    deadline_missed: bool
    # Stopping diagnostics & claimed verdict
    coverage: Fraction
    min_coverage: Fraction
    max_sd: Fraction
    target_sd: Fraction
    calibrated: bool
    best_marginal_gain: Fraction
    gain_threshold: Fraction
    allow_diminishing_stop: bool
    horizon_exhausted: bool
    feasible_menu_nonempty: bool
    claimed_stop: StoppingStatus
    # Optional window-optimality and finite-menu certificates
    window_cert: WindowCertificate | None = None
    menu_cert: MenuCertificate | None = None
    actuator_mode: ActuatorMode = "TRACK"
    # Audit metadata (not part of Lean struct; preserved in JSON receipts)
    step_index: int = 0
    label: str = ""
    time_unit: str = "s"
    power_unit: str = "W"
    energy_unit: str = "J"
    history_event_ids: tuple[tuple[str, int], ...] = ()
    stopping_reason: str = ""
    fallback_reason: str = ""
    publication_binding_sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "label": self.label,
            "units": {
                "time": self.time_unit,
                "power": self.power_unit,
                "energy": self.energy_unit,
            },
            "c_real": fraction_to_json(self.c_real),
            "c_virt": fraction_to_json(self.c_virt),
            "d_h_real": fraction_to_json(self.d_h_real),
            "e_in": fraction_to_json(self.e_in),
            "e_out": fraction_to_json(self.e_out),
            "energy_tol": fraction_to_json(self.energy_tol),
            "now": fraction_to_json(self.now),
            "events": [e.to_dict() for e in self.events],
            "bad_events": [e.to_dict() for e in self.bad_events],
            "prior_ledger_valid": self.prior_ledger_valid,
            "prior_unique_count": self.prior_unique_count,
            "min_required_samples": self.min_required_samples,
            "history_event_ids": [[ch, cid] for ch, cid in self.history_event_ids],
            "power_w": fraction_to_json(self.power_w),
            "p_env": fraction_to_json(self.p_env),
            "p_prev": fraction_to_json(self.p_prev),
            "slew_up": fraction_to_json(self.slew_up),
            "slew_down": fraction_to_json(self.slew_down),
            "p_no_rev": fraction_to_json(self.p_no_rev),
            "deadline_missed": self.deadline_missed,
            "actuator_mode": self.actuator_mode,
            "coverage": fraction_to_json(self.coverage),
            "min_coverage": fraction_to_json(self.min_coverage),
            "max_sd": fraction_to_json(self.max_sd),
            "target_sd": fraction_to_json(self.target_sd),
            "calibrated": self.calibrated,
            "best_marginal_gain": fraction_to_json(self.best_marginal_gain),
            "gain_threshold": fraction_to_json(self.gain_threshold),
            "allow_diminishing_stop": self.allow_diminishing_stop,
            "horizon_exhausted": self.horizon_exhausted,
            "feasible_menu_nonempty": self.feasible_menu_nonempty,
            "claimed_stop": self.claimed_stop,
            "stopping_reason": self.stopping_reason,
            "fallback_reason": self.fallback_reason,
            "publication_binding_sha256": self.publication_binding_sha256,
            "window_cert": self.window_cert.to_dict() if self.window_cert is not None else None,
            "menu_cert": self.menu_cert.to_dict() if self.menu_cert is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepCertificate:
        units = data.get("units", {})
        win_raw = data.get("window_cert")
        menu_raw = data.get("menu_cert")
        hist_raw = data.get("history_event_ids", ())
        return cls(
            c_real=fraction_from_json(data["c_real"]),
            c_virt=fraction_from_json(data["c_virt"]),
            d_h_real=fraction_from_json(data["d_h_real"]),
            e_in=fraction_from_json(data["e_in"]),
            e_out=fraction_from_json(data["e_out"]),
            energy_tol=fraction_from_json(data["energy_tol"]),
            now=fraction_from_json(data["now"]),
            events=tuple(RationalEvent.from_dict(e) for e in data.get("events", ())),
            bad_events=tuple(RationalEvent.from_dict(e) for e in data.get("bad_events", ())),
            prior_ledger_valid=bool(data.get("prior_ledger_valid", True)),
            prior_unique_count=int(data.get("prior_unique_count", 0)),
            min_required_samples=int(data.get("min_required_samples", 1)),
            power_w=fraction_from_json(data["power_w"]),
            p_env=fraction_from_json(data["p_env"]),
            p_prev=fraction_from_json(data["p_prev"]),
            slew_up=fraction_from_json(data["slew_up"]),
            slew_down=fraction_from_json(data["slew_down"]),
            p_no_rev=fraction_from_json(data["p_no_rev"]),
            deadline_missed=bool(data.get("deadline_missed", False)),
            actuator_mode=data.get("actuator_mode", "TRACK"),
            coverage=fraction_from_json(data["coverage"]),
            min_coverage=fraction_from_json(data["min_coverage"]),
            max_sd=fraction_from_json(data["max_sd"]),
            target_sd=fraction_from_json(data["target_sd"]),
            calibrated=bool(data["calibrated"]),
            best_marginal_gain=fraction_from_json(data["best_marginal_gain"]),
            gain_threshold=fraction_from_json(data["gain_threshold"]),
            allow_diminishing_stop=bool(data["allow_diminishing_stop"]),
            horizon_exhausted=bool(data["horizon_exhausted"]),
            feasible_menu_nonempty=bool(data["feasible_menu_nonempty"]),
            claimed_stop=data["claimed_stop"],
            window_cert=WindowCertificate.from_dict(win_raw) if win_raw is not None else None,
            menu_cert=MenuCertificate.from_dict(menu_raw) if menu_raw is not None else None,
            step_index=int(data.get("step_index", 0)),
            label=str(data.get("label", "")),
            time_unit=str(units.get("time", "s")),
            power_unit=str(units.get("power", "W")),
            energy_unit=str(units.get("energy", "J")),
            history_event_ids=tuple((str(pair[0]), int(pair[1])) for pair in hist_raw),
            stopping_reason=str(data.get("stopping_reason", "")),
            fallback_reason=str(data.get("fallback_reason", "")),
            publication_binding_sha256=str(data.get("publication_binding_sha256", "")),
        )

    def to_lean(self) -> str:
        ev_block = (
            "[\n      " + ",\n      ".join(e.to_lean() for e in self.events) + "\n    ]"
            if self.events
            else "[]"
        )
        bad_block = (
            "[\n      " + ",\n      ".join(e.to_lean() for e in self.bad_events) + "\n    ]"
            if self.bad_events
            else "[]"
        )
        win_block = "none" if self.window_cert is None else f"some {self.window_cert.to_lean()}"
        menu_block = "none" if self.menu_cert is None else f"some {self.menu_cert.to_lean()}"
        lean_stop = _STOPPING_TO_LEAN[self.claimed_stop]
        return (
            "{\n"
            f"    cReal := {rat_to_lean(self.c_real)}\n"
            f"    cVirt := {rat_to_lean(self.c_virt)}\n"
            f"    dHReal := {rat_to_lean(self.d_h_real)}\n"
            f"    eIn := {rat_to_lean(self.e_in)}\n"
            f"    eOut := {rat_to_lean(self.e_out)}\n"
            f"    energyTol := {rat_to_lean(self.energy_tol)}\n"
            f"    now := {rat_to_lean(self.now)}\n"
            f"    events := {ev_block}\n"
            f"    badEvents := {bad_block}\n"
            f"    priorLedgerValid := {bool_to_lean(self.prior_ledger_valid)}\n"
            f"    priorUniqueCount := {self.prior_unique_count}\n"
            f"    minRequiredSamples := {self.min_required_samples}\n"
            f"    powerW := {rat_to_lean(self.power_w)}\n"
            f"    pEnv := {rat_to_lean(self.p_env)}\n"
            f"    pPrev := {rat_to_lean(self.p_prev)}\n"
            f"    slewUp := {rat_to_lean(self.slew_up)}\n"
            f"    slewDown := {rat_to_lean(self.slew_down)}\n"
            f"    pNoRev := {rat_to_lean(self.p_no_rev)}\n"
            f"    deadlineMissed := {bool_to_lean(self.deadline_missed)}\n"
            f"    actuatorMode := {_ACTUATOR_TO_LEAN[self.actuator_mode]}\n"
            f"    coverage := {rat_to_lean(self.coverage)}\n"
            f"    minCoverage := {rat_to_lean(self.min_coverage)}\n"
            f"    maxSd := {rat_to_lean(self.max_sd)}\n"
            f"    targetSd := {rat_to_lean(self.target_sd)}\n"
            f"    calibrated := {bool_to_lean(self.calibrated)}\n"
            f"    bestMarginalGain := {rat_to_lean(self.best_marginal_gain)}\n"
            f"    gainThreshold := {rat_to_lean(self.gain_threshold)}\n"
            f"    allowDiminishingStop := {bool_to_lean(self.allow_diminishing_stop)}\n"
            f"    horizonExhausted := {bool_to_lean(self.horizon_exhausted)}\n"
            f"    feasibleMenuNonempty := {bool_to_lean(self.feasible_menu_nonempty)}\n"
            f"    claimedStop := {lean_stop}\n"
            f"    windowCert := {win_block}\n"
            f"    menuCert := {menu_block}\n"
            "  }"
        )


# ---------------------------------------------------------------------------
# Conversion helpers from real Python artifacts
# ---------------------------------------------------------------------------


def compute_possible_winners(options: Sequence[MenuOptionCert]) -> tuple[str, ...]:
    """Return all admissible menu options that are not strictly dominated by any other option's interval."""
    admissible = [o for o in options if o.admissible]
    if not admissible:
        return ()
    min_hi = min(o.cost_hi for o in admissible)
    return tuple(o.mode_id for o in admissible if o.cost_lo <= min_hi)


def build_menu_certificate(
    *,
    candidates: Sequence[tuple[str, float, float, float]],
    chosen_mode_id: str,
    chosen_power_w: float,
    p_env_w: float,
    p_prev_w: float,
    slew_up_w: float,
    slew_down_w: float,
    p_no_rev_w: float,
    tie_break_rule: str = "deterministic_first_argmin_on_nominal_cost",
    scale: int = RATIONAL_SCALE,
) -> MenuCertificate:
    """Build an exact rational `MenuCertificate` from candidate `(mode_id, power_w, cost_lo, cost_hi)` tuples."""
    p_env_q = to_rational(p_env_w, scale=scale)
    p_prev_q = to_rational(p_prev_w, scale=scale)
    slew_up_q = to_rational(slew_up_w, scale=scale, rounding="ceil")
    slew_dn_q = to_rational(slew_down_w, scale=scale, rounding="ceil")
    p_norev_q = to_rational(p_no_rev_w, scale=scale)

    def _is_adm(pq: Fraction) -> bool:
        return (
            Fraction(0) <= pq <= p_env_q
            and p_prev_q - slew_dn_q <= pq <= p_prev_q + slew_up_q
            and pq <= p_norev_q
        )

    opts: list[MenuOptionCert] = []
    chosen_lo = Fraction(0)
    chosen_hi = Fraction(0)
    chosen_p_q = to_rational(chosen_power_w, scale=scale)
    matched = False
    for mode_id, p_w, c_lo, c_hi in candidates:
        pq = to_rational(p_w, scale=scale)
        lo_q = to_rational(c_lo, scale=scale)
        hi_q = to_rational(c_hi, scale=scale)
        adm = _is_adm(pq)
        opts.append(
            MenuOptionCert(
                mode_id=mode_id,
                power_w=pq,
                cost_lo=lo_q,
                cost_hi=hi_q,
                admissible=adm,
            )
        )
        if not matched and mode_id == chosen_mode_id and pq == chosen_p_q:
            chosen_lo = lo_q
            chosen_hi = hi_q
            matched = True

    if not matched and opts:
        # Preserve claimed choice faithfully even if absent (will be caught by checker)
        for o in opts:
            if o.mode_id == chosen_mode_id:
                chosen_lo = o.cost_lo
                chosen_hi = o.cost_hi
                break

    opts_t = tuple(opts)
    return MenuCertificate(
        options=opts_t,
        chosen_mode_id=chosen_mode_id,
        chosen_power_w=chosen_p_q,
        chosen_cost_lo=chosen_lo,
        chosen_cost_hi=chosen_hi,
        possible_winners=compute_possible_winners(opts_t),
        tie_break_rule=tie_break_rule,
    )


def build_window_certificate(
    window_decision: WindowDecision,
    *,
    temp_k: float,
    config: PlantConfig,
    belief: BeliefSnapshot | None = None,
    physics: WindowPhysicsConfig | None = None,
    target_error_w: float | None = None,
    target_span_k: float | None = None,
    remaining_horizon_s: float | None = None,
    applied_power_w: float = 0.0,
    cp_rel_unc_override: float | None = None,
    budget: ContinuousBudget | None = None,
    scale: int = RATIONAL_SCALE,
) -> WindowCertificate:
    """Convert a real `WindowDecision` + physical parameters into an exact `WindowCertificate`."""
    phys = (
        physics
        if physics is not None
        else WindowPhysicsConfig(quantum_s=config.ls218_poll_interval_s)
    )
    t_err = float(config.target_sd_w if target_error_w is None else target_error_w)
    t_span = float(config.target_resolution_k if target_span_k is None else target_span_k)
    rem_h = float(
        max(config.max_horizon_s - window_decision.start_s, 0.0)
        if remaining_horizon_s is None
        else remaining_horizon_s
    )

    domain_valid = (
        math.isfinite(temp_k)
        and math.isfinite(window_decision.cooling_rate_k_per_s)
        and math.isfinite(t_err)
        and math.isfinite(t_span)
        and 2.0 <= temp_k <= config.t_max_safe_k
        and t_err > 0.0
        and t_span > 0.0
        and rem_h > 0.0
    )

    if not domain_valid:
        return WindowCertificate(
            a_eff=Fraction(0),
            b_eff=Fraction(0),
            d_eff=Fraction(0),
            l_min=Fraction(1),
            l_max=Fraction(0),
            quantum=Fraction(1),
            n_grid=0,
            chosen_idx=0,
            target_err=Fraction(1),
            domain_valid=False,
            claimed_status=window_decision.status,
            reason=window_decision.reason,
        )

    rate = abs(float(window_decision.cooling_rate_k_per_s))
    b = (
        budget
        if budget is not None
        else continuous_budget_coefficients(
            temp_k=temp_k,
            belief=belief,
            config=config,
            physics=phys,
            applied_power_w=applied_power_w,
            cp_rel_unc_override=cp_rel_unc_override,
        )
    )
    l_min, l_max = compute_dynamic_bounds(
        budget=b,
        rate_k_per_s=rate,
        config=config,
        physics=phys,
        target_error_w=t_err,
        target_span_k=t_span,
        remaining_horizon_s=rem_h,
    )
    quantum = max(float(phys.quantum_s), 0.05)

    a_eff_q = to_rational(b.endpoint_error_j + b.timing_coeff_j_s_per_k * rate, scale=scale)
    b_eff_q = to_rational(b.power_floor_w + b.capacity_error_j_per_k * rate, scale=scale)
    d_eff_q = to_rational(b.drift_w_per_s + 0.5 * b.curve_slope_w_per_k * rate, scale=scale)
    l_min_q = to_rational(l_min, scale=scale)
    l_max_q = to_rational(l_max, scale=scale)
    quantum_q = to_rational(quantum, scale=scale)
    target_err_q = to_rational(t_err, scale=scale)

    if l_max_q < l_min_q:
        n_grid = 0
        chosen_idx = 0
    else:
        n_grid = int((l_max_q - l_min_q) // quantum_q)
        raw_idx = (window_decision.duration_s - l_min) / quantum
        rounded_idx = round(raw_idx)
        # Catch off-grid tampering without silently snapping to a nearby valid index.
        if rounded_idx < 0 or abs(raw_idx - rounded_idx) > 1e-4:
            chosen_idx = n_grid + 1
        else:
            chosen_idx = rounded_idx

    return WindowCertificate(
        a_eff=a_eff_q,
        b_eff=b_eff_q,
        d_eff=d_eff_q,
        l_min=l_min_q,
        l_max=l_max_q,
        quantum=quantum_q,
        n_grid=n_grid,
        chosen_idx=chosen_idx,
        target_err=target_err_q,
        domain_valid=True,
        claimed_status=window_decision.status,
        reason=window_decision.reason,
    )


def snapshot_plant_energy(plant: Any) -> tuple[float, float, float]:
    """Auditor-only snapshot of `(sum_enthalpies_j, cum_e_in_plus_bg_j, cum_e_cool_j)` from `CoupledCryoPlant`."""
    h_tot = float(sum(plant._enthalpies))
    e_in_tot = float(plant._cum_e_in_j + plant._cum_e_bg_j)
    e_cool_tot = float(plant._cum_e_cool_j)
    return h_tot, e_in_tot, e_cool_tot


def nominal_real_heat_capacity_j_per_k(temp_k: float, config: PlantConfig) -> float:
    """Nominal positive real fixture + stage-2 heat capacity [J/K] at `temp_k`."""
    t = min(max(float(temp_k), 2.0), 320.0)
    m_cu = config.nominal_fixture_mass_cu_kg + config.nominal_stage2_mass_cu_kg
    return float(
        m_cu * specific_heat_j_kg_k("copper_ofhc", t)
        + 0.10 * specific_heat_j_kg_k("ss304", t)
    )


def build_step_certificate(
    *,
    state: PlantState,
    config: PlantConfig,
    action: ControlAction,
    belief: BeliefSnapshot,
    ledger: ObservationLedger | None = None,
    events: Sequence[InputEvent] = (),
    bad_events: Sequence[InputEvent] = (),
    prior_ledger_valid: bool = True,
    prior_unique_count: int = 0,
    min_required_samples: int = 1,
    history_event_ids: Sequence[tuple[str, int]] = (),
    dt_s: float | None = None,
    p_prev_w: float | None = None,
    power_w_override: float | None = None,
    p_no_rev_w: float | None = None,
    deadline_missed: bool | None = None,
    thermal: ThermalStepLedger | None = None,
    c_virt_j_per_k: float = 120.0,
    stopping_decision: StoppingDecision | None = None,
    min_coverage: float = 0.85,
    gain_threshold: float = 0.025,
    allow_diminishing_stop: bool = False,
    horizon_exhausted: bool | None = None,
    feasible_menu_nonempty: bool = True,
    window_cert: WindowCertificate | None = None,
    window_decision: WindowDecision | None = None,
    window_physics: WindowPhysicsConfig | None = None,
    menu_cert: MenuCertificate | None = None,
    step_index: int = 0,
    label: str = "",
    scale: int = RATIONAL_SCALE,
) -> StepCertificate:
    """Convert real Python step artifacts into an exact rational `StepCertificate`.

    Faithfully preserves all claimed values without silently repairing violations,
    so both Python and Lean catch any corrupted or out-of-spec decision.
    """
    step_dt = float(config.dt_control_s if dt_s is None else dt_s)
    t2_ref = (
        float(state.t2_latest_k)
        if state.t2_latest_k is not None and math.isfinite(state.t2_latest_k)
        else float(config.t_init_k)
    )

    # 1. Thermal capacity & signed energy balance
    if thermal is not None:
        c_real_q = to_rational(thermal.c_real_j_per_k, scale=scale)
        c_virt_q = to_rational(thermal.c_virt_j_per_k, scale=scale)
        dh_q = to_rational(thermal.d_h_real_j, scale=scale)
        e_in_q = to_rational(thermal.e_in_j, scale=scale)
        e_out_q = to_rational(thermal.e_out_j, scale=scale)
        e_tol_q = to_rational(thermal.energy_tol_j, scale=scale, rounding="ceil")
    else:
        c_real_val = (
            window_decision.local_c_j_per_k
            if (window_decision is not None and window_decision.local_c_j_per_k > 0.0)
            else nominal_real_heat_capacity_j_per_k(t2_ref, config)
        )
        c_real_q = to_rational(c_real_val, scale=scale)
        c_virt_q = to_rational(c_virt_j_per_k, scale=scale)
        dh_q = Fraction(0)
        e_in_q = Fraction(0)
        e_out_q = Fraction(0)
        e_tol_q = to_rational(1e-6 * max(step_dt, 1e-3), scale=scale, rounding="ceil")

    # 2. Events & bad/dropped events
    rat_events = tuple(RationalEvent.from_input_event(ev, scale=scale) for ev in events)
    rat_bad = tuple(RationalEvent.from_input_event(ev, scale=scale) for ev in bad_events)
    now_q = to_rational(state.now_s, scale=scale)

    # 3. Control limits & deadline-miss fallback
    p_cmd_val = float(action.power_w if power_w_override is None else power_w_override)
    p_prev_val = float(state.last_applied_power_w if p_prev_w is None else p_prev_w)
    p_norev_val = float(config.p_max_w if p_no_rev_w is None else p_no_rev_w)
    dl_missed = bool(action.fallback_used if deadline_missed is None else deadline_missed)

    power_q = to_rational(p_cmd_val, scale=scale)
    p_env_q = to_rational(config.p_max_w, scale=scale)
    p_prev_q = to_rational(p_prev_val, scale=scale)
    slew_up_q = to_rational(config.slew_up_w_per_s * step_dt, scale=scale, rounding="ceil")
    slew_dn_q = to_rational(config.slew_down_w_per_s * step_dt, scale=scale, rounding="ceil")
    p_norev_q = to_rational(p_norev_val, scale=scale)

    # 4. Stopping diagnostics
    stop_dec = stopping_decision if stopping_decision is not None else action.stopping_decision
    if stop_dec is not None:
        cov_val = float(stop_dec.domain_coverage_frac)
        max_sd_val = float(stop_dec.achieved_max_sd_w)
        target_sd_val = float(stop_dec.target_sd_w)
        marg_gain_val = (
            float(stop_dec.marginal_gain_w_per_hr)
            if stop_dec.marginal_gain_w_per_hr is not None
            and math.isfinite(stop_dec.marginal_gain_w_per_hr)
            else float(gain_threshold)
        )
        claimed_stop: StoppingStatus = stop_dec.status
        stop_reason = stop_dec.reason
    else:
        n_grid = max(len(belief.visited_mask), 1)
        cov_val = float(sum(1 for v in belief.visited_mask if v)) / float(n_grid)
        max_sd_val = max(belief.q2_sd_w) if belief.q2_sd_w else math.inf
        target_sd_val = float(config.target_sd_w)
        marg_gain_val = float(gain_threshold)
        claimed_stop = "incomplete" if action.mode == "stop" else "continue"
        stop_reason = action.reason

    # Replace +inf max_sd with finite sentinel strictly above target_sd
    if not math.isfinite(max_sd_val) and max_sd_val > 0.0:
        max_sd_val = max(target_sd_val + 1000.0, 1_000_000.0)

    hz_exhausted = (
        bool(horizon_exhausted)
        if horizon_exhausted is not None
        else bool(
            state.done
            or state.now_s >= config.max_horizon_s - config.dt_control_s
            or (action.mode == "stop" and claimed_stop == "incomplete")
        )
    )

    # 5. Optional window certificate
    win_dec = window_decision if window_decision is not None else action.window_decision
    final_win_cert = window_cert
    if final_win_cert is None and win_dec is not None:
        final_win_cert = build_window_certificate(
            win_dec,
            temp_k=t2_ref,
            config=config,
            belief=belief,
            physics=window_physics,
            applied_power_w=p_prev_val,
            scale=scale,
        )

    hist_ids = (
        tuple((str(ch), int(cid)) for ch, cid in history_event_ids)
        if history_event_ids
        else (
            tuple((ev.channel, int(ev.conversion_id)) for ev in ledger.events[-16:])
            if ledger is not None
            else ()
        )
    )

    return StepCertificate(
        c_real=c_real_q,
        c_virt=c_virt_q,
        d_h_real=dh_q,
        e_in=e_in_q,
        e_out=e_out_q,
        energy_tol=e_tol_q,
        now=now_q,
        events=rat_events,
        bad_events=rat_bad,
        prior_ledger_valid=bool(prior_ledger_valid),
        prior_unique_count=int(prior_unique_count),
        min_required_samples=int(min_required_samples),
        power_w=power_q,
        p_env=p_env_q,
        p_prev=p_prev_q,
        slew_up=slew_up_q,
        slew_down=slew_dn_q,
        p_no_rev=p_norev_q,
        deadline_missed=dl_missed,
        coverage=to_rational(cov_val, scale=scale),
        min_coverage=to_rational(min_coverage, scale=scale),
        max_sd=to_rational(max_sd_val, scale=scale),
        target_sd=to_rational(target_sd_val, scale=scale),
        calibrated=not bool(belief.miscalibration_flag),
        best_marginal_gain=to_rational(marg_gain_val, scale=scale),
        gain_threshold=to_rational(gain_threshold, scale=scale),
        allow_diminishing_stop=bool(allow_diminishing_stop),
        horizon_exhausted=hz_exhausted,
        feasible_menu_nonempty=bool(feasible_menu_nonempty),
        claimed_stop=claimed_stop,
        window_cert=final_win_cert,
        menu_cert=menu_cert,
        step_index=int(step_index),
        label=label,
        history_event_ids=hist_ids,
        stopping_reason=stop_reason,
        fallback_reason=action.reason if dl_missed else "",
    )


# ---------------------------------------------------------------------------
# Fast Python mirror validator (exact 1-to-1 parity with ClosedLoop.lean)
# ---------------------------------------------------------------------------


def accepted_count(cert: StepCertificate) -> int:
    """Count accepted good-quality events in the current batch (mirrors `ClosedLoop.acceptedCount`)."""
    return sum(1 for ev in cert.events if ev.is_good)


def safe_fallback_power_rat(cert: StepCertificate) -> Fraction:
    """Exact rational safe fallback power `max 0 (pPrev - slewDown)` (mirrors `ClosedLoop.safeFallbackPowerRat`)."""
    return max(Fraction(0), cert.p_prev - cert.slew_down)


def is_admissible_power_rat(cert: StepCertificate, power_w: Fraction) -> bool:
    """Mirror of `ClosedLoop.isAdmissiblePowerRat`."""
    return (
        Fraction(0) <= power_w <= cert.p_env
        and cert.p_prev - cert.slew_down <= power_w <= cert.p_prev + cert.slew_up
        and power_w <= cert.p_no_rev
    )


def decide_stop_rat(cert: StepCertificate) -> StoppingStatus:
    """Mirror of `ClosedLoop.decideStopRat`."""
    if (
        cert.min_coverage <= cert.coverage
        and cert.max_sd <= cert.target_sd
        and cert.calibrated
        and cert.prior_ledger_valid
        and cert.min_required_samples <= cert.prior_unique_count + accepted_count(cert)
    ):
        return "target_reached"
    if cert.horizon_exhausted or not cert.feasible_menu_nonempty:
        return "incomplete"
    if cert.allow_diminishing_stop and cert.best_marginal_gain < cert.gain_threshold:
        return "diminishing_returns"
    return "continue"


def check_window_certificate(w: WindowCertificate) -> tuple[bool, tuple[str, ...]]:
    """Mirror of `ClosedLoop.checkWindowCertificate`."""
    failures: list[str] = []
    if w.claimed_status == "unresolved":
        if w.domain_valid:
            failures.append("window.unresolved_requires_domain_invalid")
        return (len(failures) == 0), tuple(failures)

    if not w.domain_valid:
        failures.append("window.domain_invalid")
    if w.a_eff < 0:
        failures.append("window.a_eff_negative")
    if w.b_eff < 0:
        failures.append("window.b_eff_negative")
    if w.d_eff < 0:
        failures.append("window.d_eff_negative")
    if w.l_min <= 0:
        failures.append("window.l_min_nonpositive")
    if w.quantum <= 0:
        failures.append("window.quantum_nonpositive")
    if w.target_err <= 0:
        failures.append("window.target_err_nonpositive")

    if w.claimed_status == "span_unreachable":
        if not (w.l_max < w.l_min):
            failures.append("window.span_unreachable_requires_l_max_lt_l_min")
        return (len(failures) == 0), tuple(failures)

    if w.l_min > w.l_max:
        failures.append("window.l_min_gt_l_max")
    if w.l_min > 0 and w.quantum > 0 and not (w.point(w.n_grid) <= w.l_max < w.point(w.n_grid + 1)):
        failures.append("window.n_grid_mismatch_with_l_max")
    if w.chosen_idx < 0 or w.chosen_idx > w.n_grid:
        failures.append("window.chosen_idx_out_of_range")

    if failures:
        return False, tuple(failures)

    if w.claimed_status == "within_model_budget":
        if w.eval_at(w.chosen_idx) > w.target_err:
            failures.append("window.chosen_exceeds_target_err")
        if w.chosen_idx > 0 and not (w.target_err < w.eval_at(w.chosen_idx - 1)):
            failures.append("window.not_shortest_sufficient")
    elif w.claimed_status == "budget_unreachable":
        if not (w.target_err < w.eval_at(w.chosen_idx)):
            failures.append("window.budget_unreachable_actually_meets_target")
        if w.chosen_idx > 0 and w.eval_at(w.chosen_idx) > w.eval_at(w.chosen_idx - 1):
            failures.append("window.budget_unreachable_not_left_min")
        if w.chosen_idx < w.n_grid and w.eval_at(w.chosen_idx) > w.eval_at(w.chosen_idx + 1):
            failures.append("window.budget_unreachable_not_right_min")
    else:
        failures.append(f"window.unknown_status:{w.claimed_status}")

    return (len(failures) == 0), tuple(failures)


def check_menu_certificate(
    cert: StepCertificate,
    menu: MenuCertificate,
) -> tuple[bool, tuple[str, ...]]:
    """Mirror of `ClosedLoop.checkMenuCertificate`."""
    failures: list[str] = []
    for idx, opt in enumerate(menu.options):
        if opt.cost_lo > opt.cost_hi:
            failures.append(f"menu.option_{idx}_inverted_cost_interval")
        if opt.admissible != is_admissible_power_rat(cert, opt.power_w):
            failures.append(f"menu.option_{idx}_admissibility_mismatch")
    if menu.chosen_power_w != cert.power_w:
        failures.append("menu.chosen_power_mismatch")
    if menu.chosen_cost_lo > menu.chosen_cost_hi:
        failures.append("menu.chosen_inverted_cost_interval")

    matched = any(
        o.admissible
        and o.mode_id == menu.chosen_mode_id
        and o.power_w == menu.chosen_power_w
        and o.cost_lo == menu.chosen_cost_lo
        and o.cost_hi == menu.chosen_cost_hi
        for o in menu.options
    )
    if not matched:
        failures.append("menu.chosen_option_not_in_admissible_menu")

    for o in menu.options:
        if o.admissible and not (menu.chosen_cost_lo <= o.cost_hi):
            failures.append(f"menu.chosen_strictly_dominated_by:{o.mode_id}")

    return (len(failures) == 0), tuple(failures)


@dataclass(frozen=True)
class PythonCheckResult:
    """Detailed outcome of the fast Python mirror validator."""

    passed: bool
    thermal_ok: bool
    range_ok: bool
    ledger_ok: bool
    control_ok: bool
    stop_ok: bool
    window_ok: bool
    menu_ok: bool
    expected_stop: StoppingStatus
    failures: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "thermal_ok": self.thermal_ok,
            "range_ok": self.range_ok,
            "ledger_ok": self.ledger_ok,
            "control_ok": self.control_ok,
            "stop_ok": self.stop_ok,
            "window_ok": self.window_ok,
            "menu_ok": self.menu_ok,
            "expected_stop": self.expected_stop,
            "failures": list(self.failures),
        }


def check_step_certificate(cert: StepCertificate) -> PythonCheckResult:
    """Fast exact rational validator mirroring `ClosedLoop.lean::checkStepCertificate`."""
    failures: list[str] = []

    # 1. Thermal invariants
    thermal_failures: list[str] = []
    if not (cert.c_real > 0):
        thermal_failures.append("thermal.c_real_nonpositive")
    if not (cert.c_virt > 0):
        thermal_failures.append("thermal.c_virt_nonpositive")
    if cert.energy_tol < 0:
        thermal_failures.append("thermal.energy_tol_negative")
    residual = cert.d_h_real - (cert.e_in - cert.e_out)
    if residual < -cert.energy_tol or residual > cert.energy_tol:
        thermal_failures.append("thermal.energy_balance_exceeds_tol")
    thermal_ok = len(thermal_failures) == 0
    failures.extend(thermal_failures)

    # 2. Explicit physical/statistical range invariants
    range_failures: list[str] = []
    if not (Fraction(0) <= cert.coverage <= Fraction(1)):
        range_failures.append("range.coverage_out_of_0_1")
    if not (Fraction(0) <= cert.min_coverage <= Fraction(1)):
        range_failures.append("range.min_coverage_out_of_0_1")
    if cert.max_sd < 0:
        range_failures.append("range.max_sd_negative")
    if cert.target_sd <= 0:
        range_failures.append("range.target_sd_nonpositive")
    if cert.min_required_samples <= 0:
        range_failures.append("range.min_required_samples_nonpositive")
    if cert.p_env < 0:
        range_failures.append("range.p_env_negative")
    if cert.p_prev < 0:
        range_failures.append("range.p_prev_negative")
    if cert.slew_up < 0:
        range_failures.append("range.slew_up_negative")
    if cert.slew_down < 0:
        range_failures.append("range.slew_down_negative")
    if cert.p_no_rev < 0:
        range_failures.append("range.p_no_rev_negative")
    range_ok = len(range_failures) == 0
    failures.extend(range_failures)

    # 3. Causal deduplicated ledger, nonnegative aperture, and history link
    ledger_failures: list[str] = []
    seen_ids: set[tuple[str, int]] = set()
    for ev in (*cert.events, *cert.bad_events):
        key = (ev.channel, ev.conversion_id)
        if key in seen_ids:
            ledger_failures.append(f"ledger.duplicate_id:{ev.channel}#{ev.conversion_id}")
        seen_ids.add(key)
        if ev.conversion_id < 0:
            ledger_failures.append(f"ledger.negative_conversion_id:{ev.channel}#{ev.conversion_id}")
        if ev.sample_time_s > ev.available_time_s:
            ledger_failures.append(f"ledger.acausal_sample:{ev.channel}#{ev.conversion_id}")
        if ev.available_time_s > cert.now:
            ledger_failures.append(f"ledger.future_leakage:{ev.channel}#{ev.conversion_id}")
        if ev.aperture_s < 0:
            ledger_failures.append(f"ledger.negative_aperture:{ev.channel}#{ev.conversion_id}")
    if not cert.prior_ledger_valid and len(cert.events) == 0:
        ledger_failures.append("ledger.empty_events_without_valid_prior")
    if cert.prior_unique_count < 0:
        ledger_failures.append("ledger.negative_prior_unique_count")
    if cert.prior_unique_count > 0 and not cert.prior_ledger_valid:
        ledger_failures.append("ledger.nonzero_prior_count_without_valid_prior")
    ledger_ok = len(ledger_failures) == 0
    failures.extend(ledger_failures)

    # 4. Control admissibility, actuator mode (`TRACK` vs `TRIP`), & deadline-miss fallback
    control_failures: list[str] = []
    if cert.actuator_mode == "TRIP":
        if cert.power_w != Fraction(0):
            control_failures.append("control.trip_requires_zero_power")
    elif cert.actuator_mode == "TRACK":
        if cert.power_w < 0:
            control_failures.append("control.power_negative")
        if cert.power_w > cert.p_env:
            control_failures.append("control.power_exceeds_p_env")
        if cert.power_w < cert.p_prev - cert.slew_down:
            control_failures.append("control.slew_down_violation")
        if cert.power_w > cert.p_prev + cert.slew_up:
            control_failures.append("control.slew_up_violation")
        if cert.power_w > cert.p_no_rev:
            control_failures.append("control.power_exceeds_p_no_rev")
        if cert.deadline_missed and cert.power_w != safe_fallback_power_rat(cert):
            control_failures.append("control.deadline_fallback_power_mismatch")
    else:
        control_failures.append(f"control.unknown_actuator_mode:{cert.actuator_mode}")
    control_ok = len(control_failures) == 0
    failures.extend(control_failures)

    # 5. Stopping decision consistency
    expected_stop = decide_stop_rat(cert)
    stop_ok = cert.claimed_stop == expected_stop
    if not stop_ok:
        failures.append(f"stop.mismatch:claimed={cert.claimed_stop},expected={expected_stop}")

    # 6. Optional window optimality certificate
    if cert.window_cert is None:
        window_ok = True
    else:
        window_ok, w_fails = check_window_certificate(cert.window_cert)
        failures.extend(w_fails)

    # 7. Optional finite-menu optimality certificate (bypassed on deadline miss or TRIP)
    if cert.menu_cert is None or cert.deadline_missed or cert.actuator_mode == "TRIP":
        menu_ok = True
    else:
        menu_ok, m_fails = check_menu_certificate(cert, cert.menu_cert)
        failures.extend(m_fails)

    passed = (
        thermal_ok
        and range_ok
        and ledger_ok
        and control_ok
        and stop_ok
        and window_ok
        and menu_ok
    )
    return PythonCheckResult(
        passed=passed,
        thermal_ok=thermal_ok,
        range_ok=range_ok,
        ledger_ok=ledger_ok,
        control_ok=control_ok,
        stop_ok=stop_ok,
        window_ok=window_ok,
        menu_ok=menu_ok,
        expected_stop=expected_stop,
        failures=tuple(failures),
    )


# ---------------------------------------------------------------------------
# Real Lean 4 kernel verifier (temporary witness + `decide +kernel`)
# ---------------------------------------------------------------------------


def _resolve_repo_roots(formal_dir: Path) -> tuple[Path, Path]:
    """Resolve `(repo_root, common_root)` portably for normal clones and git worktrees."""
    repo_root = formal_dir.resolve().parent.parent
    common_root = repo_root
    try:
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "--git-common-dir"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            raw = proc.stdout.strip()
            if raw:
                git_common = Path(raw)
                if not git_common.is_absolute():
                    git_common = (repo_root / git_common).resolve()
                if git_common.is_dir():
                    common_root = git_common.parent.resolve()
    except OSError:
        pass
    return repo_root, common_root


def resolve_lean_toolchain(
    *,
    formal_dir: Path | None = None,
    mathlib_root: str | Path | None = None,
    lean_bin: str | Path | None = None,
) -> tuple[Path, Path, Path]:
    """Portably locate `(formal_dir, mathlib_root, lean_bin)` without hardcoded local paths."""
    src_dir = (formal_dir if formal_dir is not None else Path(__file__).resolve().parent).resolve()
    repo_root, common_root = _resolve_repo_roots(src_dir)

    if mathlib_root is not None:
        m_root = Path(mathlib_root).resolve()
    elif os.environ.get("MATHLIB_ROOT"):
        m_root = Path(os.environ["MATHLIB_ROOT"]).resolve()
    else:
        cand = repo_root / ".local" / "formal" / "mathlib" / "mathlib4"
        if not cand.is_dir():
            cand = common_root / ".local" / "formal" / "mathlib" / "mathlib4"
        m_root = cand.resolve()

    if lean_bin is not None:
        l_bin = Path(lean_bin).resolve()
    elif os.environ.get("MATHLIB_LEAN_BIN"):
        l_bin = Path(os.environ["MATHLIB_LEAN_BIN"]).resolve()
    else:
        cand_b = repo_root / ".local" / "formal" / "mathlib" / "lean" / "bin"
        if not cand_b.is_dir():
            cand_b = common_root / ".local" / "formal" / "mathlib" / "lean" / "bin"
        l_bin = cand_b.resolve()

    if not m_root.is_dir():
        raise FileNotFoundError(f"MATHLIB_ROOT directory not found: {m_root}")
    if not (l_bin / "lake").is_file() or not (l_bin / "lean").is_file():
        raise FileNotFoundError(f"Lean/Lake binaries not found in MATHLIB_LEAN_BIN: {l_bin}")
    return src_dir, m_root, l_bin


def _lean_version_string(lean_bin: Path) -> str:
    proc = subprocess.run(
        [str(lean_bin / "lean"), "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.splitlines()[0].strip() if proc.stdout else "unknown"


def _compute_olean_cache_key(
    formal_dir: Path,
    mathlib_root: Path,
    lean_version: str,
) -> str:
    h = hashlib.sha256()
    h.update(lean_version.encode("utf-8"))
    h.update(str(mathlib_root).encode("utf-8"))
    for mod in LEAN_MODULES:
        mod_path = formal_dir / f"{mod}.lean"
        h.update(mod.encode("utf-8"))
        h.update(mod_path.read_bytes())
    return h.hexdigest()[:16]


def ensure_compiled_oleans(
    *,
    formal_dir: Path,
    mathlib_root: Path,
    lean_bin: Path,
    use_cache: bool = True,
    cache_root: Path | None = None,
) -> tuple[Path, str]:
    """Ensure all 8 OED2 Lean modules are compiled to `.olean` with `-DwarningAsError=true`."""
    lean_ver = _lean_version_string(lean_bin)
    cache_key = _compute_olean_cache_key(formal_dir, mathlib_root, lean_ver)
    base_dir = (
        cache_root
        if cache_root is not None
        else Path(tempfile.gettempdir()) / "cvtl-oed2-olean-cache"
    )
    target_dir = base_dir / f"v1-{cache_key}"
    sentinel = target_dir / ".complete"

    if use_cache and sentinel.is_file() and all((target_dir / f"{m}.olean").is_file() for m in LEAN_MODULES):
        return target_dir, lean_ver

    base_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"build-{cache_key}-", dir=str(base_dir)))
    try:
        build_script = (
            'build="$1"; src="$2"; shift 2; '
            'export LEAN_PATH="$build:${LEAN_PATH:-}"; '
            'for mod in "$@"; do '
            'lean -DwarningAsError=true -R "$src" -o "$build/$mod.olean" "$src/$mod.lean"; '
            "done"
        )
        proc = subprocess.run(
            [
                str(lean_bin / "lake"),
                "env",
                "bash",
                "-e",
                "-c",
                build_script,
                "_",
                str(staging),
                str(formal_dir),
                *LEAN_MODULES,
            ],
            cwd=str(mathlib_root),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to compile OED2 Lean modules (exit {proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        (staging / ".complete").write_text(f"{lean_ver}\n{cache_key}\n", encoding="utf-8")
        if use_cache:
            if target_dir.exists():
                shutil.rmtree(staging, ignore_errors=True)
                return target_dir, lean_ver
            try:
                os.replace(staging, target_dir)
                return target_dir, lean_ver
            except OSError:
                if target_dir.exists():
                    shutil.rmtree(staging, ignore_errors=True)
                    return target_dir, lean_ver
                raise
        return staging, lean_ver
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def generate_lean_witness_source(
    certs: Sequence[StepCertificate],
    *,
    expected: bool | Sequence[bool] = True,
) -> tuple[str, tuple[bool, ...]]:
    """Generate a self-contained Lean 4 witness module proving `checkStepCertificate` via `decide +kernel`."""
    if isinstance(expected, bool):
        exp_tuple = tuple(expected for _ in certs)
    else:
        exp_tuple = tuple(bool(x) for x in expected)
        if len(exp_tuple) != len(certs):
            raise ValueError(
                f"expected length ({len(exp_tuple)}) != certs length ({len(certs)})"
            )

    lines: list[str] = [
        "import ClosedLoop",
        "",
        "namespace CVTL.AdaptiveOED.TraceWitness",
        "",
        "open CVTL.AdaptiveOED.ObservationLedger",
        "open CVTL.AdaptiveOED.OptimalStopping",
        "open CVTL.AdaptiveOED.ClosedLoop",
        "",
    ]

    for idx, (cert, exp_ok) in enumerate(zip(certs, exp_tuple)):
        exp_lit = "true" if exp_ok else "false"
        lines.append(f"abbrev cert_{idx} : StepCertificate :=")
        lines.append(f"  {cert.to_lean()}")
        lines.append("")
        lines.append(
            f"theorem cert_{idx}_verified : checkStepCertificate cert_{idx} = {exp_lit} := by"
        )
        lines.append("  decide +kernel")
        lines.append("")

    lines.append("end CVTL.AdaptiveOED.TraceWitness")
    lines.append("")
    return "\n".join(lines), exp_tuple


@dataclass(frozen=True)
class LeanVerificationResult:
    """Outcome of running Lean 4 (`-DwarningAsError=true`, `decide +kernel`) on step certificates."""

    passed: bool
    exit_code: int
    checked_count: int
    lean_version: str
    elapsed_s: float
    witness_path: str | None
    stdout: str
    stderr: str
    per_step_expected: tuple[bool, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "exit_code": self.exit_code,
            "checked_count": self.checked_count,
            "lean_version": self.lean_version,
            "elapsed_s": round(self.elapsed_s, 4),
            "witness_path": self.witness_path,
            "per_step_expected": list(self.per_step_expected),
            "stdout": self.stdout,
            "stderr": self.stderr,
        }


def verify_certificates_in_lean(
    certs: Sequence[StepCertificate],
    *,
    expected: bool | Sequence[bool] = True,
    formal_dir: Path | None = None,
    mathlib_root: str | Path | None = None,
    lean_bin: str | Path | None = None,
    use_cache: bool = True,
    keep_witness_path: str | Path | None = None,
    timeout_s: float = 180.0,
) -> LeanVerificationResult:
    """Verify `StepCertificate` records inside the real Lean 4 kernel (`decide +kernel`).

    Generates a temporary `.lean` witness importing `ClosedLoop` and compiles it with
    `lean -DwarningAsError=true`. By default (`expected=True`), proves every certificate
    satisfies `checkStepCertificate cert = true`; if any certificate is invalid, Lean
    rejects compilation with non-zero exit code (`passed=False`).
    Passing `expected=False` proves `checkStepCertificate cert = false` in the kernel
    (confirming genuine rejection rather than syntax failure).
    """
    t0 = time.monotonic()
    src_dir, m_root, l_bin = resolve_lean_toolchain(
        formal_dir=formal_dir,
        mathlib_root=mathlib_root,
        lean_bin=lean_bin,
    )
    olean_dir, lean_ver = ensure_compiled_oleans(
        formal_dir=src_dir,
        mathlib_root=m_root,
        lean_bin=l_bin,
        use_cache=use_cache,
    )
    cleanup_oleans = not use_cache

    witness_src, exp_tuple = generate_lean_witness_source(certs, expected=expected)
    saved_witness: str | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="cvtl-oed2-witness-") as tmp:
            tmp_path = Path(tmp)
            witness_file = tmp_path / "TraceWitness.lean"
            witness_file.write_text(witness_src, encoding="utf-8")
            if keep_witness_path is not None:
                dest = Path(keep_witness_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(witness_src, encoding="utf-8")
                saved_witness = str(dest)

            verify_script = (
                'oleans="$1"; tmp="$2"; wfile="$3"; '
                'export LEAN_PATH="$oleans:${LEAN_PATH:-}"; '
                'lean -DwarningAsError=true -R "$tmp" -o "$tmp/TraceWitness.olean" "$wfile"'
            )
            proc = subprocess.run(
                [
                    str(l_bin / "lake"),
                    "env",
                    "bash",
                    "-e",
                    "-c",
                    verify_script,
                    "_",
                    str(olean_dir),
                    str(tmp_path),
                    str(witness_file),
                ],
                cwd=str(m_root),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            elapsed = time.monotonic() - t0
            return LeanVerificationResult(
                passed=(proc.returncode == 0),
                exit_code=int(proc.returncode),
                checked_count=len(certs),
                lean_version=lean_ver,
                elapsed_s=elapsed,
                witness_path=saved_witness,
                stdout=proc.stdout,
                stderr=proc.stderr,
                per_step_expected=exp_tuple,
            )
    finally:
        if cleanup_oleans:
            shutil.rmtree(olean_dir, ignore_errors=True)


def generate_lean_chain_witness_source(
    certs: Sequence[StepCertificate],
    *,
    require_fresh_start: bool = True,
    expected: bool = True,
) -> str:
    """Generate a Lean 4 witness module proving `checkTraceChain` via `decide +kernel`."""
    lines: list[str] = [
        "import ClosedLoop",
        "",
        "namespace CVTL.AdaptiveOED.TraceChainWitness",
        "",
        "open CVTL.AdaptiveOED.ObservationLedger",
        "open CVTL.AdaptiveOED.OptimalStopping",
        "open CVTL.AdaptiveOED.ClosedLoop",
        "",
    ]
    names: list[str] = []
    for idx, cert in enumerate(certs):
        name = f"cert_{idx}"
        names.append(name)
        lines.append(f"abbrev {name} : StepCertificate :=")
        lines.append(f"  {cert.to_lean()}")
        lines.append("")

    list_expr = "[" + ", ".join(names) + "]"
    fresh_lit = bool_to_lean(require_fresh_start)
    exp_lit = bool_to_lean(expected)
    lines.append(
        f"theorem trace_chain_verified : checkTraceChain {list_expr} {fresh_lit} = {exp_lit} := by"
    )
    lines.append("  decide +kernel")
    lines.append("")
    lines.append("end CVTL.AdaptiveOED.TraceChainWitness")
    lines.append("")
    return "\n".join(lines)


def verify_trace_chain_in_lean(
    certs: Sequence[StepCertificate],
    *,
    require_fresh_start: bool = True,
    expected: bool = True,
    formal_dir: Path | None = None,
    mathlib_root: str | Path | None = None,
    lean_bin: str | Path | None = None,
    use_cache: bool = True,
    keep_witness_path: str | Path | None = None,
    timeout_s: float = 180.0,
) -> LeanVerificationResult:
    """Verify whole-trace chain invariants via Lean 4 `ClosedLoop.checkTraceChain` (`decide +kernel`)."""
    t0 = time.monotonic()
    src_dir, m_root, l_bin = resolve_lean_toolchain(
        formal_dir=formal_dir,
        mathlib_root=mathlib_root,
        lean_bin=lean_bin,
    )
    olean_dir, lean_ver = ensure_compiled_oleans(
        formal_dir=src_dir,
        mathlib_root=m_root,
        lean_bin=l_bin,
        use_cache=use_cache,
    )
    cleanup_oleans = not use_cache
    witness_src = generate_lean_chain_witness_source(
        certs,
        require_fresh_start=require_fresh_start,
        expected=expected,
    )
    saved_witness: str | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="cvtl-oed2-chain-witness-") as tmp:
            tmp_path = Path(tmp)
            witness_file = tmp_path / "TraceChainWitness.lean"
            witness_file.write_text(witness_src, encoding="utf-8")
            if keep_witness_path is not None:
                dest = Path(keep_witness_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(witness_src, encoding="utf-8")
                saved_witness = str(dest)

            verify_script = (
                'oleans="$1"; tmp="$2"; wfile="$3"; '
                'export LEAN_PATH="$oleans:${LEAN_PATH:-}"; '
                'lean -DwarningAsError=true -R "$tmp" -o "$tmp/TraceChainWitness.olean" "$wfile"'
            )
            proc = subprocess.run(
                [
                    str(l_bin / "lake"),
                    "env",
                    "bash",
                    "-e",
                    "-c",
                    verify_script,
                    "_",
                    str(olean_dir),
                    str(tmp_path),
                    str(witness_file),
                ],
                cwd=str(m_root),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            elapsed = time.monotonic() - t0
            return LeanVerificationResult(
                passed=(proc.returncode == 0),
                exit_code=int(proc.returncode),
                checked_count=len(certs),
                lean_version=lean_ver,
                elapsed_s=elapsed,
                witness_path=saved_witness,
                stdout=proc.stdout,
                stderr=proc.stderr,
                per_step_expected=(bool(expected),),
            )
    finally:
        if cleanup_oleans:
            shutil.rmtree(olean_dir, ignore_errors=True)


_SHA256_RE = re.compile(r"^sha256:[0-9a-f]{64}$")


def _canonical_sha256(payload: Any) -> str:
    """Compute canonical SHA-256 digest (`sha256:<64-hex>`) over JSON with strict finiteness."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _is_valid_sha256_digest(text: Any) -> bool:
    return isinstance(text, str) and bool(_SHA256_RE.match(text))


@dataclass(frozen=True)
class PriorChainWitness:
    """Cryptographically bound witness sealing an already-verified trace prefix."""

    digest: str
    prefix_sha256: str
    final_unique_count: int
    final_now_s: Fraction
    total_steps: int
    chain_ok: bool
    final_power_w: Fraction = Fraction(0, 1)
    final_actuator_mode: ActuatorMode = "TRACK"

    def to_dict(self) -> dict[str, Any]:
        return {
            "digest": self.digest,
            "prefix_sha256": self.prefix_sha256,
            "final_unique_count": self.final_unique_count,
            "final_now_s": fraction_to_json(self.final_now_s),
            "total_steps": self.total_steps,
            "chain_ok": self.chain_ok,
            "final_power_w": fraction_to_json(self.final_power_w),
            "final_actuator_mode": self.final_actuator_mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PriorChainWitness:
        return cls(
            digest=str(data["digest"]),
            prefix_sha256=str(data["prefix_sha256"]),
            final_unique_count=int(data["final_unique_count"]),
            final_now_s=fraction_from_json(data["final_now_s"]),
            total_steps=int(data["total_steps"]),
            chain_ok=bool(data["chain_ok"]),
            final_power_w=fraction_from_json(data.get("final_power_w", 0)),
            final_actuator_mode=data.get("final_actuator_mode", "TRACK"),
        )


def compute_prior_witness_digest(
    *,
    prefix_sha256: str,
    final_unique_count: int,
    final_now_s: Fraction,
    total_steps: int,
    chain_ok: bool,
    final_power_w: Fraction = Fraction(0, 1),
    final_actuator_mode: ActuatorMode = "TRACK",
) -> str:
    """Compute canonical SHA-256 digest binding all fields of a `PriorChainWitness`."""
    return _canonical_sha256(
        {
            "schema": "oed2_prior_chain_witness_v2",
            "prefix_sha256": prefix_sha256,
            "final_unique_count": int(final_unique_count),
            "final_now_s": fraction_to_json(final_now_s),
            "total_steps": int(total_steps),
            "chain_ok": bool(chain_ok),
            "final_power_w": fraction_to_json(final_power_w),
            "final_actuator_mode": final_actuator_mode,
        }
    )


def build_prior_chain_witness(
    certs: Sequence[StepCertificate],
    *,
    prior_chain_witness: PriorChainWitness | TraceAuditReport | dict[str, Any] | None = None,
) -> PriorChainWitness:
    """Build a sealed `PriorChainWitness` from a verified non-empty certificate chain."""
    ok, failures = check_trace_chain(certs, prior_chain_witness=prior_chain_witness)
    if not ok:
        raise ValueError(f"cannot build prior chain witness from invalid chain: {failures}")
    prefix_sha = _canonical_sha256([c.to_dict() for c in certs])
    final_count = certs[-1].prior_unique_count + accepted_count(certs[-1])
    final_now = certs[-1].now
    final_power = certs[-1].power_w
    final_mode = certs[-1].actuator_mode
    n_steps = len(certs)
    digest = compute_prior_witness_digest(
        prefix_sha256=prefix_sha,
        final_unique_count=final_count,
        final_now_s=final_now,
        total_steps=n_steps,
        chain_ok=True,
        final_power_w=final_power,
        final_actuator_mode=final_mode,
    )
    return PriorChainWitness(
        digest=digest,
        prefix_sha256=prefix_sha,
        final_unique_count=final_count,
        final_now_s=final_now,
        total_steps=n_steps,
        chain_ok=True,
        final_power_w=final_power,
        final_actuator_mode=final_mode,
    )


def verify_prior_chain_witness(
    witness: PriorChainWitness | TraceAuditReport | dict[str, Any],
) -> tuple[bool, PriorChainWitness | None, tuple[str, ...]]:
    """Verify structural integrity and canonical SHA-256 binding of a `PriorChainWitness`."""
    if isinstance(witness, TraceAuditReport):
        if not witness.passed or not witness.chain_ok or witness.prior_chain_witness is None:
            return False, None, ("chain.prior_report_not_verified",)
        w = witness.prior_chain_witness
    elif isinstance(witness, PriorChainWitness):
        w = witness
    elif isinstance(witness, dict):
        required = (
            "digest",
            "prefix_sha256",
            "final_unique_count",
            "final_now_s",
            "total_steps",
            "chain_ok",
        )
        missing = [k for k in required if k not in witness]
        if missing:
            return False, None, (f"chain.prior_witness_missing_fields:{','.join(missing)}",)
        try:
            w = PriorChainWitness.from_dict(witness)
        except (TypeError, ValueError) as exc:
            return False, None, (f"chain.prior_witness_malformed:{exc}",)
    else:
        return False, None, ("chain.prior_witness_invalid_type",)

    failures: list[str] = []
    if not w.chain_ok:
        failures.append("chain.prior_witness_chain_not_ok")
    if w.total_steps <= 0:
        failures.append("chain.prior_witness_nonpositive_steps")
    if w.final_unique_count < 0:
        failures.append("chain.prior_witness_negative_unique_count")
    if w.final_actuator_mode not in ("TRACK", "TRIP"):
        failures.append(f"chain.prior_witness_invalid_actuator_mode:{w.final_actuator_mode}")
    if not _is_valid_sha256_digest(w.prefix_sha256):
        failures.append("chain.prior_witness_invalid_prefix_sha256")
    if not _is_valid_sha256_digest(w.digest):
        failures.append("chain.prior_witness_invalid_digest_format")
    else:
        expected_digest = compute_prior_witness_digest(
            prefix_sha256=w.prefix_sha256,
            final_unique_count=w.final_unique_count,
            final_now_s=w.final_now_s,
            total_steps=w.total_steps,
            chain_ok=w.chain_ok,
            final_power_w=w.final_power_w,
            final_actuator_mode=w.final_actuator_mode,
        )
        if w.digest != expected_digest:
            failures.append("chain.prior_witness_digest_mismatch")

    return (len(failures) == 0), (w if not failures else None), tuple(failures)


def compute_ledger_digest(certs: Sequence[StepCertificate]) -> str:
    """Compute canonical SHA-256 digest over all certified events across a trace chain."""
    rows: list[dict[str, Any]] = []
    for idx, c in enumerate(certs):
        rows.append(
            {
                "step": idx,
                "now": fraction_to_json(c.now),
                "events": [e.to_dict() for e in c.events],
                "bad_events": [e.to_dict() for e in c.bad_events],
            }
        )
    return _canonical_sha256(rows)


def compute_applied_powers_digest(certs: Sequence[StepCertificate]) -> str:
    """Compute canonical SHA-256 digest over applied powers and deadlines across a trace chain."""
    rows = [
        {
            "step": idx,
            "now": fraction_to_json(c.now),
            "power_w": fraction_to_json(c.power_w),
            "p_prev": fraction_to_json(c.p_prev),
            "deadline_missed": c.deadline_missed,
        }
        for idx, c in enumerate(certs)
    ]
    return _canonical_sha256(rows)


def compute_publication_binding_sha256(publication: dict[str, Any]) -> str:
    """Compute canonical SHA-256 binding digest for a publication payload (rejects NaN/Inf)."""
    if not isinstance(publication, dict):
        raise TypeError("publication must be a JSON object (dict)")
    return _canonical_sha256({"schema": "oed2_publication_v1", "publication": publication})


def seal_publication_bundle(
    certs: Sequence[StepCertificate],
    publication: dict[str, Any],
) -> tuple[list[StepCertificate], dict[str, Any]]:
    """Bind a publication payload to a trace chain via `publication_binding_sha256` on `certs[-1]`."""
    if not certs:
        raise ValueError("cannot seal publication onto empty certificate chain")
    sealed_pub = dict(publication)
    sealed_pub.setdefault("ledger_digest", compute_ledger_digest(certs))
    sealed_pub.setdefault("applied_powers_digest", compute_applied_powers_digest(certs))
    binding = compute_publication_binding_sha256(sealed_pub)
    sealed_certs = list(certs)
    sealed_certs[-1] = replace(sealed_certs[-1], publication_binding_sha256=binding)
    return sealed_certs, sealed_pub


def verify_publication_bundle(
    certs: Sequence[StepCertificate],
    publication: dict[str, Any],
    *,
    require_replay_verified: bool = False,
) -> tuple[bool, tuple[str, ...]]:
    """Verify cryptographic publication binding, finiteness, knot count >= 2, SD gates, and replay status."""
    if not certs:
        return False, ("publication.empty_certificate_chain",)
    if not isinstance(publication, dict):
        return False, ("publication.invalid_payload_type",)

    failures: list[str] = []

    q2_mean = publication.get("q2_mean_w")
    q2_sd = publication.get("q2_sd_w")

    if not isinstance(q2_mean, (list, tuple)) or len(q2_mean) == 0:
        failures.append("publication.missing_or_empty_q2_mean_w")
        mean_len = 0
    else:
        mean_len = len(q2_mean)
        if mean_len < 2:
            failures.append(f"publication.too_few_knots_lt_2:got={mean_len}")
        for idx, val in enumerate(q2_mean):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                failures.append(f"publication.q2_mean_w_nonfinite_at_{idx}")
                break

    sd_vals: list[float] = []
    if not isinstance(q2_sd, (list, tuple)) or len(q2_sd) == 0:
        failures.append("publication.missing_or_empty_q2_sd_w")
    else:
        if len(q2_sd) < 2:
            failures.append(f"publication.too_few_sd_knots_lt_2:got={len(q2_sd)}")
        if mean_len > 0 and len(q2_sd) != mean_len:
            failures.append(
                f"publication.length_mismatch:q2_mean_w={mean_len},q2_sd_w={len(q2_sd)}"
            )
        for idx, val in enumerate(q2_sd):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
                failures.append(f"publication.q2_sd_w_nonfinite_at_{idx}")
                break
            if float(val) <= 0.0:
                failures.append(f"publication.q2_sd_w_nonpositive_at_{idx}")
                break
            sd_vals.append(float(val))

    visited = publication.get("visited_mask")
    if visited is None:
        if certs[-1].claimed_stop == "target_reached":
            failures.append("publication.missing_visited_mask")
    else:
        if not isinstance(visited, (list, tuple)) or (mean_len > 0 and len(visited) != mean_len):
            failures.append("publication.visited_mask_length_mismatch")
        elif not all(isinstance(v, bool) for v in visited):
            failures.append("publication.visited_mask_non_bool")

    # Optional replay verification metadata
    replay_verified = publication.get("replay_verified", False)
    if not isinstance(replay_verified, bool):
        failures.append("publication.replay_verified_non_bool")
    elif require_replay_verified and not replay_verified:
        failures.append("publication.replay_not_verified")

    if "replay_max_mean_diff_w" in publication:
        rmd = publication["replay_max_mean_diff_w"]
        if isinstance(rmd, bool) or not isinstance(rmd, (int, float)) or not math.isfinite(rmd) or rmd < 0:
            failures.append("publication.invalid_replay_max_mean_diff_w")
    if "replay_min_sd_ratio" in publication:
        rsr = publication["replay_min_sd_ratio"]
        if isinstance(rsr, bool) or not isinstance(rsr, (int, float)) or not math.isfinite(rsr) or rsr <= 0:
            failures.append("publication.invalid_replay_min_sd_ratio")

    if "ledger_digest" in publication:
        expected_ledger = compute_ledger_digest(certs)
        if publication["ledger_digest"] != expected_ledger:
            failures.append("publication.ledger_digest_mismatch")
    if "applied_powers_digest" in publication:
        expected_powers = compute_applied_powers_digest(certs)
        if publication["applied_powers_digest"] != expected_powers:
            failures.append("publication.applied_powers_digest_mismatch")

    terminal = certs[-1]
    if not terminal.publication_binding_sha256:
        failures.append("publication.missing_terminal_binding_sha256")
    elif not _is_valid_sha256_digest(terminal.publication_binding_sha256):
        failures.append("publication.invalid_terminal_binding_sha256_format")
    else:
        try:
            expected_binding = compute_publication_binding_sha256(publication)
        except (TypeError, ValueError) as exc:
            failures.append(f"publication.non_serializable_or_nonfinite:{exc}")
        else:
            if terminal.publication_binding_sha256 != expected_binding:
                failures.append("publication.binding_sha256_mismatch")

    if terminal.claimed_stop == "target_reached":
        if sd_vals:
            max_pub_sd = max(to_rational(v) for v in sd_vals)
            if max_pub_sd > terminal.target_sd:
                failures.append("publication.max_q2_sd_exceeds_target_sd")
        if (
            isinstance(visited, (list, tuple))
            and len(visited) > 0
            and all(isinstance(v, bool) for v in visited)
        ):
            pub_cov = Fraction(sum(1 for v in visited if v), len(visited))
            if pub_cov < terminal.min_coverage:
                failures.append("publication.visited_coverage_below_min_coverage")

    return (len(failures) == 0), tuple(failures)


def generate_lean_terminal_release_witness_source(
    certs: Sequence[StepCertificate],
    *,
    t_cold_max_k: float | Fraction = Fraction(20, 1),
    t_warm_min_k: float | Fraction = Fraction(200, 1),
    max_allowed_temp_gap_k: float | Fraction = Fraction(30, 1),
    require_fresh_start: bool = True,
    expected: bool = True,
) -> str:
    """Generate a Lean 4 witness module proving `checkTerminalRelease` via `decide +kernel`."""
    t_cold_q = to_rational(t_cold_max_k)
    t_warm_q = to_rational(t_warm_min_k)
    max_gap_q = to_rational(max_allowed_temp_gap_k)
    lines: list[str] = [
        "import ClosedLoop",
        "",
        "namespace CVTL.AdaptiveOED.TerminalReleaseWitness",
        "",
        "open CVTL.AdaptiveOED.ObservationLedger",
        "open CVTL.AdaptiveOED.OptimalStopping",
        "open CVTL.AdaptiveOED.ClosedLoop",
        "",
    ]
    names: list[str] = []
    for idx, cert in enumerate(certs):
        name = f"cert_{idx}"
        names.append(name)
        lines.append(f"abbrev {name} : StepCertificate :=")
        lines.append(f"  {cert.to_lean()}")
        lines.append("")

    list_expr = "[" + ", ".join(names) + "]"
    fresh_lit = bool_to_lean(require_fresh_start)
    exp_lit = bool_to_lean(expected)
    lines.append(
        "theorem terminal_release_verified : "
        f"checkTerminalRelease {list_expr} {rat_to_lean(t_cold_q)} {rat_to_lean(t_warm_q)} "
        f"{rat_to_lean(max_gap_q)} {fresh_lit} = {exp_lit} := by"
    )
    lines.append("  decide +kernel")
    lines.append("")
    lines.append("end CVTL.AdaptiveOED.TerminalReleaseWitness")
    lines.append("")
    return "\n".join(lines)


def verify_terminal_release_in_lean(
    certs: Sequence[StepCertificate],
    *,
    t_cold_max_k: float | Fraction = Fraction(20, 1),
    t_warm_min_k: float | Fraction = Fraction(200, 1),
    max_allowed_temp_gap_k: float | Fraction = Fraction(30, 1),
    require_fresh_start: bool = True,
    expected: bool = True,
    formal_dir: Path | None = None,
    mathlib_root: str | Path | None = None,
    lean_bin: str | Path | None = None,
    use_cache: bool = True,
    keep_witness_path: str | Path | None = None,
    timeout_s: float = 180.0,
) -> LeanVerificationResult:
    """Verify terminal release invariants via Lean 4 `ClosedLoop.checkTerminalRelease` (`decide +kernel`)."""
    t0 = time.monotonic()
    src_dir, m_root, l_bin = resolve_lean_toolchain(
        formal_dir=formal_dir,
        mathlib_root=mathlib_root,
        lean_bin=lean_bin,
    )
    olean_dir, lean_ver = ensure_compiled_oleans(
        formal_dir=src_dir,
        mathlib_root=m_root,
        lean_bin=l_bin,
        use_cache=use_cache,
    )
    cleanup_oleans = not use_cache
    witness_src = generate_lean_terminal_release_witness_source(
        certs,
        t_cold_max_k=t_cold_max_k,
        t_warm_min_k=t_warm_min_k,
        max_allowed_temp_gap_k=max_allowed_temp_gap_k,
        require_fresh_start=require_fresh_start,
        expected=expected,
    )
    saved_witness: str | None = None

    try:
        with tempfile.TemporaryDirectory(prefix="cvtl-oed2-release-witness-") as tmp:
            tmp_path = Path(tmp)
            witness_file = tmp_path / "TerminalReleaseWitness.lean"
            witness_file.write_text(witness_src, encoding="utf-8")
            if keep_witness_path is not None:
                dest = Path(keep_witness_path)
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(witness_src, encoding="utf-8")
                saved_witness = str(dest)

            verify_script = (
                'oleans="$1"; tmp="$2"; wfile="$3"; '
                'export LEAN_PATH="$oleans:${LEAN_PATH:-}"; '
                'lean -DwarningAsError=true -R "$tmp" -o "$tmp/TerminalReleaseWitness.olean" "$wfile"'
            )
            proc = subprocess.run(
                [
                    str(l_bin / "lake"),
                    "env",
                    "bash",
                    "-e",
                    "-c",
                    verify_script,
                    "_",
                    str(olean_dir),
                    str(tmp_path),
                    str(witness_file),
                ],
                cwd=str(m_root),
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            elapsed = time.monotonic() - t0
            return LeanVerificationResult(
                passed=(proc.returncode == 0),
                exit_code=int(proc.returncode),
                checked_count=len(certs),
                lean_version=lean_ver,
                elapsed_s=elapsed,
                witness_path=saved_witness,
                stdout=proc.stdout,
                stderr=proc.stderr,
                per_step_expected=(bool(expected),),
            )
    finally:
        if cleanup_oleans:
            shutil.rmtree(olean_dir, ignore_errors=True)


def check_trace_chain(
    certs: Sequence[StepCertificate],
    *,
    prior_chain_witness: PriorChainWitness | TraceAuditReport | dict[str, Any] | None = None,
    prior_chain_digest: str | None = None,
    expected_initial_prior_count: int | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Verify full per-step + trace-chain integrity across an ordered sequence of `StepCertificate`s.

    Enforces:
    1. Non-empty chain (`empty_certificate_chain` on `[]`);
    2. Every individual step passes `check_step_certificate` (parity with Lean `checkTraceChain`);
    3. Fresh-start initial `prior_unique_count == 0`, OR an explicitly verified structured
       `prior_chain_witness` whose canonical SHA-256 matches its fields (raw unverified strings
       such as `prior_chain_digest="x"` are strictly rejected!);
    4. Active `TRACK` decision steps (`claimed_stop != 'incomplete'` and not `deadline_missed`)
       MUST carry both `window_cert` and `menu_cert`;
    5. Strictly monotonic timestamps (`certs[k+1].now > certs[k].now`, and `certs[0].now >
       prior_chain_witness.final_now_s` on continuation slices);
    6. Exact cumulative history linking
       (`certs[k+1].prior_unique_count == certs[k].prior_unique_count + accepted_count(certs[k])`);
    7. Exact actuator power continuity (`certs[k+1].p_prev == certs[k].power_w`) and `TRIP`
       latching (`certs[k].actuator_mode == 'TRIP' => certs[k+1].actuator_mode == 'TRIP' and
       certs[k+1].power_w == 0`);
    8. Cross-step `(channel, conversion_id)` deduplication across all steps.
    """
    if len(certs) == 0:
        return False, ("empty_certificate_chain",)

    failures: list[str] = []

    if prior_chain_witness is None:
        if prior_chain_digest is not None:
            failures.append("chain.unverified_raw_prior_chain_digest_rejected")
        if certs[0].prior_unique_count != 0:
            failures.append(
                f"chain.initial_prior_unique_count_nonzero:{certs[0].prior_unique_count}"
            )
    else:
        w_ok, verified_w, w_fails = verify_prior_chain_witness(prior_chain_witness)
        if not w_ok or verified_w is None:
            failures.extend(w_fails)
        else:
            if prior_chain_digest is not None and prior_chain_digest != verified_w.digest:
                failures.append("chain.prior_chain_digest_mismatch_with_witness")
            if certs[0].prior_unique_count != verified_w.final_unique_count:
                failures.append(
                    f"chain.initial_prior_unique_count_mismatch:"
                    f"expected={verified_w.final_unique_count},got={certs[0].prior_unique_count}"
                )
            if not (certs[0].now > verified_w.final_now_s):
                failures.append(
                    f"chain.continuation_timestamp_not_after_prior:"
                    f"{fraction_to_json(verified_w.final_now_s)}->{fraction_to_json(certs[0].now)}"
                )
            if certs[0].p_prev != verified_w.final_power_w:
                failures.append(
                    f"chain.continuation_power_discontinuity:"
                    f"expected={fraction_to_json(verified_w.final_power_w)},"
                    f"got={fraction_to_json(certs[0].p_prev)}"
                )
            if verified_w.final_actuator_mode == "TRIP" and (
                certs[0].actuator_mode != "TRIP" or certs[0].power_w != Fraction(0)
            ):
                failures.append("chain.continuation_trip_latch_violated")
            if (
                expected_initial_prior_count is not None
                and certs[0].prior_unique_count != expected_initial_prior_count
            ):
                failures.append(
                    f"chain.expected_initial_prior_count_mismatch:"
                    f"expected={expected_initial_prior_count},got={certs[0].prior_unique_count}"
                )

    seen_global: dict[tuple[str, int], int] = {}
    for idx, cert in enumerate(certs):
        step_res = check_step_certificate(cert)
        if not step_res.passed:
            for fail in step_res.failures:
                failures.append(f"chain.step_{idx}.step_invalid:{fail}")

        if (
            cert.claimed_stop != "incomplete"
            and not cert.deadline_missed
            and cert.actuator_mode == "TRACK"
        ):
            if cert.window_cert is None:
                failures.append(f"chain.step_{idx}.missing_window_cert_on_active_step")
            if cert.menu_cert is None:
                failures.append(f"chain.step_{idx}.missing_menu_cert_on_active_step")

        for ev in (*cert.events, *cert.bad_events):
            key = (ev.channel, ev.conversion_id)
            prev_step = seen_global.get(key)
            if prev_step is not None and prev_step != idx:
                failures.append(
                    f"chain.step_{idx}.cross_step_duplicate_id:"
                    f"{ev.channel}#{ev.conversion_id}:first_seen_step_{prev_step}"
                )
            elif prev_step is None:
                seen_global[key] = idx

    for idx in range(len(certs) - 1):
        c_cur = certs[idx]
        c_nxt = certs[idx + 1]
        if not (c_nxt.now > c_cur.now):
            failures.append(
                f"chain.step_{idx}_to_{idx + 1}.non_increasing_timestamp:"
                f"{fraction_to_json(c_cur.now)}->{fraction_to_json(c_nxt.now)}"
            )
        exp_prior = c_cur.prior_unique_count + accepted_count(c_cur)
        if c_nxt.prior_unique_count != exp_prior:
            failures.append(
                f"chain.step_{idx}_to_{idx + 1}.prior_unique_count_mismatch:"
                f"expected={exp_prior},got={c_nxt.prior_unique_count}"
            )
        if c_nxt.p_prev != c_cur.power_w:
            failures.append(
                f"chain.step_{idx}_to_{idx + 1}.power_discontinuity:"
                f"expected_p_prev={fraction_to_json(c_cur.power_w)},"
                f"got={fraction_to_json(c_nxt.p_prev)}"
            )
        if c_cur.actuator_mode == "TRIP" and (
            c_nxt.actuator_mode != "TRIP" or c_nxt.power_w != Fraction(0)
        ):
            failures.append(f"chain.step_{idx}_to_{idx + 1}.trip_latch_violated")

    return (len(failures) == 0), tuple(failures)


def check_terminal_release(
    certs: Sequence[StepCertificate],
    *,
    t_cold_max_k: float | Fraction = Fraction(20, 1),
    t_warm_min_k: float | Fraction = Fraction(200, 1),
    max_allowed_temp_gap_k: float | Fraction = Fraction(30, 1),
    prior_chain_witness: PriorChainWitness | TraceAuditReport | dict[str, Any] | None = None,
    prior_chain_digest: str | None = None,
    expected_initial_prior_count: int | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Verify strict terminal-release readiness (mirrors `ClosedLoop.checkTerminalRelease`).

    Strictly stronger than prefix validity `check_trace_chain`:
    1. `check_trace_chain` passes;
    2. All strictly earlier steps `certs[:-1]` have `claimed_stop == 'continue'`;
    3. Final step `certs[-1]` has `claimed_stop == 'target_reached'`;
    4. Actual certified good `T2` observations across the chain span `[t_cold_max_k, t_warm_min_k]`
       with NO consecutive interior temperature gap exceeding `max_allowed_temp_gap_k`.
    """
    chain_ok, chain_failures = check_trace_chain(
        certs,
        prior_chain_witness=prior_chain_witness,
        prior_chain_digest=prior_chain_digest,
        expected_initial_prior_count=expected_initial_prior_count,
    )
    failures: list[str] = list(chain_failures)
    if len(certs) == 0:
        return False, tuple(failures)

    for idx, cert in enumerate(certs[:-1]):
        if cert.claimed_stop != "continue":
            failures.append(
                f"release.prefix_step_{idx}_not_continue:got={cert.claimed_stop}"
            )

    if certs[-1].claimed_stop != "target_reached":
        failures.append(
            f"release.terminal_step_not_target_reached:got={certs[-1].claimed_stop}"
        )

    t_cold_q = to_rational(t_cold_max_k)
    t_warm_q = to_rational(t_warm_min_k)
    max_gap_q = to_rational(max_allowed_temp_gap_k)
    if not (t_cold_q < t_warm_q):
        failures.append("release.invalid_temperature_support_bounds")
    elif not (max_gap_q > 0):
        failures.append("release.nonpositive_max_allowed_temp_gap")
    else:
        t2_vals = [
            ev.value
            for c in certs
            for ev in c.events
            if ev.channel == "T2" and ev.is_good
        ]
        if not any(t <= t_cold_q for t in t2_vals):
            failures.append(f"release.missing_cold_t2_support_le_{fraction_to_json(t_cold_q)}K")
        if not any(t >= t_warm_q for t in t2_vals):
            failures.append(f"release.missing_warm_t2_support_ge_{fraction_to_json(t_warm_q)}K")
        interior = sorted(t for t in t2_vals if t_cold_q <= t <= t_warm_q)
        grid = [t_cold_q, *interior, t_warm_q]
        max_observed_gap = max(grid[i + 1] - grid[i] for i in range(len(grid) - 1))
        if max_observed_gap > max_gap_q:
            failures.append(
                f"release.interior_temperature_gap_exceeded:"
                f"max_gap={fraction_to_json(max_observed_gap)}K>"
                f"limit={fraction_to_json(max_gap_q)}K"
            )

    return (chain_ok and len(failures) == 0), tuple(failures)


# ---------------------------------------------------------------------------
# M6 campaign collector & trace audit API
# ---------------------------------------------------------------------------


class TraceCertificateCollector:
    """Incremental collector converting a live simulated campaign into `StepCertificate` records.

    Tracks accumulated ledger validity, prior unique counts, per-step signed enthalpy
    balance (`<= 1 uW`), window decisions, and finite-menu decisions cleanly for M6 auditing.
    """

    def __init__(
        self,
        config: PlantConfig,
        *,
        min_coverage: float = 0.85,
        min_required_samples: int = 10,
        gain_threshold: float = 0.025,
        allow_diminishing_stop: bool = False,
        default_c_virt_j_per_k: float = 120.0,
        energy_tol_w: float = 1e-6,
    ) -> None:
        self._config = config
        self._min_coverage = float(min_coverage)
        self._min_required_samples = int(min_required_samples)
        self._gain_threshold = float(gain_threshold)
        self._allow_diminishing_stop = bool(allow_diminishing_stop)
        self._default_c_virt = float(default_c_virt_j_per_k)
        self._energy_tol_w = float(energy_tol_w)
        self._certs: list[StepCertificate] = []
        self._prior_ledger_valid: bool = True
        self._prior_unique_count: int = 0
        self._history_ids: list[tuple[str, int]] = []

    @property
    def certificates(self) -> tuple[StepCertificate, ...]:
        return tuple(self._certs)

    def record_step(
        self,
        *,
        state_before: PlantState,
        action: ControlAction,
        belief: BeliefSnapshot,
        accepted_events: Sequence[InputEvent],
        bad_events: Sequence[InputEvent] = (),
        dt_s: float | None = None,
        energy_before: tuple[float, float, float] | None = None,
        energy_after: tuple[float, float, float] | None = None,
        applied_power_w: float | None = None,
        p_no_rev_w: float | None = None,
        c_virt_j_per_k: float | None = None,
        deadline_missed: bool | None = None,
        horizon_exhausted: bool | None = None,
        feasible_menu_nonempty: bool = True,
        window_decision: WindowDecision | None = None,
        window_cert: WindowCertificate | None = None,
        menu_cert: MenuCertificate | None = None,
        label: str = "",
    ) -> StepCertificate:
        """Record one verified step certificate and advance accumulated ledger history."""
        step_dt = float(self._config.dt_control_s if dt_s is None else dt_s)
        t2_ref = (
            float(state_before.t2_latest_k)
            if state_before.t2_latest_k is not None and math.isfinite(state_before.t2_latest_k)
            else float(self._config.t_init_k)
        )
        c_virt = self._default_c_virt if c_virt_j_per_k is None else float(c_virt_j_per_k)
        thermal: ThermalStepLedger | None = None
        if energy_before is not None and energy_after is not None:
            h0, ein0, eout0 = energy_before
            h1, ein1, eout1 = energy_after
            thermal = ThermalStepLedger(
                c_real_j_per_k=nominal_real_heat_capacity_j_per_k(t2_ref, self._config),
                c_virt_j_per_k=c_virt,
                d_h_real_j=h1 - h0,
                e_in_j=ein1 - ein0,
                e_out_j=eout1 - eout0,
                energy_tol_j=self._energy_tol_w * max(step_dt, 1e-6),
            )

        prior_valid = self._prior_ledger_valid
        prior_count = self._prior_unique_count
        # If this is the first step with no prior events, mark prior_ledger_valid only if we already had valid history
        if prior_count == 0 and len(accepted_events) == 0:
            prior_valid = False

        cert = build_step_certificate(
            state=state_before,
            config=self._config,
            action=action,
            belief=belief,
            events=accepted_events,
            bad_events=bad_events,
            prior_ledger_valid=prior_valid,
            prior_unique_count=prior_count,
            min_required_samples=self._min_required_samples,
            history_event_ids=self._history_ids[-16:],
            dt_s=step_dt,
            p_prev_w=state_before.last_applied_power_w,
            power_w_override=applied_power_w,
            p_no_rev_w=p_no_rev_w,
            deadline_missed=deadline_missed,
            thermal=thermal,
            c_virt_j_per_k=c_virt,
            min_coverage=self._min_coverage,
            gain_threshold=self._gain_threshold,
            allow_diminishing_stop=self._allow_diminishing_stop,
            horizon_exhausted=horizon_exhausted,
            feasible_menu_nonempty=feasible_menu_nonempty,
            window_decision=window_decision,
            window_cert=window_cert,
            menu_cert=menu_cert,
            step_index=len(self._certs),
            label=label or f"tick_{len(self._certs)}",
        )
        self._certs.append(cert)

        # Advance accumulated history state using Python check result
        py_res = check_step_certificate(cert)
        self._prior_ledger_valid = prior_valid and py_res.ledger_ok
        for ev in accepted_events:
            if ev.quality == "good" and math.isfinite(ev.value):
                self._prior_unique_count += 1
                self._history_ids.append((ev.channel, int(ev.conversion_id)))
        return cert

    def to_trace_payload(self, *, metadata: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "schema_version": "oed2_step_certificates_v1",
            "metadata": metadata or {},
            "certificates": [c.to_dict() for c in self._certs],
        }

    def save_trace_json(
        self,
        path: str | Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(self.to_trace_payload(metadata=metadata), indent=2) + "\n",
            encoding="utf-8",
        )
        return dest


@dataclass(frozen=True)
class TraceAuditReport:
    """Complete Python + optional Lean 4 audit report for a trace of `StepCertificate`s."""

    passed: bool
    total_steps: int
    python_passed_steps: int
    python_failed_steps: int
    chain_ok: bool
    chain_failures: tuple[str, ...]
    lean_requested: bool
    lean_passed: bool | None
    lean_elapsed_s: float | None
    lean_version: str | None
    step_results: tuple[dict[str, Any], ...]
    lean_stderr: str = ""
    prior_chain_witness: PriorChainWitness | None = None
    terminal_release_requested: bool = False
    terminal_release_ok: bool | None = None
    terminal_release_failures: tuple[str, ...] = ()
    publication_checked: bool = False
    publication_ok: bool | None = None
    publication_failures: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": "oed2_cert_audit_report_v1",
            "passed": self.passed,
            "total_steps": self.total_steps,
            "python_passed_steps": self.python_passed_steps,
            "python_failed_steps": self.python_failed_steps,
            "chain_ok": self.chain_ok,
            "chain_failures": list(self.chain_failures),
            "terminal_release_requested": self.terminal_release_requested,
            "terminal_release_ok": self.terminal_release_ok,
            "terminal_release_failures": list(self.terminal_release_failures),
            "publication_checked": self.publication_checked,
            "publication_ok": self.publication_ok,
            "publication_failures": list(self.publication_failures),
            "prior_chain_witness": (
                self.prior_chain_witness.to_dict()
                if self.prior_chain_witness is not None
                else None
            ),
            "lean_requested": self.lean_requested,
            "lean_passed": self.lean_passed,
            "lean_elapsed_s": round(self.lean_elapsed_s, 4)
            if self.lean_elapsed_s is not None
            else None,
            "lean_version": self.lean_version,
            "step_results": list(self.step_results),
            "lean_stderr": self.lean_stderr,
        }


def audit_certificates(
    certs: Sequence[StepCertificate],
    *,
    run_lean: bool = False,
    prior_chain_witness: PriorChainWitness | TraceAuditReport | dict[str, Any] | None = None,
    prior_chain_digest: str | None = None,
    expected_initial_prior_count: int | None = None,
    require_terminal_release: bool = False,
    t_cold_max_k: float | Fraction = Fraction(20, 1),
    t_warm_min_k: float | Fraction = Fraction(200, 1),
    max_allowed_temp_gap_k: float | Fraction = Fraction(30, 1),
    publication: dict[str, Any] | None = None,
    require_replay_verified: bool = False,
    formal_dir: Path | None = None,
    mathlib_root: str | Path | None = None,
    lean_bin: str | Path | None = None,
    use_cache: bool = True,
    keep_witness_path: str | Path | None = None,
) -> TraceAuditReport:
    """Audit a sequence of `StepCertificate`s (per-step, chain, optional terminal release & publication)."""
    step_rows: list[dict[str, Any]] = []
    n_pass = 0
    for idx, cert in enumerate(certs):
        res = check_step_certificate(cert)
        if res.passed:
            n_pass += 1
        step_rows.append(
            {
                "index": idx,
                "step_index": cert.step_index,
                "label": cert.label,
                "now_s": fraction_to_json(cert.now),
                "power_w": fraction_to_json(cert.power_w),
                "actuator_mode": cert.actuator_mode,
                "claimed_stop": cert.claimed_stop,
                "deadline_missed": cert.deadline_missed,
                "python_check": res.to_dict(),
            }
        )

    chain_ok, chain_failures = check_trace_chain(
        certs,
        prior_chain_witness=prior_chain_witness,
        prior_chain_digest=prior_chain_digest,
        expected_initial_prior_count=expected_initial_prior_count,
    )

    terminal_ok: bool | None = None
    terminal_failures: tuple[str, ...] = ()
    if require_terminal_release:
        terminal_ok, terminal_failures = check_terminal_release(
            certs,
            t_cold_max_k=t_cold_max_k,
            t_warm_min_k=t_warm_min_k,
            max_allowed_temp_gap_k=max_allowed_temp_gap_k,
            prior_chain_witness=prior_chain_witness,
            prior_chain_digest=prior_chain_digest,
            expected_initial_prior_count=expected_initial_prior_count,
        )

    pub_checked = False
    pub_ok: bool | None = None
    pub_failures: tuple[str, ...] = ()
    if publication is not None:
        pub_checked = True
        pub_ok, pub_failures = verify_publication_bundle(
            certs,
            publication,
            require_replay_verified=require_replay_verified,
        )
    elif require_terminal_release:
        pub_checked = True
        pub_ok = False
        pub_failures = ("terminal_release.missing_publication",)
        terminal_ok = False
        terminal_failures = (*terminal_failures, "terminal_release.missing_publication")

    n_total = len(certs)
    n_fail = n_total - n_pass
    lean_passed: bool | None = None
    lean_elapsed: float | None = None
    lean_ver: str | None = None
    lean_stderr = ""

    # Only allow non-fresh Lean check when a cryptographically valid prior_chain_witness was verified.
    has_valid_prior_witness = False
    if prior_chain_witness is not None:
        w_ok, _, _ = verify_prior_chain_witness(prior_chain_witness)
        has_valid_prior_witness = w_ok
    lean_require_fresh = not has_valid_prior_witness

    if run_lean:
        if require_terminal_release:
            lean_res = verify_terminal_release_in_lean(
                certs,
                t_cold_max_k=t_cold_max_k,
                t_warm_min_k=t_warm_min_k,
                max_allowed_temp_gap_k=max_allowed_temp_gap_k,
                require_fresh_start=lean_require_fresh,
                expected=True,
                formal_dir=formal_dir,
                mathlib_root=mathlib_root,
                lean_bin=lean_bin,
                use_cache=use_cache,
                keep_witness_path=keep_witness_path,
            )
        else:
            lean_res = verify_trace_chain_in_lean(
                certs,
                require_fresh_start=lean_require_fresh,
                expected=True,
                formal_dir=formal_dir,
                mathlib_root=mathlib_root,
                lean_bin=lean_bin,
                use_cache=use_cache,
                keep_witness_path=keep_witness_path,
            )
        lean_passed = lean_res.passed
        lean_elapsed = lean_res.elapsed_s
        lean_ver = lean_res.lean_version
        lean_stderr = lean_res.stderr

    overall_passed = (
        (n_total > 0)
        and (n_fail == 0)
        and chain_ok
        and (terminal_ok is not False)
        and (pub_ok is not False)
        and (lean_passed is not False)
    )
    sealed_witness: PriorChainWitness | None = None
    if overall_passed and chain_ok and n_total > 0:
        sealed_witness = build_prior_chain_witness(certs, prior_chain_witness=prior_chain_witness)

    return TraceAuditReport(
        passed=overall_passed,
        total_steps=n_total,
        python_passed_steps=n_pass,
        python_failed_steps=n_fail,
        chain_ok=chain_ok,
        chain_failures=chain_failures,
        lean_requested=run_lean,
        lean_passed=lean_passed,
        lean_elapsed_s=lean_elapsed,
        lean_version=lean_ver,
        step_results=tuple(step_rows),
        lean_stderr=lean_stderr,
        prior_chain_witness=sealed_witness,
        terminal_release_requested=require_terminal_release,
        terminal_release_ok=terminal_ok,
        terminal_release_failures=terminal_failures,
        publication_checked=pub_checked,
        publication_ok=pub_ok,
        publication_failures=pub_failures,
    )


def load_trace_bundle(path: str | Path) -> tuple[list[StepCertificate], dict[str, Any] | None]:
    """Load `(certificates, optional_publication)` from a JSON trace bundle."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    publication: dict[str, Any] | None = None
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        if "certificates" in raw:
            items = raw["certificates"]
        elif "steps" in raw:
            items = raw["steps"]
        else:
            raise ValueError("trace JSON object must contain 'certificates' or 'steps' key")
        if "publication" in raw:
            publication = raw["publication"]
    else:
        raise TypeError("trace JSON must be a list or object")
    return [StepCertificate.from_dict(item) for item in items], publication


def load_trace_certificates(path: str | Path) -> list[StepCertificate]:
    """Load `StepCertificate` records from a JSON trace file."""
    certs, _ = load_trace_bundle(path)
    return certs


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit OED2 closed-loop step certificates in Python and optionally Lean 4."
    )
    parser.add_argument(
        "--trace",
        required=True,
        help="Path to input JSON trace file containing step certificates.",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Path to write JSON certificate audit report.",
    )
    parser.add_argument(
        "--run-lean",
        action="store_true",
        help="Also generate a Lean 4 witness and verify via `decide +kernel`.",
    )
    parser.add_argument(
        "--require-terminal-release",
        action="store_true",
        help="Enforce strict terminal release (`target_reached`, cold+warm T2 support, publication binding).",
    )
    parser.add_argument(
        "--t-cold-max-k",
        type=float,
        default=20.0,
        help="Cold-end T2 support upper bound [K] for terminal release (default: 20.0).",
    )
    parser.add_argument(
        "--t-warm-min-k",
        type=float,
        default=200.0,
        help="Warm-end T2 support lower bound [K] for terminal release (default: 200.0).",
    )
    parser.add_argument(
        "--max-allowed-temp-gap-k",
        type=float,
        default=30.0,
        help="Maximum allowed interior T2 gap [K] across [t_cold_max_k, t_warm_min_k] (default: 30.0).",
    )
    parser.add_argument(
        "--require-replay-verified",
        action="store_true",
        help="Require publication['replay_verified'] == True on terminal release.",
    )
    parser.add_argument(
        "--keep-witness",
        default=None,
        help="Optional path to save the generated Lean 4 witness file.",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable cached .olean reuse and recompile all Lean modules cleanly.",
    )
    args = parser.parse_args(argv)

    certs, publication = load_trace_bundle(args.trace)
    report = audit_certificates(
        certs,
        run_lean=bool(args.run_lean),
        require_terminal_release=bool(args.require_terminal_release),
        t_cold_max_k=args.t_cold_max_k,
        t_warm_min_k=args.t_warm_min_k,
        max_allowed_temp_gap_k=args.max_allowed_temp_gap_k,
        publication=publication,
        require_replay_verified=bool(args.require_replay_verified),
        use_cache=not bool(args.no_cache),
        keep_witness_path=args.keep_witness,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "LEAN_MODULES",
    "RATIONAL_SCALE",
    "ActuatorMode",
    "LeanVerificationResult",
    "MenuCertificate",
    "MenuOptionCert",
    "PriorChainWitness",
    "PythonCheckResult",
    "RationalEvent",
    "StepCertificate",
    "ThermalStepLedger",
    "TraceAuditReport",
    "TraceCertificateCollector",
    "WindowCertificate",
    "accepted_count",
    "audit_certificates",
    "build_menu_certificate",
    "build_prior_chain_witness",
    "build_step_certificate",
    "build_window_certificate",
    "check_menu_certificate",
    "check_step_certificate",
    "check_terminal_release",
    "check_trace_chain",
    "check_window_certificate",
    "compute_applied_powers_digest",
    "compute_ledger_digest",
    "compute_possible_winners",
    "compute_prior_witness_digest",
    "compute_publication_binding_sha256",
    "decide_stop_rat",
    "ensure_compiled_oleans",
    "fraction_from_json",
    "fraction_to_json",
    "generate_lean_chain_witness_source",
    "generate_lean_terminal_release_witness_source",
    "generate_lean_witness_source",
    "is_admissible_power_rat",
    "load_trace_bundle",
    "load_trace_certificates",
    "main",
    "nominal_real_heat_capacity_j_per_k",
    "rat_to_lean",
    "resolve_lean_toolchain",
    "safe_fallback_power_rat",
    "seal_publication_bundle",
    "snapshot_plant_energy",
    "to_rational",
    "verify_certificates_in_lean",
    "verify_prior_chain_witness",
    "verify_publication_bundle",
    "verify_terminal_release_in_lean",
    "verify_trace_chain_in_lean",
]
