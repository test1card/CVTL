"""Офлайн-проверка сокращённой Фазы B для табличного тракта CryoDAQ (без тактовых метрик Rust).

Проверяет точность мощности по ветвям A, B и A+B против внешнего эталона,
остаток неактивной ветви, свежий OFF A/B, независимое аппаратное отключение
и запас по непрерывной DC-огибающей Keithley 2604B (6 В / 3 А и 40 В / 1 А,
с учётом сопротивления петли проводов R_loop, предела падения Force–Sense
≤ 3 В на провод и коэффициентов запаса k_v = k_i = 0,9, как в cvtl-envelope).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

MODES = ("OFF", "A", "B", "A+B", "CUTOFF")
REQUIRED_COLUMNS = (
    "step_id",
    "mode",
    "a_voltage_v",
    "a_current_a",
    "b_voltage_v",
    "b_current_a",
    "a_reference_w",
    "b_reference_w",
    "total_reference_w",
    "fresh_off_a",
    "fresh_off_b",
    "cutoff_verified",
)


def _float(raw: str, field: str, row_num: int) -> float:
    text = raw.strip()
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"Строка {row_num}: некорректное число в {field}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Строка {row_num}: нефинитное значение в {field}")
    return value


def _optional_float(raw: str, field: str, row_num: int) -> float | None:
    text = raw.strip()
    if not text or text.lower() in {"null", "none", "na", "n/a"}:
        return None
    return _float(text, field, row_num)


def _tribool(raw: str, field: str, row_num: int) -> bool | None:
    text = raw.strip().lower()
    if text in {"true", "1", "yes", "pass", "ok"}:
        return True
    if text in {"false", "0", "no", "fail"}:
        return False
    if text in {"", "unknown", "null", "none", "na", "n/a"}:
        return None
    raise ValueError(f"Строка {row_num}: ожидалось true/false/unknown в {field}, получено {raw!r}")


def _within_2604b_dc_envelope(
    u_force_v: float,
    current_a: float,
    *,
    k_v: float = 1.0,
    k_i: float = 1.0,
) -> bool:
    """Проверка рабочей точки (U_force, I) на принадлежность DC-огибающей Keithley 2604B.

    Повторяет формулу ``crates/cvtl-envelope/src/lib.rs:is_permitted``:
    ``(|I| <= 3*k_i и |U_force| <= 6*k_v)`` ИЛИ ``(|I| <= 1*k_i и |U_force| <= 40*k_v)``.
    """
    u = abs(u_force_v)
    i = abs(current_a)
    return (i <= 3.0 * k_i + 1e-9 and u <= 6.0 * k_v + 1e-9) or (
        i <= 1.0 * k_i + 1e-9 and u <= 40.0 * k_v + 1e-9
    )


def _max_2604b_power_w(
    resistance_ohm: float,
    *,
    loop_resistance_ohm: float = 0.0,
    k_v: float = 0.9,
    k_i: float = 0.9,
    max_lead_drop_v: float = 3.0,
    max_lead_fraction: float = 1.0,
) -> dict[str, float]:
    """Максимальная непрерывная DC-мощность одной ветви Keithley 2604B (6 В/3 А и 40 В/1 А).

    Согласовано с ``crates/cvtl-envelope`` (SPEC-2602BD): учитывает сопротивление петли
    токовых проводов ``R_loop``, ограничение падения Force–Sense ``<= max_lead_drop_v``
    на один провод и запасы ``k_v, k_i``. При неизвестном распределении ``R_loop`` между
    прямым и обратным проводом используется консервативная доля ``max_lead_fraction = 1.0``
    (всё падение петли может приходиться на один провод); при попроводном измерении —
    фактическая максимальная доля ``max(pos, neg) / total >= 0.5``.
    """
    if resistance_ohm <= 0 or loop_resistance_ohm < 0:
        raise ValueError("resistance_ohm must be > 0 and loop_resistance_ohm >= 0")
    if not (0 < k_v <= 1.0 and 0 < k_i <= 1.0):
        raise ValueError("k_v and k_i must be in (0, 1]")
    if not (0.5 <= max_lead_fraction <= 1.0):
        raise ValueError("max_lead_fraction must be in [0.5, 1.0]")

    total_r = resistance_ohm + loop_resistance_ohm
    worst_single_lead_r = loop_resistance_ohm * max_lead_fraction

    def _eval(kv: float, ki: float) -> tuple[float, float, float]:
        i_lead_lim = (max_lead_drop_v * kv / worst_single_lead_r) if worst_single_lead_r > 0 else math.inf
        i_6v = min(3.0 * ki, (6.0 * kv) / total_r, i_lead_lim)
        i_40v = min(1.0 * ki, (40.0 * kv) / total_r, i_lead_lim)
        p_6v = (i_6v**2) * resistance_ohm
        p_40v = (i_40v**2) * resistance_ohm
        return p_6v, p_40v, max(p_6v, p_40v)

    p_6v_nom, p_40v_nom, p_max_nom = _eval(1.0, 1.0)
    p_6v_m, p_40v_m, p_max_m = _eval(k_v, k_i)
    return {
        "evaluated_resistance_ohm": round(resistance_ohm, 3),
        "loop_resistance_ohm": round(loop_resistance_ohm, 4),
        "max_lead_fraction": round(max_lead_fraction, 4),
        "k_v": k_v,
        "k_i": k_i,
        "max_power_6v_3a_nominal_w": round(p_6v_nom, 3),
        "max_power_40v_1a_nominal_w": round(p_40v_nom, 3),
        "max_single_branch_nominal_w": round(p_max_nom, 3),
        "max_power_6v_3a_w": round(p_6v_m, 3),
        "max_power_40v_1a_w": round(p_40v_m, 3),
        "max_single_branch_w": round(p_max_m, 3),
    }


def _worst_case_2604b_power_w(
    r_samples: list[float],
    *,
    loop_resistance_ohm: float = 0.0,
    k_v: float = 0.9,
    k_i: float = 0.9,
    max_lead_drop_v: float = 3.0,
    max_lead_fraction: float = 1.0,
) -> dict[str, float]:
    """Консервативный минимум мощности по подтверждённому интервалу [R_min, R_max].

    Как в ``crates/cvtl-envelope/src/lib.rs:advise``, минимум объединения двух
    режимов (6 В/3 А и 40 В/1 А) на отрезке [R_min, R_max] достигается на одном
    из концов или в точке пересечения ветвей ``6*k_v/k_i - R_loop``.
    """
    r_lo = min(r_samples)
    r_hi = max(r_samples)

    def _candidates(kv: float, ki: float) -> list[float]:
        cands = [r_lo, r_hi]
        cross = 6.0 * kv / ki - loop_resistance_ohm
        if r_lo <= cross <= r_hi and cross > 0:
            cands.append(cross)
        return cands

    worst_m = min(
        (
            _max_2604b_power_w(
                r,
                loop_resistance_ohm=loop_resistance_ohm,
                k_v=k_v,
                k_i=k_i,
                max_lead_drop_v=max_lead_drop_v,
                max_lead_fraction=max_lead_fraction,
            )
            for r in _candidates(k_v, k_i)
        ),
        key=lambda item: item["max_single_branch_w"],
    )
    worst_nom = min(
        (
            _max_2604b_power_w(
                r,
                loop_resistance_ohm=loop_resistance_ohm,
                k_v=k_v,
                k_i=k_i,
                max_lead_drop_v=max_lead_drop_v,
                max_lead_fraction=max_lead_fraction,
            )
            for r in _candidates(1.0, 1.0)
        ),
        key=lambda item: item["max_single_branch_nominal_w"],
    )
    return {
        **worst_m,
        "max_power_6v_3a_nominal_w": worst_nom["max_power_6v_3a_nominal_w"],
        "max_power_40v_1a_nominal_w": worst_nom["max_power_40v_1a_nominal_w"],
        "max_single_branch_nominal_w": worst_nom["max_single_branch_nominal_w"],
    }


def evaluate_cryodaq_phase_b(
    csv_path: str | Path,
    *,
    power_abs_tol_w: float = 0.05,
    power_rel_tol: float = 0.01,
    inactive_limit_w: float = 0.005,
    target_peak_power_w: float = 22.0,
    loop_resistance_ohm: float = 0.0,
    k_v: float = 0.9,
    k_i: float = 0.9,
    max_lead_drop_v: float = 3.0,
) -> dict:
    """Проверить CSV-таблицу сокращённой Фазы B для CryoDAQ."""
    path = Path(csv_path)
    raw_bytes = path.read_bytes()
    csv_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    lines = raw_bytes.decode("utf-8").splitlines()
    reader = csv.DictReader(lines)
    if reader.fieldnames is None or not set(REQUIRED_COLUMNS) <= set(reader.fieldnames):
        missing = sorted(set(REQUIRED_COLUMNS) - set(reader.fieldnames or ()))
        raise ValueError(f"Отсутствуют обязательные колонки: {', '.join(missing)}")
    has_force_a = "a_force_voltage_v" in reader.fieldnames
    has_force_b = "b_force_voltage_v" in reader.fieldnames
    has_lead_a = {"a_force_pos_drop_v", "a_force_neg_drop_v"} <= set(reader.fieldnames)
    has_lead_b = {"b_force_pos_drop_v", "b_force_neg_drop_v"} <= set(reader.fieldnames)

    rows_out = []
    seen_modes: set[str] = set()
    failures: list[str] = []
    r_a_samples: list[float] = []
    r_b_samples: list[float] = []
    r_loop_a_samples: list[float] = []
    r_loop_b_samples: list[float] = []
    lead_frac_a_samples: list[float] = []
    lead_frac_b_samples: list[float] = []
    loop_sources_a: set[str] = set()
    loop_sources_b: set[str] = set()
    max_branch_err_w = 0.0
    max_total_err_w = 0.0
    max_inactive_w = 0.0

    for idx, row in enumerate(reader, start=2):
        step_id = row["step_id"].strip() or f"row-{idx}"
        mode = row["mode"].strip().upper()
        if mode not in MODES:
            raise ValueError(f"Строка {idx}: неизвестный режим {mode!r}, ожидается один из {MODES}")
        seen_modes.add(mode)
        u_a = _float(row["a_voltage_v"], "a_voltage_v", idx)
        i_a = _float(row["a_current_a"], "a_current_a", idx)
        u_b = _float(row["b_voltage_v"], "b_voltage_v", idx)
        i_b = _float(row["b_current_a"], "b_current_a", idx)
        u_fa = _optional_float(row["a_force_voltage_v"], "a_force_voltage_v", idx) if has_force_a else None
        u_fb = _optional_float(row["b_force_voltage_v"], "b_force_voltage_v", idx) if has_force_b else None
        pos_a = _optional_float(row["a_force_pos_drop_v"], "a_force_pos_drop_v", idx) if has_lead_a else None
        neg_a = _optional_float(row["a_force_neg_drop_v"], "a_force_neg_drop_v", idx) if has_lead_a else None
        pos_b = _optional_float(row["b_force_pos_drop_v"], "b_force_pos_drop_v", idx) if has_lead_b else None
        neg_b = _optional_float(row["b_force_neg_drop_v"], "b_force_neg_drop_v", idx) if has_lead_b else None
        p_a = u_a * i_a
        p_b = u_b * i_b
        p_tot = p_a + p_b
        if p_a < -5e-4 or p_b < -5e-4:
            raise ValueError(f"Строка {idx} ({step_id}): отрицательная диссипативная мощность (проверьте полярность)")
        ref_a = _optional_float(row["a_reference_w"], "a_reference_w", idx)
        ref_b = _optional_float(row["b_reference_w"], "b_reference_w", idx)
        ref_tot = _optional_float(row["total_reference_w"], "total_reference_w", idx)
        off_a = _tribool(row["fresh_off_a"], "fresh_off_a", idx)
        off_b = _tribool(row["fresh_off_b"], "fresh_off_b", idx)
        cutoff_ok = _tribool(row["cutoff_verified"], "cutoff_verified", idx)

        step_failures: list[str] = []
        err_a = None if ref_a is None else p_a - ref_a
        err_b = None if ref_b is None else p_b - ref_b
        err_tot = None if ref_tot is None else p_tot - ref_tot

        def _within_tol(err: float, ref: float) -> bool:
            return abs(err) <= max(power_abs_tol_w, power_rel_tol * abs(ref))

        def _check_active_branch(
            branch: str,
            u_sense: float,
            current: float,
            power: float,
            u_force: float | None,
            pos_drop: float | None,
            neg_drop: float | None,
            err: float | None,
            ref: float | None,
            r_list: list[float],
            r_loop_list: list[float],
            lead_frac_list: list[float],
            source_set: set[str],
            row_step_id: str,
            row_failures: list[str],
        ) -> None:
            nonlocal max_branch_err_w
            if abs(current) > 1e-3 and u_sense > 0 and power > inactive_limit_w:
                r_list.append(u_sense / abs(current))
                if pos_drop is not None and neg_drop is not None:
                    source_set.add("measured_per_lead")
                    if pos_drop < -1e-2 or neg_drop < -1e-2:
                        row_failures.append(
                            f"{row_step_id}: отрицательное падение на проводе ветви {branch} "
                            f"(+{pos_drop:.3f}/-{neg_drop:.3f} В)"
                        )
                    else:
                        total_drop = max(pos_drop, 0.0) + max(neg_drop, 0.0)
                        max_one_lead = max(abs(pos_drop), abs(neg_drop))
                        r_loop_list.append(total_drop / abs(current))
                        frac = max(0.5, max_one_lead / total_drop) if total_drop > 1e-9 else 0.5
                        lead_frac_list.append(min(1.0, frac))
                        if max_one_lead > max_lead_drop_v:
                            row_failures.append(
                                f"{row_step_id}: падение Force–Sense ветви {branch} ({max_one_lead:.2f} В на провод) "
                                f"> {max_lead_drop_v:.1f} В"
                            )
                    u_force_from_leads = u_sense + max(pos_drop, 0.0) + max(neg_drop, 0.0)
                    if u_force is not None:
                        if u_force < u_sense - 1e-2:
                            row_failures.append(
                                f"{row_step_id}: U_force_{branch} ({u_force:.3f} В) < U_sense_{branch} ({u_sense:.3f} В)"
                            )
                        elif abs(u_force - u_force_from_leads) > 0.05:
                            row_failures.append(
                                f"{row_step_id}: расхождение U_force_{branch} ({u_force:.3f} В) с суммой "
                                f"U_sense + падения на проводах ({u_force_from_leads:.3f} В)"
                            )
                        u_force_eff = max(u_force, u_force_from_leads)
                    else:
                        u_force_eff = u_force_from_leads
                elif pos_drop is not None or neg_drop is not None:
                    source_set.add("measured_partial_lead")
                    known_drop = pos_drop if pos_drop is not None else neg_drop
                    assert known_drop is not None
                    row_failures.append(
                        f"{row_step_id}: задано падение только на одном проводе ветви {branch} "
                        "(требуются обе колонки pos/neg)"
                    )
                    reported_drop_exceed = False
                    if known_drop < -1e-2:
                        row_failures.append(
                            f"{row_step_id}: отрицательное падение на проводе ветви {branch} "
                            f"({known_drop:.3f} В)"
                        )
                    elif abs(known_drop) > max_lead_drop_v:
                        reported_drop_exceed = True
                        row_failures.append(
                            f"{row_step_id}: падение Force–Sense ветви {branch} ({abs(known_drop):.2f} В на провод) "
                            f"> {max_lead_drop_v:.1f} В"
                        )
                    known_pos = max(known_drop, 0.0)
                    if u_force is not None:
                        if u_force < u_sense - 1e-2:
                            row_failures.append(
                                f"{row_step_id}: U_force_{branch} ({u_force:.3f} В) < U_sense_{branch} ({u_sense:.3f} В)"
                            )
                        elif u_force < u_sense + known_pos - 0.05:
                            row_failures.append(
                                f"{row_step_id}: U_force_{branch} ({u_force:.3f} В) меньше "
                                f"U_sense + измеренное падение на проводе ({u_sense + known_pos:.3f} В)"
                            )
                        drop_eff = max(max(u_force - u_sense, 0.0), known_pos)
                        u_force_eff = max(u_force, u_sense + known_pos)
                    else:
                        est_drop = abs(current) * loop_resistance_ohm
                        drop_eff = max(known_pos, est_drop)
                        u_force_eff = u_sense + drop_eff
                    r_loop_list.append(drop_eff / abs(current))
                    lead_frac_list.append(1.0)
                    if not reported_drop_exceed and drop_eff > max_lead_drop_v:
                        row_failures.append(
                            f"{row_step_id}: падение Force–Sense ветви {branch} ({drop_eff:.2f} В) "
                            f"> {max_lead_drop_v:.1f} В"
                        )
                elif u_force is not None:
                    source_set.add("measured_force_sense")
                    drop = u_force - u_sense
                    if drop < -1e-2:
                        row_failures.append(
                            f"{row_step_id}: U_force_{branch} ({u_force:.3f} В) < U_sense_{branch} ({u_sense:.3f} В)"
                        )
                    else:
                        r_loop_list.append(max(drop, 0.0) / abs(current))
                        lead_frac_list.append(1.0)
                        # Without per-lead measurement, conservatively bound total loop drop by max_lead_drop_v
                        if abs(drop) > max_lead_drop_v:
                            row_failures.append(
                                f"{row_step_id}: падение Force–Sense ветви {branch} ({abs(drop):.2f} В суммарно "
                                f"при неизвестной асимметрии проводов) > {max_lead_drop_v:.1f} В"
                            )
                    u_force_eff = u_force
                else:
                    source_set.add("cli_assumed" if loop_resistance_ohm > 0 else "unmeasured_assumed_zero")
                    est_drop = abs(current) * loop_resistance_ohm
                    r_loop_list.append(loop_resistance_ohm)
                    lead_frac_list.append(1.0)
                    if est_drop > max_lead_drop_v:
                        row_failures.append(
                            f"{row_step_id}: расчётное падение Force–Sense ветви {branch} ({est_drop:.2f} В "
                            f"при R_loop={loop_resistance_ohm:.3f} Ом) > {max_lead_drop_v:.1f} В"
                        )
                    u_force_eff = u_sense + est_drop

                if not _within_2604b_dc_envelope(u_force_eff, current, k_v=1.0, k_i=1.0):
                    row_failures.append(
                        f"{row_step_id}: рабочая точка ветви {branch} ({u_force_eff:.3f} В, {current:.3f} А) "
                        "выходит за непрерывную DC-огибающую Keithley 2604B (6 В/3 А, 40 В/1 А)"
                    )
                elif not _within_2604b_dc_envelope(u_force_eff, current, k_v=k_v, k_i=k_i):
                    row_failures.append(
                        f"{row_step_id}: рабочая точка ветви {branch} ({u_force_eff:.3f} В, {current:.3f} А) "
                        f"выходит за DC-огибающую Keithley 2604B с запасами k_v={k_v}, k_i={k_i}"
                    )
            else:
                row_failures.append(
                    f"{row_step_id}: отсутствует измеренное возбуждение активной ветви {branch} "
                    f"(U={u_sense:.4f} В, I={current:.4f} А, P={power:.4f} Вт)"
                )

            if err is None:
                row_failures.append(
                    f"{row_step_id}: отсутствует {branch.lower()}_reference_w для активной ветви {branch}"
                )
            else:
                max_branch_err_w = max(max_branch_err_w, abs(err))
                if not _within_tol(err, ref):
                    row_failures.append(f"{row_step_id}: ошибка ветви {branch} {err:+.4f} Вт превышает допуск")

        if mode in ("A", "A+B"):
            _check_active_branch(
                "A", u_a, i_a, p_a, u_fa, pos_a, neg_a, err_a, ref_a,
                r_a_samples, r_loop_a_samples, lead_frac_a_samples, loop_sources_a, step_id, step_failures,
            )
        else:
            max_inactive_w = max(max_inactive_w, abs(p_a))
            if abs(p_a) > inactive_limit_w:
                step_failures.append(f"{step_id}: остаток неактивной ветви A {p_a:.4f} Вт > {inactive_limit_w} Вт")

        if mode in ("B", "A+B"):
            _check_active_branch(
                "B", u_b, i_b, p_b, u_fb, pos_b, neg_b, err_b, ref_b,
                r_b_samples, r_loop_b_samples, lead_frac_b_samples, loop_sources_b, step_id, step_failures,
            )
        else:
            max_inactive_w = max(max_inactive_w, abs(p_b))
            if abs(p_b) > inactive_limit_w:
                step_failures.append(f"{step_id}: остаток неактивной ветви B {p_b:.4f} Вт > {inactive_limit_w} Вт")

        if mode in ("A", "B", "A+B") and err_tot is not None:
            max_total_err_w = max(max_total_err_w, abs(err_tot))
            if not _within_tol(err_tot, ref_tot):
                step_failures.append(f"{step_id}: ошибка суммарной мощности {err_tot:+.4f} Вт превышает допуск")

        if mode == "OFF":
            if off_a is not True:
                step_failures.append(f"{step_id}: fresh_off_a не подтверждён (значение={off_a})")
            if off_b is not True:
                step_failures.append(f"{step_id}: fresh_off_b не подтверждён (значение={off_b})")

        if mode == "CUTOFF" and cutoff_ok is not True:
            step_failures.append(f"{step_id}: независимое аппаратное отключение не подтверждено")

        failures.extend(step_failures)
        rows_out.append({
            "step_id": step_id,
            "mode": mode,
            "p_a_w": round(p_a, 6),
            "p_b_w": round(p_b, 6),
            "p_total_w": round(p_tot, 6),
            "err_a_w": None if err_a is None else round(err_a, 6),
            "err_b_w": None if err_b is None else round(err_b, 6),
            "err_total_w": None if err_tot is None else round(err_tot, 6),
            "fresh_off_a": off_a,
            "fresh_off_b": off_b,
            "cutoff_verified": cutoff_ok,
            "passed": not step_failures,
            "failures": step_failures,
        })

    if not rows_out:
        raise ValueError("CSV-таблица не содержит ни одной строки")

    missing_modes = sorted(set(MODES) - seen_modes)
    for m in missing_modes:
        failures.append(f"Отсутствует обязательный режим проверки: {m}")

    def _format_loop_source(sources: set[str]) -> str:
        if len(sources) == 1:
            return next(iter(sources))
        return "+".join(sorted(sources)) if sources else "unmeasured_assumed_zero"

    headroom: dict[str, object] = {}
    if r_a_samples:
        ra_mean = sum(r_a_samples) / len(r_a_samples)
        rla = max(r_loop_a_samples) if r_loop_a_samples else loop_resistance_ohm
        lfa = max(lead_frac_a_samples) if lead_frac_a_samples else 1.0
        headroom["branch_a_ohm"] = round(ra_mean, 3)
        headroom["branch_a_ohm_min"] = round(min(r_a_samples), 3)
        headroom["branch_a_ohm_max"] = round(max(r_a_samples), 3)
        headroom["branch_a_loop_ohm"] = round(rla, 4)
        headroom["branch_a_loop_ohm_source"] = _format_loop_source(loop_sources_a)
        headroom["branch_a_lead_drop_model"] = (
            "measured_per_lead" if loop_sources_a == {"measured_per_lead"} else "conservative_single_lead"
        )
        headroom["branch_a_2604b"] = _worst_case_2604b_power_w(
            r_a_samples, loop_resistance_ohm=rla, k_v=k_v, k_i=k_i,
            max_lead_drop_v=max_lead_drop_v, max_lead_fraction=lfa,
        )
    else:
        failures.append("Отсутствуют измерения возбуждения/сопротивления ветви A: запас Keithley 2604B не подтверждён")

    if r_b_samples:
        rb_mean = sum(r_b_samples) / len(r_b_samples)
        rlb = max(r_loop_b_samples) if r_loop_b_samples else loop_resistance_ohm
        lfb = max(lead_frac_b_samples) if lead_frac_b_samples else 1.0
        headroom["branch_b_ohm"] = round(rb_mean, 3)
        headroom["branch_b_ohm_min"] = round(min(r_b_samples), 3)
        headroom["branch_b_ohm_max"] = round(max(r_b_samples), 3)
        headroom["branch_b_loop_ohm"] = round(rlb, 4)
        headroom["branch_b_loop_ohm_source"] = _format_loop_source(loop_sources_b)
        headroom["branch_b_lead_drop_model"] = (
            "measured_per_lead" if loop_sources_b == {"measured_per_lead"} else "conservative_single_lead"
        )
        headroom["branch_b_2604b"] = _worst_case_2604b_power_w(
            r_b_samples, loop_resistance_ohm=rlb, k_v=k_v, k_i=k_i,
            max_lead_drop_v=max_lead_drop_v, max_lead_fraction=lfb,
        )
    else:
        failures.append("Отсутствуют измерения возбуждения/сопротивления ветви B: запас Keithley 2604B не подтверждён")

    if r_a_samples and r_b_samples:
        combined_max = (
            headroom["branch_a_2604b"]["max_single_branch_w"]
            + headroom["branch_b_2604b"]["max_single_branch_w"]
        )
        combined_nom = (
            headroom["branch_a_2604b"]["max_single_branch_nominal_w"]
            + headroom["branch_b_2604b"]["max_single_branch_nominal_w"]
        )
        headroom["combined_2604b_nominal_max_w"] = round(combined_nom, 3)
        headroom["combined_2604b_max_w"] = round(combined_max, 3)
        headroom["reaches_target_peak_w"] = combined_max >= target_peak_power_w
        if not headroom["reaches_target_peak_w"]:
            failures.append(
                f"Запас Keithley 2604B по ветвям A+B с запасами ({combined_max:.2f} Вт, "
                f"номинал {combined_nom:.2f} Вт) ниже целевой пиковой мощности ({target_peak_power_w:.2f} Вт)"
            )

    measured_loop_sources = {"measured_per_lead", "measured_force_sense"}
    warnings_out: list[str] = []
    for branch_label, src_set, r_samples in (
        ("A", loop_sources_a, r_a_samples),
        ("B", loop_sources_b, r_b_samples),
    ):
        if not r_samples:
            continue
        if "unmeasured_assumed_zero" in src_set:
            warnings_out.append(
                f"Ветвь {branch_label}: сопротивление проводов Force–Sense не измерено (принято 0 Ом); "
                f"для подтверждения запаса 2604B заполните {branch_label.lower()}_force_voltage_v "
                f"или {branch_label.lower()}_force_pos/neg_drop_v."
            )
        if "cli_assumed" in src_set:
            warnings_out.append(
                f"Ветвь {branch_label}: использовано предположенное сопротивление проводов "
                f"(--loop-resistance-ohm={loop_resistance_ohm:.4g} Ом) вместо измеренного Force–Sense."
            )
        if "measured_partial_lead" in src_set:
            warnings_out.append(
                f"Ветвь {branch_label}: измерение падения на проводах Force–Sense неполное (только один провод)."
            )
    headroom["loop_resistance_measured"] = bool(
        r_a_samples
        and r_b_samples
        and loop_sources_a
        and loop_sources_b
        and loop_sources_a <= measured_loop_sources
        and loop_sources_b <= measured_loop_sources
    )

    return {
        "schema_version": 1,
        "kind": "trimmed_phase_b_cryodaq",
        "note": "Сокращённая Фаза B для CryoDAQ (без тактовых метрик контура управления Rust); допуск утверждает ответственный.",
        "input_sha256": csv_sha256,
        "row_count": len(rows_out),
        "modes_present": sorted(seen_modes),
        "missing_modes": missing_modes,
        "max_branch_error_w": round(max_branch_err_w, 6),
        "max_total_error_w": round(max_total_err_w, 6),
        "max_inactive_residual_w": round(max_inactive_w, 6),
        "keithley_2604b_headroom": headroom,
        "passed": not failures,
        "failures": failures,
        "warnings": warnings_out,
        "rows": rows_out,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--power-abs-tol-w", type=float, default=0.05)
    parser.add_argument("--power-rel-tol", type=float, default=0.01)
    parser.add_argument("--inactive-limit-w", type=float, default=0.005)
    parser.add_argument("--target-peak-power-w", type=float, default=22.0)
    parser.add_argument("--loop-resistance-ohm", type=float, default=0.0)
    parser.add_argument("--k-v", type=float, default=0.9)
    parser.add_argument("--k-i", type=float, default=0.9)
    args = parser.parse_args(argv)
    report = evaluate_cryodaq_phase_b(
        args.csv_path,
        power_abs_tol_w=args.power_abs_tol_w,
        power_rel_tol=args.power_rel_tol,
        inactive_limit_w=args.inactive_limit_w,
        target_peak_power_w=args.target_peak_power_w,
        loop_resistance_ohm=args.loop_resistance_ohm,
        k_v=args.k_v,
        k_i=args.k_i,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
