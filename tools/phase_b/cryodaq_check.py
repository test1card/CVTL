"""Офлайн-проверка сокращённой Фазы B для табличного тракта CryoDAQ (без тактовых метрик Rust).

Проверяет точность мощности по ветвям A, B и A+B против внешнего эталона,
остаток неактивной ветви, свежий OFF A/B, независимое аппаратное отключение
и запас по огибающей Keithley 2604B (20 В / 3 А и 40 В / 1 А).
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


def _max_2604b_power_w(resistance_ohm: float) -> dict[str, float]:
    """Максимальная мощность одной ветви Keithley 2604B при R (20В/3А и 40В/1А)."""
    p_20v = min(20.0**2 / resistance_ohm, (3.0**2) * resistance_ohm)
    p_40v = min(40.0**2 / resistance_ohm, (1.0**2) * resistance_ohm)
    return {
        "max_power_20v_3a_w": round(p_20v, 3),
        "max_power_40v_1a_w": round(p_40v, 3),
        "max_single_branch_w": round(max(p_20v, p_40v), 3),
    }


def evaluate_cryodaq_phase_b(
    csv_path: str | Path,
    *,
    power_abs_tol_w: float = 0.05,
    power_rel_tol: float = 0.01,
    inactive_limit_w: float = 0.005,
    target_peak_power_w: float = 22.0,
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

    rows_out = []
    seen_modes: set[str] = set()
    failures: list[str] = []
    r_a_samples: list[float] = []
    r_b_samples: list[float] = []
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
        p_a = u_a * i_a
        p_b = u_b * i_b
        p_tot = p_a + p_b
        if p_a < -1e-6 or p_b < -1e-6:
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

        if mode in ("A", "A+B"):
            if abs(i_a) > 1e-3 and u_a > 0:
                r_a_samples.append(u_a / i_a)
            if err_a is None:
                step_failures.append(f"{step_id}: отсутствует a_reference_w для активной ветви A")
            else:
                max_branch_err_w = max(max_branch_err_w, abs(err_a))
                if not _within_tol(err_a, ref_a):
                    step_failures.append(f"{step_id}: ошибка ветви A {err_a:+.4f} Вт превышает допуск")
        else:
            max_inactive_w = max(max_inactive_w, abs(p_a))
            if abs(p_a) > inactive_limit_w:
                step_failures.append(f"{step_id}: остаток неактивной ветви A {p_a:.4f} Вт > {inactive_limit_w} Вт")

        if mode in ("B", "A+B"):
            if abs(i_b) > 1e-3 and u_b > 0:
                r_b_samples.append(u_b / i_b)
            if err_b is None:
                step_failures.append(f"{step_id}: отсутствует b_reference_w для активной ветви B")
            else:
                max_branch_err_w = max(max_branch_err_w, abs(err_b))
                if not _within_tol(err_b, ref_b):
                    step_failures.append(f"{step_id}: ошибка ветви B {err_b:+.4f} Вт превышает допуск")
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

    headroom: dict[str, object] = {}
    if r_a_samples:
        ra = sum(r_a_samples) / len(r_a_samples)
        headroom["branch_a_ohm"] = round(ra, 3)
        headroom["branch_a_2604b"] = _max_2604b_power_w(ra)
    if r_b_samples:
        rb = sum(r_b_samples) / len(r_b_samples)
        headroom["branch_b_ohm"] = round(rb, 3)
        headroom["branch_b_2604b"] = _max_2604b_power_w(rb)
    if r_a_samples and r_b_samples:
        combined_max = (
            headroom["branch_a_2604b"]["max_single_branch_w"]
            + headroom["branch_b_2604b"]["max_single_branch_w"]
        )
        headroom["combined_2604b_max_w"] = round(combined_max, 3)
        headroom["reaches_target_peak_w"] = combined_max >= target_peak_power_w
        if not headroom["reaches_target_peak_w"]:
            failures.append(
                f"Запас Keithley 2604B по ветвям A+B ({combined_max:.2f} Вт) ниже "
                f"целевой пиковой мощности ({target_peak_power_w:.2f} Вт)"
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
    args = parser.parse_args(argv)
    report = evaluate_cryodaq_phase_b(
        args.csv_path,
        power_abs_tol_w=args.power_abs_tol_w,
        power_rel_tol=args.power_rel_tol,
        inactive_limit_w=args.inactive_limit_w,
        target_peak_power_w=args.target_peak_power_w,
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
