#!/usr/bin/env python3
"""Localize the A1 rehearsal start-window bias. Read-only; no estimator input,
no passport tuning, no new ODE. Prints numbers used in A1_PHASE_DIAGNOSTIC.md.

    python3 -B -m tools.contact_flow.a1_phase_diagnostic --run COOLROOT --journal J --windows W
"""
import bisect, json, math, re, statistics, subprocess, sys
from pathlib import Path

C = 5.0                      # fixture capacity J/K (a1.rs CAPACITY_J_PER_K[2])
WINDOWS = [(1.0, 7.0), (13.0, 25.0), (61.0, 73.0)]   # analyzer starts on an odd 2 s grid


def frames(p):
    q = subprocess.Popen(["zstd", "-dcq", "--", str(p)], stdout=subprocess.PIPE); r = []
    for line in q.stdout:
        d = json.loads(line)
        if d.get("kind") != "inputs": continue
        f = d["frame"]; T = {s.get("point"): s for s in f.get("temperatures", [])}
        P = {s.get("channel"): s for s in f.get("power", [])}
        t, a, b, s = T.get("tf", {}), P.get("a", {}), P.get("b", {}), f.get("a1_step_v1") or {}
        r.append(dict(seq=d["seq"], acc=d.get("accepted_ns"), sched=f.get("scheduled_ns"),
                      tf0=t.get("read_started_ns"), tf1=t.get("read_finished_ns"),
                      ua=a.get("voltage_v"), ia=a.get("current_a"), ub=b.get("voltage_v"), ib=b.get("current_a"),
                      dt=s.get("interval_ns"), eh=s.get("heater_energy_j"), age=s.get("held_tf_age_ns")))
    q.stdout.close(); assert q.wait() == 0
    return r


def lin(xs, ys, x):
    i = min(max(bisect.bisect_right(xs, x) - 1, 0), len(xs) - 2)
    return ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i])


def st(v): return {"n": len(v), "min": min(v), "median": statistics.median(v), "max": max(v)}


def main():
    g = sys.argv
    run, jp, wd = Path(g[g.index("--run") + 1]), Path(g[g.index("--journal") + 1]), Path(g[g.index("--windows") + 1])
    fr = frames(run / "run-01" / "raw.ndjson.zst")
    orc = json.loads((run / "truth.json").read_text())
    jr = json.loads(jp.read_text()); wins = json.loads((wd / "windows.json").read_text())
    ep = int(re.search(r"epoch_ns=(\d+)", jr["snapshot"]["clock"]).group(1))
    tf = [r for r in jr["records"] if r["channel"] == "Tf"]
    jx, jy = [r["t_s"] + ep / 1e9 for r in tf], [r["value"] for r in tf]     # journal -> oracle clock
    steps = [f for f in fr if f["dt"]]
    assert len(steps) == len(orc), (len(steps), len(orc))
    iv = [(t["begin_ns"] / 1e9, t["end_ns"] / 1e9, float(t["contact_w"]),
           float(sum(t["heater_energy_j"])), t["start_temperatures_k"][2], t["end_temperatures_k"][2])
          for t in orc]
    sm = [s["begin_ns"] / 1e9 for s in orc] + [iv[-1][1]]
    sv = [s["start_temperatures_k"][2] for s in orc] + [iv[-1][5]]

    def acc(a_, b_, per_s=False):
        s = 0.0
        for lo, hi, c, eh, _, _ in iv:
            ov = min(hi, b_) - max(lo, a_)
            if ov > 0: s += (eh / (hi - lo) if per_s else c) * ov
        return s

    idx = {f["seq"]: n for n, f in enumerate(fr)}
    lag, end_sched, begin_sched, back = [], [], [], []
    for i, f in enumerate(steps):
        src = min(fr, key=lambda h: abs(h["tf0"] - (orc[i]["end_ns"] - f["age"])))
        lag.append((orc[i]["end_ns"] - src["tf1"]) / 1e9); back.append(i - idx[src["seq"]])
        end_sched.append((orc[i]["end_ns"] - f["sched"]) / 1e9)
        if i: begin_sched.append((orc[i]["begin_ns"] - steps[i - 1]["sched"]) / 1e9)
    clo = [abs((x[3] - C * (x[5] - x[4])) - x[2] * (x[1] - x[0])) for x in iv]

    def rmse(d):
        e = [(lin(jx, jy, t), lin(sm, sv, t - d)) for t in jx if 1.5 <= t <= 30.0]
        return math.sqrt(sum((p - q) ** 2 for p, q in e) / len(e))
    dd = [k * 0.005 for k in range(161)]
    best = min(dd, key=rmse)
    rel = [(rec := (f["ua"] * f["ia"] + f["ub"] * f["ib"]) * f["dt"] / 1e9) / sum(f["eh"]) - 1
           for f in steps if f["eh"] and sum(f["eh"]) > 1e-3 and f["ua"] is not None]
    out = {"epoch_ns": ep, "clock": "oracle begin/end ns since run epoch == raw ns base; journal t_s = raw - epoch",
           "end_vs_step_scheduled_s": st(end_sched), "begin_vs_prev_scheduled_s": st(begin_sched), "state_end_minus_meas_finish_s": st(lag),
           "held_tf_age_s": st([f["age"] / 1e9 for f in steps]), "ticks_back": st(back),
           "interval_closure_J": {"max_abs": max(clo), "median_abs": statistics.median(clo)},
           "phase_scan": {"best_lag_s": best, "rmse_at_best": rmse(best), "rmse_at_0": rmse(0.0)},
           "ui_recon_vs_applied": {"n": len(rel), "median_rel": statistics.median(rel),
                                   "p10": statistics.quantiles(rel, n=10)[0],
                                   "p90": statistics.quantiles(rel, n=10)[-1]},
           "windows": []}
    for a_, b_ in WINDOWS:
        L = b_ - a_; ehp = acc(a_ + ep / 1e9, b_ + ep / 1e9, True)
        dS = lin(sm, sv, b_ + ep / 1e9) - lin(sm, sv, a_ + ep / 1e9)
        dSd = lin(sm, sv, b_ + ep / 1e9 - best) - lin(sm, sv, a_ + ep / 1e9 - best)
        dM = lin(jx, jy, b_ + ep / 1e9) - lin(jx, jy, a_ + ep / 1e9)
        row = next(w for w in wins if abs(w["a_s"] - a_) < 1e-9 and abs(w["L_s"] - L) < 1e-9)
        out["windows"].append({"a_b": [a_, b_], "qc_ref": acc(a_ + ep / 1e9, b_ + ep / 1e9) / L,
                               "qc_est": row["qc_W"], "err": row["qc_W"] - acc(a_ + ep / 1e9, b_ + ep / 1e9) / L,
                               "E_h_est": row["E_h_J"], "E_h_ref": ehp, "dE_h_W": (row["E_h_J"] - ehp) / L,
                               "dT_state": dS, "dT_meas": dM, "dT_state_lagcorrected": dSd,
                               "dH_W": -C * (dM - dS) / L, "err_after_lag_correction": row["qc_W"] - (
                                   ehp - C * dSd) / L,
                               "balance_ref_vs_integral": (ehp - C * dS) / L - acc(a_ + ep / 1e9, b_ + ep / 1e9) / L})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
