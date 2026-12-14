"""Offline-only first crossing diagnostics after all policies are frozen."""

import csv
from pathlib import Path

import numpy as np

from formal.adaptive_oed.physics import true_q2_curve_w
from formal.adaptive_oed.plant import _z_eq, make_benchmark_scenarios
from formal.adaptive_oed.pride import loads
from formal.adaptive_oed.pride_pair import CASES

SC = make_benchmark_scenarios()[0]
G = np.unique(np.r_[np.linspace(4.5, 21.0, 661), 23, 30, 35, 40, 80, 160, 250, 280])[
    ::-1
]


def sample(name, scale, dt):
    data = np.load(Path("out") / f"{name}-{scale}-{dt}.npz")
    a = data["states"]
    t, y, x, z, _screen, req, p, e = a[:, :8].T
    if not (
        y[-1] <= 4.5 and np.all(np.diff(t) > 0) and float(data["residual_w"]) <= 1e-6
    ):
        raise ValueError("Invalid trace or energy ledger")
    # First actual downward crossing; preserve the real bracket even after a reversal.
    i = np.searchsorted(-np.minimum.accumulate(y), -G)
    if not np.all((y[i] <= G) & (G < y[i - 1])):
        raise ValueError("Missing crossing")

    def hit(b):
        return b[i - 1] + (b[i] - b[i - 1]) * (G - y[i - 1]) / (y[i] - y[i - 1])

    cfg = CASES[name]

    def comp(u, v, w):
        ref = true_q2_curve_w(v, SC)
        if cfg is not None:
            ref = cfg.cooling(u, v, ref)
        gate = ref / (ref + 0.5)
        stage = ref - (0.018 * gate * (u - 50) if name == "legacy" else 0.0)
        extra = 0.25 * gate * (w - _z_eq(v)) if name in ("legacy", "memory") else 0.0
        return stage, extra, stage + extra

    for ti, yi, qi, bi in data["history"]:
        if not abs(comp(np.interp(ti, t, x), yi, np.interp(ti, t, z))[2] - qi) < 1e-8:
            raise ValueError("Trace does not match the recorded Q2")
    if cfg is not None:
        for xx, yy in zip(x, y):
            if 4.5 <= yy <= 21.5:
                loads(xx, yy)
    cols = np.array([comp(xx, yy, zz) for xx, yy, zz in zip(hit(x), G, hit(z))])
    return np.column_stack((hit(t), hit(x), cols, hit(e), p[i])), [
        name,
        scale,
        dt,
        len(t) - 1,
        np.count_nonzero(abs(req - p) > 1e-8),
        max(abs(req - p)),
        float(data["residual_w"]),
        hit(t)[-1],
        hit(e)[-1],
        hit(t)[-1] - hit(t)[G == 18][0],
        hit(t)[-1] - hit(t)[G == 10][0],
        np.max(np.diff(y)),
    ]


def compare(n, k, m, scale_b, dt=0.2):
    a = series[n, k, dt]
    b = series[m, scale_b, dt]
    d = b - a
    label = f"{n}{k}_{m}{scale_b}_{dt}"
    block = np.c_[G, a, b, d[:, 1], d[:, 2:5] * 1e3]
    fields = ["t_s", "T1_K", "base_W", "memory_W", "Q2_W", "E_J", "applied_W"]
    names = (
        ["T2_K"]
        + [s + c for s in ("A_", "B_") for c in fields]
        + ["delta_T1_K", "delta_base_mW", "delta_memory_mW", "delta_Q2_mW"]
    )
    np.savetxt(
        Path("tables") / (label + ".csv"),
        block,
        delimiter=",",
        header=",".join(names),
        fmt="%.11g",
        comments="",
    )
    mask = G <= 18
    j = np.argmax(abs(d[mask, 4]))
    print(
        label,
        "peak",
        round(1000 * d[mask, 4][j], 2),
        G[mask][j],
        "mW@18/15/10/6/4.5",
        np.round(1000 * d[np.isin(G, [18, 15, 10, 6, 4.5]), 4], 1),
        "delta t",
        round(d[-1, 0], 2),
    )


if __name__ == "__main__":
    Path("tables").mkdir(exist_ok=True)
    series = {}
    with open("tables/runs.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "case",
                "scale",
                "dt_s",
                "ticks",
                "limited",
                "max_abs_limit_W",
                "energy_residual_W",
                "t_4p5_s",
                "E_4p5_J",
                "t_18_to_4p5_s",
                "t_10_to_4p5_s",
                "max_dT2_K",
            ]
        )
        for p in sorted(Path("out").glob("*.npz")):
            n, k, dt = p.stem.split("-")
            key = n, int(k), float(dt)
            series[key], row = sample(*key)
            writer.writerow(row)
    expected = {(n, k, 0.2) for n in CASES if n != "redistribute" for k in (1, 2)}
    expected.add(("redistribute", 1, 0.2))
    for n in ("memory", "map"):
        expected.update({(n, 0, 0.2), (n, 1, 0.1), (n, 2, 0.1)})
    if set(series) != expected:
        raise ValueError("Expected the complete 33-run panel")
    for n, k, dt in series:
        if k == 1 and (n, 2, dt) in series:
            compare(n, 1, n, 2, dt)
        if k == 0:
            for i in [1, 2]:
                compare(n, 0, n, i)
    for k in (1, 2):
        compare("map", k, "split", k)
        compare("split", 3 - k, "map", k)
    for k in (0, 1, 2):
        compare("map", k, "redistribute", 1)
    compare("map", 0, "split", 1)
