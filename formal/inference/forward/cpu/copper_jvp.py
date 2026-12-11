"""Uniform rounding transport through JAX's copper GL8 JVP, including decoder displacement."""

import itertools
from fractions import Fraction as F
from math import isqrt

from formal.inference.forward.cpu.certify_log import B, I, log10hi, log10lo, u
from formal.inference.forward.material import bounds, catalog_rows


def pt(x):
    return I(F(x), F(x))


def exact(x):
    return B(pt(x), F(0))


def up(x):
    L = 2**95
    return -F((-x * L) // 1, L)


def interval(lo, hi):
    return I(-up(-lo), up(hi))


def rounded(i, e):
    return B(interval(i.a, i.b), up(e + (i.norm() + e) * u + F(2) ** -900))


def plus(a, b):
    return rounded(a.i + b.i, a.e + b.e)


def neg(a):
    return B(I(-a.i.b, -a.i.a), a.e)


def minus(a, b):
    return plus(a, neg(b))


def mul(a, b):
    return rounded(a.i * b.i, a.e * b.i.norm() + b.e * a.i.norm() + a.e * b.e)


def div(a, b):
    v = a.i / b.i
    assert b.i.a > b.e
    return rounded(v, (a.e + v.norm() * b.e) / (b.i.a - b.e))


def root(a):
    s = 2**70
    lo = F(isqrt(a.i.a * s * s // 1), s)
    hi = F(1 + isqrt(a.i.b * s * s // 1), s)
    # Both true and perturbed sqrt exceed 2.8 on these cells.
    assert a.i.a - a.e > F("2.8") ** 2
    return rounded(I(lo, hi), a.e / F("5.6"))


def enc(x):
    return B(pt(x), abs(F(float(x)) - x))


def term(row, t, dt, rt, drt):
    a, c, e, g, i = row
    n = plus(
        plus(plus(plus(a, mul(c, rt)), mul(e, t)), mul(mul(g, t), rt)),
        mul(mul(i, t), t),
    )
    dn = plus(
        plus(
            plus(mul(c, drt), mul(e, dt)),
            plus(mul(mul(g, dt), rt), mul(mul(g, t), drt)),
        ),
        plus(mul(mul(i, dt), t), mul(mul(i, t), dt)),
    )
    return n, dn


def material(t, dt, row):
    a, b, c, d, e, f, g, h, i = row
    rt = root(t)
    ds = mul(dt, div(exact(".5"), rt))
    n, dn = term([a, c, e, g, i], t, dt, rt, ds)
    den, dd = term([exact(1), b, d, f, h], t, dt, rt, ds)
    z = div(n, den)
    dz = div(minus(dn, mul(z, dd)), den)
    # Source JVP of 10**z is (ln(10)*pow(10,z))*dz; argument and primitive errors separate.
    kmax = F(1320)
    lt = F("2.303") * z.e
    err = kmax * (lt + 2 * u) / (1 - lt)
    k = B(I(F(1000), kmax), up(err))
    ln = B(interval(log10lo, log10hi), F("2e-15"))
    dk = mul(dz, mul(ln, k))
    assert z.i.a > F("3.001")  # proves ideal k > 1000 on every sample box
    return k, dk


def copper_jvp_bound(cfg):
    weights = list(map(F, cfg["gl8_weights"]))
    nodes = list(map(F, cfg["gl8_nodes"]))
    fracs = list(map(F, cfg["conductivity_panels"]))
    assert fracs == [F(i, 4) for i in range(5)] and len(nodes) == len(weights) == 8
    assert all(0 < x < 1 for x in nodes) and min(weights) > 0
    T = I(F("7.95"), F("8.2"))
    terr = F("2.48e-14")
    E = B(T, terr)
    edgebias = F("2e-14") + (T.b + terr) / (T.a - terr) * terr
    edge = B(T, edgebias)
    # geometric width <= max(E)/4 * log(b/a) <= max(E)/(4 min(E)) * |b-a|
    width = T.b * (T.b - T.a) / (4 * T.a)
    hi_err = {}
    row = list(map(enc, catalog_rows()["k"]))
    assert bounds().conductivity.norm() < 1320

    def store(name, value):
        hi_err[name] = max(hi_err.get(name, 0), value)

    pmin = F(".383397")
    cp_err = F("8.881e-15") + F(".195555") * terr
    # True dT/dH=1/(mass cp). Normalize all tangents by this true scalar.
    g8 = 8 * u / (1 - 8 * u)
    dt_relative = cp_err / (pmin - cp_err) * (1 + g8) + g8
    assert max(abs(F(float("2.3025850929940459")) - x) for x in (log10lo, log10hi)) < F(
        "2e-15"
    )
    for direction in [0, 1]:
        zero = exact(0)
        one = B(pt(1), dt_relative)
        da, db = (one, zero) if direction == 0 else (zero, one)
        la, lb = div(da, E), div(db, E)
        de = [mul(edge, plus(lb, mul(minus(la, lb), exact(f)))) for f in fracs]
        # Independent expression intervals may overstate ranges (not errors). Tighten
        # only ideal edge derivatives by analytic f*edge/a or (1-f)*edge/b.
        alpha = fracs if direction == 0 else [1 - f for f in fracs]
        de = [B(I(f * T.a / T.b, f * T.b / T.a), v.e) for v, f in zip(de, alpha)]
        kw = minus(edge, edge)
        kw = B(I(-width, width), kw.e)
        # Every exact GL temperature is a convex interpolation of the exact edges.
        # Uniform node perturbation and derivative error for all eight stored abscissae.
        s_err = max(plus(edge, mul(kw, exact(x))).e for x in nodes)
        tdot_err = F(0)
        for left, right in itertools.pairwise(de):
            dw = minus(right, left)
            store("edge_tangent", max(left.e, right.e))
            store("width_tangent", dw.e)
            tdot_err = max(
                tdot_err, max(plus(left, mul(dw, exact(x))).e for x in nodes)
            )
        store("node_T", s_err)
        store("node_tangent", tdot_err)
        # sign and support independent of direction and all recovered ideal Tdot bounded by max(E)/min(E)
        tdot = B(I(F(0), T.b / T.a), tdot_err)
        ke = der = ke_mag = der_mag = F(0)
        for j in range(795, 820):
            t = B(I(F(j, 100), F(j + 1, 100)), s_err)
            k, dk = material(t, tdot, row)
            ke, der = max(ke, k.e), max(der, dk.e)
            ke_mag, der_mag = max(ke_mag, k.i.norm()), max(der_mag, dk.i.norm())
        store("k_sample", ke)
        store("k_sample_tangent", der)
        # Positive quadrature weights: arbitrary reduction order, each path at most 8 rounds.
        g8 = 8 * u / (1 - 8 * u)
        sumw = sum(weights)
        K = B(I(F(0), sumw * ke_mag), sumw * (ke + g8 * (ke_mag + ke)) + F(2) ** -900)
        dK = B(
            I(-sumw * der_mag, sumw * der_mag),
            sumw * (der + g8 * (der_mag + der)) + F(2) ** -900,
        )
        entries = [
            plus(mul(minus(right, left), K), mul(kw, dK))
            for left, right in itertools.pairwise(de)
        ]
        g4 = 4 * u / (1 - 4 * u)
        out = sum(v.e + g4 * (v.e + v.i.norm()) for v in entries) + F(2) ** -900
        store("flux_tangent_normalized", out)
    assert hi_err["flux_tangent_normalized"] < F("1e-7")
    m = [F(".12"), F(".70"), F(".15")]
    # Additional operation for decimal geometry, k_scale=1 and final multiplication.
    err = hi_err["flux_tangent_normalized"] + F(1500) * 8 * u
    net = max(
        2 * (g * err) / (mass * pmin)
        for g, mass in zip([F(".010"), F(".055"), F(".045")], m)
    )
    assert net < F("1e-7")
    return net
