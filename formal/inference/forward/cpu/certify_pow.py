"""Fixed-base pow exact reconstruction for /usr/lib/libm.so.6, RN-even native FMA."""

import ctypes as C
import hashlib
import struct
import subprocess
import sys
from fractions import Fraction as F
from math import factorial
from pathlib import Path

if not __debug__:
    raise RuntimeError("run the CPU arithmetic checks without -O")

jaxlib = Path(sys.argv[1])
with jaxlib.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == (
        "0dba51e9bc825b7f90b71610cdcc0ff8a04738a2fcfffd84d4463d41027097ef"
    )
symbols = subprocess.check_output(
    ["readelf", "-W", "--dyn-syms", str(jaxlib)], text=True
)
assert any(" UND pow@GLIBC_2.2.5 " in row for row in symbols.splitlines())

d = Path("/usr/lib/libm.so.6").read_bytes()
assert (
    hashlib.sha256(d).hexdigest()
    == "965106704753eefe8c31ae7da6daba3ead3d18c52b19b5fcc41178bcc4aa999d"
)


def word(p):
    return struct.unpack_from("<Q", d, p)[0]


def asreal(bits):
    return F(struct.unpack("<d", struct.pack("<Q", bits))[0])


def c(p):
    return asreal(word(p))


def bits(x):
    return struct.unpack("<Q", struct.pack("<d", float(x)))[0]


def rn(x):
    return F(float(x))  # Python Fraction implements integer RN-even


def fma(a, b, c):
    return rn(a * b + c)


def log_interval(v):
    z = (v - 1) / (v + 1)
    if not 0 <= z <= F(1, 3):
        raise ValueError(v)
    # sixty odd terms with positive tail.
    a = sum(2 * z ** (2 * j + 1) / (2 * j + 1) for j in range(60))
    return a, a + 2 * z**121 / (121 * (1 - z * z))


L, H = log_interval(F(2))


def log_native(b):
    bi = bits(b)
    tmp = bi - 0x3FE6955500000000
    k = tmp >> 52
    i = (tmp >> 45) & 127
    z = asreal(bi - ((tmp >> 52) << 52))
    tab = 0xE3B40 + (i + 2) * 32
    lnhi, lnlo, *a = [c(0xE3B40 + 8 * j) for j in range(9)]
    f = fma(k, lnhi, c(tab + 24))
    g = fma(k, lnlo, c(tab + 32))
    r = fma(z, c(tab + 8), -1)
    h = rn(f + r)
    l2 = rn(rn(f - h) + r)
    ar = rn(a[0] * r)
    ar2 = rn(ar * r)
    ar3 = rn(ar2 * r)
    l3 = fma(ar, r, -ar2)
    hi = rn(h + ar2)
    l4 = rn(rn(h - hi) + ar2)
    s1 = fma(a[2], r, a[1])
    s2 = fma(a[4], r, a[3])
    s3 = fma(a[6], r, a[5])
    poly = fma(ar2, fma(ar2, s3, s2), s1)
    lo = fma(ar3, poly, rn(rn(rn(g + l2) + l3) + l4))
    hi_out = rn(hi + lo)
    tail = rn(rn(hi - hi_out) + lo)
    return hi_out, tail, k, i


U = F(1, 2**53)
log_error = F("1e-24")
seed = F(float(8.408090062941117 / 7.763350038776477))
for b in (F(10), seed):
    h, t, k, i = log_native(b)
    e = 0 if b < 2 else 3
    a, z = log_interval(b / F(2) ** e)
    delta = max(abs(h + t - (a + e * L)), abs(h + t - (z + e * H)))
    assert delta < log_error
    assert 5 * abs(h) * (1 + U) < 12 and abs(t) < F(2) ** -51
    print(float(b), k, i, float(h).hex(), float(t).hex(), float(delta))
# Enclose exp-table scale and tail by checking every residue against exp(j ln2/128).
# Choose dyadic ln2 endpoints to keep exponentiation inexpensive.
D = 2**90
L = F(L * D // 1, D)
H = F(-(-H * D // 1), D)
N = 128


def exp_lo(x):
    return sum(x**j / factorial(j) for j in range(25))


def exp_hi(x):
    return exp_lo(x) + x**25 / factorial(25) / (1 - x / 26)


table_error = F(0)
tailmax = F(0)
for j in range(N):
    tp = 0xE1940 + 0xB0 + 16 * j
    tail = c(tp)
    scale = asreal((word(tp + 8) + (j << 45)) % (1 << 64))
    lo = exp_lo(j * L / N)
    hi = exp_hi(j * H / N)
    table_error = max(
        table_error, abs(scale * (1 + tail) - lo), abs(scale * (1 + tail) - hi)
    )
    tailmax = max(tailmax, abs(tail))
assert table_error < F("1e-25") and tailmax < U
# Precisely bound log interpretation and rounded product, for absolute y<=5.
# For exponents below 2^-65 separate branch below avoids RN underflow issues.
u = U
X = F(12)
# ehi=RN(y*h); elo=RN(y*t+RN(y*h-ehi)).
prod_res = u * X
etmax = 5 * F(2) ** -51 + prod_res * (1 + u)
prod_error = 5 * log_error + u * prod_res + u * etmax
inv, neg_hi, neg_lo, C2, C3, C4, C5, shift = [c(0xE1940 + 8 * j) for j in range(8)]
assert shift == F(3) * 2**51
dist = F(1, 2)  # single FMA into 1.5*2^52 rounds to an integer, ties even
assert X * inv + dist < 2300
nmax = 2300
rr = dist * H / N + X * max(abs(inv * L / N - 1), abs(inv * H / N - 1))
first = rr + nmax * max(abs(L / N + neg_hi), abs(H / N + neg_hi))
red = u * first + nmax * max(abs(L / N + neg_hi + neg_lo), abs(H / N + neg_hi + neg_lo))
red += u * (rr + red)
red += u * (rr + red + etmax * (1 + u))
R = F(".00271")
assert rr + red + etmax * (1 + u) < R


# Native polynomial evaluation: r2, FMA(C3,r,C2), tail+r, FMA(C5,r,C4),
# FMA(r2,a,tail+r), r4 and FMA(r4,b,previous). Absolute rounding envelopes.
def node(ma, ea, mb, eb, mc=0, ec=0):
    m = ma * mb + mc
    e = ea * mb + ma * eb + ea * eb + ec
    return m, e + u * (m + e) + F(2) ** -1074


s, se = node(R, 0, R, 0)
t, te = node(s, se, s, se)
a, ae = node(R, 0, abs(C3), 0, abs(C2))
b, be = node(R, 0, abs(C5), 0, abs(C4))
w, we = node(s, se, a, ae, R + tailmax, u * (R + tailmax))
p, pe = node(t, te, b, be, w, we)
poly = sum(
    abs(co - F(1, factorial(i))) * R**i for i, co in enumerate([C2, C3, C4, C5], 2)
)
poly += R**6 / factorial(6) / (1 - R / 7)
# Error relative to table scale. The implementation omits tail*(exp(r)-1).
pre = pe + poly + tailmax * R / (1 - R)
# normalized by ideal output scale >= (1-tailmax)*(1-R) allowing table error.
local = pre / ((1 - tailmax) * (1 - R) - table_error) + table_error / (1 - R)
# relative change induced by the log-product and reduction perturbations.
dz = prod_error + red
uniform = (1 + u) * (1 + local) / (1 - dz) - 1
print(
    "table, polynomial, rounding, input logproduct, reduction, relative error (u):",
    *map(float, [table_error, poly, pe, prod_error, red, uniform / u]),
)
assert uniform < 2 * u
# Exponent reconstruction via bit shifts, including negative k.
for k in range(-nmax, nmax + 1):
    j = k % 128
    hp = 0xE1940 + 0xB8 + 16 * j
    scale = asreal((word(hp) + (k << 45)) % (1 << 64))
    s0 = asreal((word(hp) + (j << 45)) % (1 << 64))
    assert scale == s0 * F(2) ** (k // 128)
# For tiny |y|<2^-65, special return RN(1 +/- y) = 1 (zero included).
# Otherwise if |ehi|<2^-54, special return RN(1+ehi) = 1.
# Use the fixed relative accuracy of the positive log high part.
for base in [F(10), seed]:
    h, tail, _, _ = log_native(base)
    assert h > 0 and (abs(tail) + log_error) / h < 2 * u
# Then |y ln b|<2^-54*(1+2u)/(1-u), for any non-tiny normal product.
tinyz = F(2) ** -54 * (1 + 2 * u) / (1 - u)
assert max(F(3) * F(2) ** -65, tinyz) / (1 - tinyz) < u
assert c(0xB0D00) == 1 and c(0xB0D08) > F(10) ** 100
# Recheck dynamic versioned wrapper and its exact pointer in this loaded libm.
lib = C.CDLL("/usr/lib/libm.so.6")
dl = C.CDLL(None).dlvsym
dl.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p]
dl.restype = C.c_void_p
wrapper = dl(lib._handle, b"pow", b"GLIBC_2.2.5")
finite = dl(lib._handle, b"__pow_finite", b"GLIBC_2.15")
assert wrapper and finite
baseaddr = wrapper - 0x16890
assert (
    finite - baseaddr == 0x934D0
    and C.c_void_p.from_address(baseaddr + 0x135F48).value == finite
)
powlib = C.CFUNCTYPE(C.c_double, C.c_double, C.c_double)(wrapper)


def simulated(base, y):
    if abs(y) < F(2) ** -65:
        return F(1)
    h, t, *_ = log_native(base)
    eh = rn(y * h)
    if abs(eh) < F(2) ** -54:
        return F(1)
    et = fma(y, t, fma(y, h, -eh))
    ki = fma(eh, inv, shift)
    k = int(ki - shift)
    r = rn(fma(k, neg_lo, fma(k, neg_hi, eh)) + et)
    j = k % 128
    tp = 0xE1940 + 0xB0 + 16 * j
    scale = asreal((word(tp + 8) + (k << 45)) % (1 << 64))
    sq = rn(r * r)
    tmp = fma(rn(sq * sq), fma(r, C5, C4), fma(sq, fma(r, C3, C2), rn(c(tp) + r)))
    return fma(scale, tmp, scale)


exponents = [F(i, 32) for i in range(-160, 161)]
exponents += [sgn * F(2) ** k for sgn in [-1, 1] for k in range(-71, -49)]
for b in (F(10), seed):
    for y in exponents:
        assert simulated(b, y) == F(powlib(float(b), float(y))), (b, y)
print(
    "Host GOT resolves to 0x934d0. Wrapper probes match exact trace", 2 * len(exponents)
)
