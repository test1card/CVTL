"""Range-restricted positive-normal scalar-input host NumPy X86_V4 SVML log8_ha."""

import hashlib
import struct
import sys
from fractions import Fraction as F
from pathlib import Path

from certify_log import B, I, fma, log2hi, log2lo, log_bounds, u, val


def neg(x):
    return B(I(-x.i.b, -x.i.a), x.e)


def add(x, y):
    return fma(x, val(F(1)), y)


def mul(x, y):
    return fma(x, y, val(F(0)))


def host(numpy_binary):
    binary = numpy_binary.read_bytes()
    assert (
        hashlib.sha256(binary).hexdigest()
        == "1650f5b6a42b0022f9821b475725469237dbc77595f1d5c7ae7bbc0288002095"
    )
    sb = 0x883B40
    table = [
        list(map(F, struct.unpack_from("<8d", binary, sb + 64 * j))) for j in range(16)
    ]
    hi, lo = table[0] + table[1], table[2] + table[3]
    for row in table[4:]:
        assert row == [row[0]] * 8
    one, threshold, p9, p8, p7, p6, p5, p4, p3, p2, l2hi, l2lo = [
        r[0] for r in table[4:]
    ]
    assert one == 1 and threshold == F(3, 4)
    coeff = [0, 1, p2, p3, p4, p5, p6, p7, p8, p9]
    l2err = max(abs(l2hi + l2lo - L) for L in [log2lo, log2hi])
    # VGETMANT normalizes the positive finite input to [1,2), VGETEXP extracts k.
    # VRCP14 has relative error <2^-14; VRNDSCALE imm 0x58 is RN on the j/32 grid.
    # Since RN(0.5 ± 2^-14)>=.5 and RN(1 ± 2^-14)<=1 after rounding on that grid,
    # j belongs to [16,32]. Any allowed approximate reciprocal is covered.
    R = F(".032")
    assert 2 * (F(1, 2**14) + F(1, 64)) * (1 + u) < R
    assert F(1, 2**14) < F(1, 64)
    # A single vfmsub rounds y=m*r-1. Compare exact log(1+y) to computed-argument log.
    input_err = R * u / (1 - R)
    y = B(I(-R, R), F(0))
    s = mul(y, y)
    s2 = mul(s, s)
    # Approximation residual at the represented reduced argument, order-nine Taylor.
    residual = sum(
        abs(coeff[j] - F((-1) ** (j + 1), j)) * R**j for j in range(2, 10)
    ) + R**10 / (10 * (1 - R))
    # Preserve the actual order of all vfmadd and vmul instructions.
    A = fma(val(p9), y, val(p8))
    B1 = fma(val(p7), y, val(p6))
    C = fma(val(p5), y, val(p4))
    D = fma(val(p3), y, val(p2))
    H = fma(fma(A, s, B1), s2, fma(C, s, D))
    maximum = F(0)
    max_table = F(0)
    for j in range(16, 33):
        recip = F(j, 32)
        d = int(recip < threshold)
        word = struct.unpack(">Q", struct.pack(">d", float(recip)))[0]
        index = (word >> 48) & 15
        l, h = log_bounds(recip * (2**d))
        terr = max(abs(hi[index] + lo[index] + v) for v in [l, h])
        max_table = max(max_table, terr)
        for k in [-2, -1, 0]:
            e = k + d
            # The exact expression recombines top+remaining = e*(l2hi+l2lo)
            # +hi[index]+lo[index]+y+y²*H by cancelling (t-top).
            top = fma(val(l2hi), val(e), val(hi[index]))
            t = add(top, y)
            t_minus_top = add(t, neg(top))
            y_remainder = add(y, neg(t_minus_top))
            poly_rem = fma(H, s, y_remainder)
            bottom = fma(val(e), val(l2lo), val(lo[index]))
            result = add(t, add(poly_rem, bottom))
            maximum = max(
                maximum, result.e + terr + abs(e) * l2err + residual + input_err
            )
    print(
        "host table error",
        float(max_table),
        "reduced polynomial error",
        float(residual),
        "total abs host log error",
        float(maximum),
    )
    assert maximum < F("1.571e-15")
    return maximum


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU arithmetic checks without -O")
    host(Path(sys.argv[1]))
