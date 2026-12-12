"""Check the scalar exp and boundary log1p used by the pinned FORM-07 CPU graph."""

import argparse
import hashlib
import math
import re
import struct
import subprocess
import tempfile
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

BOUNDARY_KERNELS = (
    "multiply_add_fusion",
    "exponential_log-plus-one_fusion",
    "exponential_log-plus-one_fusion.1",
)


def fingerprint(definitions, root, stop):
    """Hash the normalized dependency expression, replacing one input by INPUT."""

    @lru_cache(None)
    def visit(name):
        if name == stop:
            return "INPUT"
        expression = re.sub(
            r"%[\w.]+", lambda match: visit(match[0]), definitions[name]
        )
        return sha256(expression.encode()).hexdigest()

    return visit(root)


def check(directory):
    solved = sorted(directory.glob("*.jit_solve.cpu_after_optimizations.txt"))
    assert len(solved) == 2
    prefix = solved[0].name.removesuffix(".cpu_after_optimizations.txt")

    def object_path(name):
        return directory / f"{prefix}.obj-file.{name}_kernel_module.o"

    def llvm_path(name):
        return directory / f"{prefix}.{name}_kernel_module.ir-with-opt.ll"

    src = object_path("exponential_bitcast_fusion.1")
    assert (
        hashlib.sha256(src.read_bytes()).hexdigest()
        == "8add39ca63e2549fca16c17ef1520e873b63a3d538495ca8f193c67e44a19395"
    )
    with tempfile.TemporaryDirectory() as d:
        table = Path(d) / "data"
        subprocess.run(
            [
                "objcopy",
                "--dump-section",
                f".lrodata.cst8={table}",
                str(src),
                str(Path(d) / "copy"),
            ],
            check=True,
        )
        coeff = list(map(F, struct.unpack("<14d", table.read_bytes()[:112])))
    _, xmax, xmin, invln2, half, l1, l2, p2, p1, p0, q3, q2, q1, q0 = coeff
    u = F(1, 2**53)
    tiny = F(1, 2**1074)

    def rnd(m):
        return u * m + tiny

    # ln(2) via atanh(1/3) with geometric majorant
    L = sum(2 * F(1, 3) ** (2 * k + 1) / (2 * k + 1) for k in range(50))
    H = L + 2 * F(1, 3) ** 101 / (101 * (1 - F(1, 9)))
    X = 130
    assert xmin < -X and xmax > X
    # n=floor(RN(x*invln2+1/2)); for |x|<=130.
    assert half == F(1, 2) and X * invln2 + half + rnd(X * invln2 + half) < 189
    nmax = 189
    dist = half + rnd(X * invln2 + half)
    r0 = dist * H + X * max(abs(1 - invln2 * H), abs(1 - invln2 * L))
    first = r0 + nmax * max(abs(L + l1), abs(H + l1))
    red_error = rnd(first) + nmax * max(abs(L + l1 + l2), abs(H + l1 + l2))
    red_error += rnd(r0 + red_error)
    R = F(".35")
    assert r0 + red_error < R
    # At exact reduced input, check error of (Q+P)/(Q-P) by a coefficientwise
    # residual against degree-18 Taylor expansion. P=r*(p0+p1*r²+p2*r⁴).
    P = [0, p0, 0, p1, 0, p2, 0]
    Q = [q0, 0, q1, 0, q2, 0, q3]
    A = [q + p for q, p in zip(Q, P)]
    D = [q - p for q, p in zip(Q, P)]
    assert min(coeff[7:]) > 0 and p0 == 1 and q0 == 2
    s = R * R
    pm = R * (p0 + s * (p1 + s * p2))
    qm = q0 + s * (q1 + s * (q2 + s * q3))
    dmin = q0 - pm

    def conv(k):
        return sum(
            D[j] / math.factorial(k - j) for j in range(len(D)) if 0 <= k - j <= 18
        )

    poly = sum(abs((A[k] if k < len(A) else 0) - conv(k)) * R**k for k in range(25))
    tail = R**19 / math.factorial(19) / (1 - R / 20)
    approx = (poly + (qm + pm) * tail) / dmin

    # All tracked pairs are exact magnitude and absolute error relative to exact
    # expression on the already-rounded reduced input. Each FMA rounds just once.
    def addmul(a, b, c):
        ma, ea = a
        mb, eb = b
        mc, ec = c
        m = ma * mb + mc
        e = ma * eb + mb * ea + ea * eb + ec
        return m, e + rnd(m + e)

    def c(x):
        return x, F(0)

    rr = c(R)
    ss = addmul(rr, rr, c(0))
    p = addmul(rr, addmul(ss, addmul(ss, c(p2), c(p1)), c(p0)), c(0))
    q = addmul(ss, addmul(ss, addmul(ss, c(q3), c(q2)), c(q1)), c(q0))
    assert p[0] == pm and q[0] == qm
    ed = q[1] + p[1] + rnd(qm + pm + q[1] + p[1])
    v = pm / dmin
    ev = (p[1] + v * ed) / (dmin - ed)
    ev += rnd(v + ev)
    _, eval_error = addmul(c(q0), (v, ev), c(p0))
    # exp on [-.35,.35] <= 1/(1-.35); ideal exp >= 1-.35.
    rel = (approx + eval_error + red_error / (1 - R)) / (1 - R)
    print(
        "red approx eval relative",
        *[float(t) for t in (red_error, approx, eval_error, rel)],
    )
    assert rel < F("2e-15")
    # Remaining instruction sequence multiplies by normal powers of two.
    # For |n|<=189, q=floor(n/4), three exponents q and one n-3q.
    # Verify integer exponent field insertion on every admitted n.
    for n in range(-nmax, nmax + 1):
        k = n // 4
        for encoded, desired in [(k, k), (n + 4093 * k, n - 3 * k)]:
            bits = ((encoded << 52) + (1023 << 52)) % (1 << 64)
            assert F(struct.unpack("<d", struct.pack("<Q", bits))[0]) == F(2) ** desired
    # The contact quadrature's five panels each have eight unrolled scalar lanes.
    # Link the reviewed scalar lane's exact disassembly and data to this certificate.
    contact = object_path("select_exponential_fusion")
    dis = subprocess.check_output(
        ["objdump", "-dr", "--no-show-raw-insn", str(contact)], text=True
    )
    ins = [
        m[1]
        for l in dis.splitlines()
        if (m := re.match(r"^\s*[0-9a-f]+:\s+([^\s].*)$", l))
    ]
    lanes = []
    for i, op in enumerate(ins):
        if op == "vminsd %xmm23,%xmm8,%xmm24":
            end = ins.index("vmovsd %xmm22,%xmm24,%xmm24{%k1}", i)
            lanes.append(ins[i : end + 1])
            assert ins[i - 1] == "vmovapd %xmm15,%xmm27"
            assert "vmovapd %xmm11,%xmm25" in ins[i - 12 : i]
    assert len(lanes) == 8 and all(lane == lanes[0] for lane in lanes)
    with tempfile.TemporaryDirectory() as d:
        table = Path(d) / "data"
        subprocess.run(
            [
                "objcopy",
                "--dump-section",
                f".lrodata.cst8={table}",
                str(contact),
                str(Path(d) / "copy"),
            ],
            check=True,
        )
        words = struct.unpack("<18d", table.read_bytes())
    assert list(map(F, words[4:17])) == [
        xmax,
        xmin,
        half,
        invln2,
        -l1,
        -l2,
        p1,
        p2,
        p0,
        q2,
        q3,
        q1,
        q0,
    ]
    assert words[-1] == math.inf
    contact_hash = hashlib.sha256(contact.read_bytes()).hexdigest()
    assert (
        contact_hash
        == "38f7f0658f1c979eb11b33e1d72ec03320967eb118f57aa31bb263107cfd2797"
    )
    print("contact object", contact_hash, "equivalent unrolled exp lanes", len(lanes))
    assert rel < F("9e-16")

    # The upper and lower contact tails use the same scalar exp after their
    # different spline calls. They must stay finite even on zero-width tails.
    tails = []
    for name in ("exponential_bitcast_fusion", "exponential_bitcast_fusion.1"):
        definitions = dict(
            re.findall(
                r"^  (%[^ ]+) = (.*)$", llvm_path(name).read_text(), re.MULTILINE
            )
        )
        argument = re.search(
            r"fcmp olt double (%[^,]+),", definitions["%is_below_exp_lo_mask.i"]
        )[1]
        tails.append(
            fingerprint(definitions, "%final_result_with_overflow.i", argument)
        )
    assert tails[0] == tails[1]

    ir = llvm_path("add_exponential_fusion").read_bytes()
    assert (
        sha256(ir).hexdigest()
        == "7762ccd9951f4f59ce2d7c57954e2d2bd4eee6f9660d8a2522fdd7d444b32cd2"
    )
    obj = object_path("add_exponential_fusion")
    assert (
        sha256(obj.read_bytes()).hexdigest()
        == "14d6068259af336c648a16c5591d853d234ab11b2c2883f3fff0486101ae4d1b"
    )
    defs = dict(re.findall(r"^  (%[^ ]+) = (.*)$", ir.decode(), re.MULTILINE))
    outs = [k for k in defs if k.startswith("%final_result_with_overflow")]
    inputs = [
        defs[k].split("double ")[1].split(",")[0]
        for k in defs
        if k.startswith("%is_below_exp_lo_mask")
    ]
    assert len(outs) == len(inputs) == 5
    assert len({fingerprint(defs, k, x) for k, x in zip(outs, inputs)}) == 1
    with tempfile.TemporaryDirectory() as d:
        table = Path(d) / "data"
        subprocess.run(
            [
                "objcopy",
                "--dump-section",
                f".lrodata.cst8={table}",
                str(obj),
                str(Path(d) / "copy"),
            ],
            check=True,
        )
        words = struct.unpack("<14d", table.read_bytes())
    assert list(map(F, words[:-1])) == [
        xmax,
        xmin,
        half,
        invln2,
        -l1,
        -l2,
        p1,
        p2,
        p0,
        q2,
        q3,
        q1,
        q0,
    ]
    assert words[-1] == math.inf
    # Validate exact scalar op counts after lowering for the reviewed 5 lanes.
    asm = subprocess.check_output(
        ["objdump", "-d", "--no-show-raw-insn", str(obj)], text=True
    )
    ops = re.findall(r"^\s*[a-f0-9]+:\s+(\w+)", asm, re.MULTILINE)
    for op, n in {
        "vrndscalesd": 5,
        "vfnmadd231sd": 10,
        "vdivsd": 5,
        "vcvttsd2si": 5,
        "vmulsd": 30,
    }.items():
        assert ops.count(op) == n, (op, ops.count(op))
    assert not any(
        op.endswith("pd") and op.startswith(("vfm", "vmul", "vdiv")) for op in ops
    )
    print("Verified all five scalar exp graphs, two geometry rows")

    ref = defs
    ideal = fingerprint(ref, "%42", "%27")  # exponent reconstruction after clamp
    roots = []
    for name in BOUNDARY_KERNELS:
        irpath = llvm_path(name)
        objpath = object_path(name)
        defs = dict(
            re.findall(r"^  (%[^ ]+) = (.*)$", irpath.read_text(), re.MULTILINE)
        )
        arg = defs["%result_with_underflow.i"].split("double ")[-1]
        clamped = next(
            k
            for k, v in defs.items()
            if v.startswith("call double @llvm.maximum.f64") and "C086232BDD7ABCD2" in v
        )
        assert fingerprint(defs, arg, clamped) == ideal
        root = next(k for k, v in defs.items() if "@llvm.copysign.v2f64" in v)
        roots.append(fingerprint(defs, root, "%result_with_underflow.i"))
        print(name, sha256(objpath.read_bytes()).hexdigest(), roots[-1])
    assert len(set(roots)) == 1
    assert (
        roots[0] == "afbb77ea4c3cbe709308f171f5bb209ae68b83b13c69ba58f509b8047371308b"
    )
    # Input E=exp(-x) on 118<=x<=130. Under even loose factor-2 error,
    # 2^-200 < E < 2^-160. Bounds follow from ln(2) enclosure.
    assert 130 < 199 * L and 161 * H < 118
    # At these magnitudes RN(1+E) is exactly 1. Its decoded mantissa is 1,
    # the exponent mixer gives zero and the optimized branch selects E.
    one = 0x3FF0000000000000
    encoded = ((one & -4503599627370496) >> 11) | 4656722014701092864
    assert struct.unpack("<d", struct.pack("<Q", encoded))[0] == 3071
    assert (one & 4503599627370495) | one == one

    # Every Horner FMA before the division has form fma(E or E²,A,B).
    # With |A|<4, |B| between 2^-10 and 4, even 4*E is below quarter
    # an ulp of B. Hence each nonzero constant addend B is returned exactly.
    def parsehex(t):
        return F(struct.unpack(">d", bytes.fromhex(t))[0])

    sub = llvm_path("exponential_log-plus-one_fusion").read_text()
    coefflines = [
        l
        for l in sub.splitlines()
        if "@llvm.fma.v2f64" in l and "double poison" in l and "%135 =" not in l
    ]
    nums = [
        parsehex(x)
        for l in coefflines
        for x in re.findall(r"double f0x([A-F0-9]{16}), double poison", l)
    ]
    assert nums and all(F(2) ** -10 < abs(x) < 4 for x in nums)
    assert F(4) * F(2) ** -160 < F(2) ** (-10 - 54)
    # The final numerator and denominator return their respective binary constants.
    # Their ratio has magnitude strictly below one, including division rounding.
    num = parsehex("BFD147AE147AE146")
    den = F(float(".54"))
    assert abs(num / den) + rnd(1) < 1
    # RN(E²) <= (1+u)E² on this normal range, so RN(E+RN(E²)*ratio)==E.
    assert (1 + u) * F(2) ** -160 < F(2) ** -54
    print("Three RHS log1p native lowering graphs: on 2^-200<E<2^-160, output equals E")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU graph checks without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump_directory", type=Path)
    check(parser.parse_args().dump_directory)
