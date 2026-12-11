"""Cross-check all plain log expansion lanes in the object-matched FORM-07 LLVM dumps."""

import collections
import hashlib
import re
import sys
from functools import lru_cache
from pathlib import Path

from certify_log import L2, D, F, N, binary

typ = r"(?:<\d+ x (?:double|i\d+)>|double|i\d+)"


def split(s):
    cur = ""
    depth = 0
    out = []
    for c in s + ",":
        if c == "," and depth == 0:
            out.append(cur.strip())
            cur = ""
            continue
        cur += c
        depth += (c in "(<") - (c in ")>")
    return out


def w(s):
    m = re.match(r"<(\d+) x ", s)
    return int(m[1]) if m else 1


def strip(s):
    return re.sub("^" + typ + r"\s+", "", s).strip()


def readlit(s, lane):
    if s.startswith("splat ("):
        return readlit(strip(s[7:-1]), 0)
    if s.startswith("<"):
        return readlit(strip(split(s[1:-1])[lane]), 0)
    if s == "zeroinitializer":
        return 0
    if s in ["+qnan", "+inf", "poison", "undef"]:
        return s
    if s.startswith("f0x"):
        return binary(s[3:])
    if "." in s:
        return F(float(s))
    return int(s)


def graph(code):
    defs = dict(re.findall(r"^  (%[^ ]+) = (.*)$", code, re.MULTILINE))

    @lru_cache(None)
    def parse(key, lane):
        line = defs[key]
        op, _, body = line.partition(" ")
        if "@llvm.fma." in line or "@llvm.fabs." in line:
            m = re.search(r"@llvm\.(fma|fabs)\.[^(]*\((.*)\)", line)
            return m[1], tuple(token(v, lane) for v in split(m[2]))
        if op == "extractelement":
            a, b = split(body)
            return "alias", (token(a, int(strip(b))),)
        if op == "insertelement":
            a, b, c = split(body)
            return "alias", (
                (token(b, 0) if int(strip(c)) == lane else token(a, lane)),
            )
        if op == "shufflevector":
            a, b, ix = split(body)
            i = readlit(strip(ix), lane)
            n = w(a)
            if not isinstance(i, int):
                return "literal", (i,)
            return "alias", (token(a if i < n else b, i % n),)
        if op == "bitcast":
            orig, dest = body.split(" to ")
            assert w(orig) == w(dest), (key, line)
            return ("bits" if dest.endswith("64>") or dest == "i64" else "float"), (
                token(orig, lane),
            )
        if op in [
            "fcmp",
            "icmp",
            "select",
            "fadd",
            "fmul",
            "fdiv",
            "and",
            "or",
            "ashr",
            "lshr",
        ]:
            cut = re.search(typ + r"\s+", body)
            op += (
                (" " + body[: cut.start()].strip().split()[-1])
                if op in ["fcmp", "icmp"]
                else ""
            )
            return op, tuple(token(v, lane) for v in split(body[cut.start() :]))
        return "raw", (key, lane)

    def token(s, lane):
        s = strip(s)
        if s.startswith("%"):
            return (s, lane)
        return readlit(s, lane)

    def get(x, stop):
        if not isinstance(x, tuple):
            return x
        if x in stop:
            return stop[x]
        op, children = parse(*x)
        if op in ["raw", "literal"]:
            return (op, *children)
        if op == "alias":
            return get(children[0], stop)
        return (op, *(get(child, stop) for child in children))

    def visit(x, fn):
        if not isinstance(x, tuple):
            return set()
        op, args = parse(*x)
        if fn(x, op, args):
            return {x}
        if op in ["raw", "literal"]:
            return set()
        return set().union(*(visit(arg, fn) for arg in args))

    return defs, get, visit, parse


def pgraph(cs):
    def acc(p):
        r = p[-1]
        for c in reversed(p[:-1]):
            r = ("fma", ("fmul", "Y", "Y"), r, c)
        return r

    return ("fma", "Y", acc(cs[1::2]), acc(cs[::2]))


expected = ("fma", ("fmul", "Y", "Y"), ("fdiv", pgraph(N), pgraph(D)), "Y")


def run(directory):
    totals = collections.Counter()
    prefixes = sorted(
        p.name.removesuffix(".cpu_after_optimizations.txt")
        for p in directory.glob("*.jit_solve.cpu_after_optimizations.txt")
    )
    assert len(prefixes) == 2
    for prefix in prefixes:
        objects = sorted(directory.glob(f"{prefix}.obj-file.*.o"))
        assert len(objects) == 210
        digest = hashlib.sha256(
            "".join(
                hashlib.sha256(p.read_bytes()).hexdigest() + "\n" for p in objects
            ).encode()
        ).hexdigest()
        assert (
            digest == "a1e776a51aba175ca5beff1c05277c9d94c01bc74dc2c17d6069b28c70168d7a"
        )
    prefix = prefixes[0]
    before = list(directory.glob(f"{prefix}.*.ir-no-opt.ll"))
    after = sorted(directory.glob(f"{prefix}.*.ir-with-opt.ll"))
    assert len(before) == len(after) == len(objects)
    plain_files = sum("call double @xla.log.f64(" in p.read_text() for p in before)
    assert plain_files == 21
    roots = collections.Counter()
    for path in after:
        pre = path.with_name(path.name.replace("ir-with-opt", "ir-no-opt")).read_text()
        if "call double @xla.log.f64(" not in pre:
            continue
        s = path.read_text()
        defs, get, visit, parse = graph(s)
        totals["kernels"] += 1
        totals["preopt_calls"] += pre.count("call double @xla.log.f64(")
        for k, line in defs.items():
            if "3FE62E42FEFA39EF" not in line:
                continue
            assert "@llvm.fma." in line
            n = 4 if "@llvm.fma.v4f64" in line else 1
            assert n == 4 or "@llvm.fma.f64" in line
            totals["reconstructions"] += 1
            for lane in range(n):
                e, ln2, r = parse(k, lane)[1]
                assert ln2 == L2
                is_y = lambda x, op, args: op == "fadd" and -1 in args
                ys = visit(r, is_y)
                assert len(ys) == 1, ys
                y = ys.pop()
                a = get(r, {y: "Y"})
                assert a == expected, (k, lane, a)
                is_m = lambda x, op, args: op == "and" and 4503599627370495 in args
                ms = visit(y, is_m)
                assert len(ms) == 1, ms
                m = ms.pop()
                src = parse(*m)[1][0]
                assert parse(*src)[0] == "bits"
                x = parse(*src)[1][0]
                # Resolve raw float key by dropping lane extraction/insertion aliases.
                arg = x
                while isinstance(arg, tuple) and parse(*arg)[0] == "alias":
                    arg = parse(*arg)[1][0]
                stops = {x: "X", arg: "X"}
                roots[(get(y, stops), get(e, stops))] += 1
                totals["reconstruction_lanes"] += 1
    assert totals == {
        "kernels": 21,
        "preopt_calls": 44,
        "reconstructions": 95,
        "reconstruction_lanes": 152,
    }
    mant = ("float", ("or", ("and", ("bits", "X"), 2**52 - 1), 0x3FF0000000000000))
    scale = ("fcmp ule", mant, binary("3FF6A09E667F3BCD"))
    expected_y = ("fadd", ("select", scale, mant, ("fmul", mant, F(1, 2))), -1)
    bit_patterns = [
        ("and", ("ashr", ("bits", "X"), 11), -4656724213724348416),
        (
            "ashr",
            (
                "or",
                ("select", ("fcmp oeq", "X", 0), -(2**63), 0),
                ("and", ("bits", "X"), -(2**52)),
            ),
            11,
        ),
    ]
    accepted = set()
    for bits in bit_patterns:
        base = ("fadd", ("float", ("or", bits, 4656722014701092864)), -3071)
        for inf in [base, ("select", ("fcmp une", "X", "+inf"), base, "+inf")]:
            e = (
                "select",
                ("icmp ult", ("bits", ("fabs", "X")), 0x7FF0000000000001),
                inf,
                "+qnan",
            )
            accepted.add((expected_y, ("select", scale, e, ("fadd", e, 1))))
    assert set(roots) == accepted
    # Positive normals: exponent extraction discards every mantissa bit.
    assert -4656724213724348416 % (2**64) & ((2**52 - 1) >> 11) == 0
    assert (-(2**52) % (2**64)) & (2**52 - 1) == 0
    for exponent in range(1023, 1032):
        val = exponent << 52
        for shifted in [
            (val >> 11) & (-4656724213724348416 % (2**64)),
            (val & (-(2**52) % (2**64))) >> 11,
        ]:
            actual = binary(f"{(shifted | 4656722014701092864):016x}") - 3071
            assert actual == exponent - 1023
    thresh = binary("3FF6A09E667F3BCD")
    assert thresh / 2 - 1 > F("-.293") and thresh - 1 < F(".415")
    print(
        dict(totals),
        "distinct reduction patterns",
        len(accepted),
        "object digest",
        digest,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU graph checks without -O")
    run(Path(sys.argv[1]))
