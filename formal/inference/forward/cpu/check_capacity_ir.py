"""Check the frozen LLVM OFHC polynomial in every instance that feeds a base-10 pow."""

import sys
from fractions import Fraction as F
from pathlib import Path

from check_log_ir import graph, split, strip

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from formal.inference.forward.material import catalog_rows


def run(directory, prefix):
    stored = [F(float(c)) for c in catalog_rows()["cp"]]
    count = lanes = kernels = 0
    for p in directory.glob(f"{prefix}.*.ir-with-opt.ll"):
        text = p.read_text()
        ls = text.splitlines()
        anchors = [i for i, line in enumerate(ls) if "-3.797000e-01" in line]
        if not anchors:
            continue
        kernels += 1
        defs, get, visit, parse = graph(text)
        for i in anchors:
            count += 1
            j = next(j for j in range(i, i + 65) if "@llvm.pow." in ls[j])
            tail = ls[j]
            n = 4 if "@llvm.pow.v4f64" in tail else 1
            assert "@llvm.pow.f64" in tail or n == 4
            assert "1.000000e+01" in tail
            arg = strip(split(tail.split("f64(", 1)[1][:-1])[1])
            l10 = ls[i - 3].split(" =")[0].strip()
            assert "fmul contract" in defs[l10] and "f0x3FDBCB7B1526E50E" in defs[l10]
            for lane in range(n):
                lanes += 1
                ln = next(k for k in parse(l10, lane)[1] if isinstance(k, tuple))
                assert "3FE62E42FEFA39EF" in defs[ln[0]]
                ms = visit(
                    ln, lambda x, op, args: op == "and" and 4503599627370495 in args
                )
                assert len(ms) == 1
                bm = parse(*ms.pop())[1][0]
                x = parse(*bm)[1][0]
                while parse(*x)[0] == "alias":
                    x = parse(*x)[1][0]
                # Operands below the active clamp are the input to both guards.
                assert "@llvm.minimum." in defs[x[0]] and "3.000000e+02" in defs[x[0]]
                hi = strip(split(defs[x[0]].split("f64(", 1)[1][:-1])[0])
                assert "@llvm.maximum." in defs[hi] and "4.000000e+00" in defs[hi]
                tc = strip(split(defs[hi].split("f64(", 1)[1][:-1])[0])
                root = get((arg, lane), {(l10, lane): "X", (tc, lane): "TEMP"})

                def active(expr):
                    if not isinstance(expr, tuple):
                        return expr
                    op, *args = expr
                    if op == "select":

                        def guard(c):
                            if c[0] == "or":
                                return guard(c[1]) or guard(c[2])
                            assert c in [
                                ("fcmp ogt", "TEMP", 300),
                                ("fcmp olt", "TEMP", 4),
                            ], c
                            return False

                        return active(args[1] if guard(args[0]) else args[2])
                    a, b = map(active, args)
                    assert op in ["fmul", "fadd"], op
                    if op == "fmul" and (a == 0 or b == 0):
                        return 0
                    if op == "fadd" and (a == 0 or b == 0):
                        return b if a == 0 else a
                    if op == "fmul" and a == "X":
                        return (op, b, a)
                    if op == "fadd" and isinstance(a, tuple):
                        return (op, b, a)
                    return op, a, b

                g = stored[7]
                for k in reversed(range(7)):
                    g = ("fadd", stored[k], ("fmul", g, "X"))
                assert active(root) == g
    assert (kernels, count, lanes) == (9, 17, 23)
    print(
        kernels,
        "kernels;",
        count,
        "scalar/packed Horner sites;",
        lanes,
        "verified lanes.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU graph checks without -O")
    directory = Path(sys.argv[1])
    dumps = sorted(directory.glob("*.jit_solve.cpu_after_optimizations.txt"))
    assert len(dumps) == 2
    run(directory, dumps[0].name.removesuffix(".cpu_after_optimizations.txt"))
