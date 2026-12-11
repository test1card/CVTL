"""Verify zero spline exp in all ordinary production exp kernels and all frozen initial softplus lanes."""

import re
import subprocess
import sys
from fractions import Fraction as F
from pathlib import Path

from certify_exp import fingerprint


def defs_for(p):
    return dict(re.findall(r"^  (%[^ ]+) = (.*)$", p.read_text(), re.MULTILINE))


def checkpoint_init(directory, prefix):
    def read(name):
        return directory / f"{prefix}.{name}_kernel_module.ir-with-opt.ll"

    ref = defs_for(read("add_exponential_fusion"))
    ideal = fingerprint(ref, "%42", "%27")
    defs = defs_for(read("exponential_log-plus-one_fusion.6"))
    clamps = [
        k
        for k, v in defs.items()
        if v.startswith("call double @llvm.maximum.f64") and "C086232BDD7ABCD2" in v
    ]
    exp = [k for k in defs if k.startswith("%result_with_underflow")]
    logs = [k for k, v in defs.items() if "@llvm.copysign.v2f64" in v]
    assert len(clamps) == len(exp) == len(logs) == 4
    for cl, e, l in zip(clamps, exp, logs):
        assert fingerprint(defs, defs[e].split("double ")[-1], cl) == ideal
        assert (
            fingerprint(defs, l, e)
            == "afbb77ea4c3cbe709308f171f5bb209ae68b83b13c69ba58f509b8047371308b"
        )
        # Clamped negative of the absolute frozen input. Substitution follows the SSA.
        hi = re.search(r"[(]double (%[^,]+),", defs[cl])[1]
        assert (
            defs[hi].startswith("call double @llvm.minimum.f64")
            and "40862E42FEFA39EF" in defs[hi]
        )
        neg = re.search(r"[(]double (%[^,]+),", defs[hi])[1]
        ab = defs[neg].removeprefix("fneg double ")
        x = re.search(r"@llvm.fabs.f64\(double (%[^)]+)\)", defs[ab])[1]
        mul = re.fullmatch(r"fmul contract double (%[^,]+), 2.000000e\+01", defs[x])[1]
        add = re.fullmatch(r"fadd contract double (%[^,]+), -2.100000e\+00", defs[mul])[
            1
        ]
        off = re.fullmatch(r"fsub contract double 8.000000e\+00, (%\S+)", defs[add])[1]
        assert defs[off].startswith("load double")
        cond = defs[e].split("select i1 ")[1].split(",")[0]
        assert defs[cond] == f"fcmp ogt double {ab}, f0x4086232BDD7ABCD2"
    rn = lambda v: F(float(v))
    base, scale = F(2.1), F(0.05)
    x = rn(20 * rn(8 - base))
    assert x == 118 and rn(x + F(2) ** -160) == x
    assert rn(x * scale + base) == rn(rn(x * scale) + base) == 8
    print(
        "Initial softplus: 4 scalar input, exp, log1p DAGs; both reconstructions equal 8 K."
    )


def substitute_argument(definitions, root, argument, value):
    seen = {}

    def visit(name):
        if name == argument:
            return value
        if name not in seen:
            expression = re.sub(
                r"%[\w.]+", lambda match: visit(match[0]), definitions[name]
            )
            seen[name] = (f"%v{len(seen)}", expression)
        return seen[name][0]

    result = visit(root)
    return "\n".join(f"  {k} = {v}" for k, v in seen.values()), result


def checkpoint_zero(directory, prefix):
    functions = []
    decls = {}
    idx = 0
    count = 0
    kernels = 0
    for path in sorted(directory.glob(f"{prefix}.*.ir-with-opt.ll")):
        text = path.read_text()
        defs = defs_for(path)
        # Ordinary exp (as opposed to exp(-abs(x)) in softplus).
        mask = [
            k
            for k, v in defs.items()
            if k.startswith("%is_below_exp_lo_mask")
            and "fcmp olt" in v
            and "C086232BDD7ABCD2" in v
        ]
        if not mask:
            continue
        roots = [
            k for k, v in defs.items() if k.startswith("%final_result_with_overflow")
        ]
        assert len(mask) == len(roots)
        kernels += 1
        for cond, root in zip(mask, roots):
            arg = re.search(r"(?:double>|double) (%[^,]+),", defs[cond])[1]
            ty = "<4 x double>" if "<4 x double>" in defs[cond] else "double"
            count += 4 if ty.startswith("<") else 1
            for sign in [1, -1]:
                val = "0.000000e+00" if sign == 1 else "-0.000000e+00"
                if ty.startswith("<"):
                    val = f"splat (double {val})"
                body, result = substitute_argument(defs, root, arg, val)
                functions.append(
                    f"define {ty} @z{idx}() {{\n{body}\n  ret {ty} {result}\n}}"
                )
                idx += 1
                for m in re.finditer(r"@([\w.]+)\(", body):
                    key = m[1]
                    decl = re.search(
                        r"^declare .*?@" + re.escape(key) + r"\([^)]*\)",
                        text,
                        re.MULTILINE,
                    )[0]
                    decls[key] = decl
    module = "\n".join(decls.values()) + "\n" + "\n".join(functions)
    # Evaluate each *static* DAG after replacing just its exp argument with signed zero.
    # All floating point operations at that input are exact, so contraction has the same value.
    result = subprocess.run(
        ["opt", "-S", "-passes=instcombine", "-o", "-", "-"],
        input=module,
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode:
        raise ValueError(result.stderr[:2000])
    returns = re.findall(r"^  ret (.*)$", result.stdout, re.MULTILINE)
    assert (kernels, idx, count) == (17, 80, 52)
    assert len(returns) == idx
    kinds = set(returns)
    assert kinds == {
        "double 1.000000e+00",
        "<4 x double> splat (double 1.000000e+00)",
    }, kinds
    print(
        "Ordinary exp:",
        kernels,
        "kernels;",
        len(functions) // 2,
        "scalar/packed sites;",
        count,
        "lanes each folded to exact +1 at both signs of zero.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU graph checks without -O")
    directory = Path(sys.argv[1])
    dumps = sorted(directory.glob("*.jit_solve.cpu_after_optimizations.txt"))
    assert len(dumps) == 2
    prefix = dumps[0].name.removesuffix(".cpu_after_optimizations.txt")
    checkpoint_init(directory, prefix)
    checkpoint_zero(directory, prefix)
