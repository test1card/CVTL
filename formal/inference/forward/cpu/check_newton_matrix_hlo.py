"""Independently match both copper material and quadrature tangent DAGs in optimized HLO."""

import argparse
import hashlib
import re
from fractions import Fraction as F
from pathlib import Path


def check_copper(text):
    def block(n):
        return (
            text.split(f"\n%fused_computation.{n} ", 1)[1]
            .split("\n}", 1)[0]
            .splitlines()[1:]
        )

    def e(op, *xs):
        if op in ["add", "multiply"]:
            xs = tuple(sorted(xs, key=repr))
        return (op, *xs)

    def parse(n):
        terms = {}
        for line in block(n):
            line = line.strip().removeprefix("ROOT ")
            key, tail = line.split(" = ", 1)
            g = re.search(r" ([a-z0-9-]+)\(([^)]*)\)", tail)
            op, arg = g.groups()
            args = (
                [terms[p.strip()] for p in arg.split(",")]
                if arg.startswith("%")
                else []
            )
            if op == "parameter":
                v = "P" + arg
            elif op == "constant":
                v = F(float(arg.strip("{}")))
            elif op == "broadcast":
                v = args[0]
            elif (
                op == "clamp"
                and args[0] == 2
                and args[2] == 330
                or op == "maximum"
                and args[0] == 2
            ):
                v = args[1]
            elif op == "compare":
                v = ("cmp", tail.split("direction=")[1].split(",")[0], *args)
            elif op == "select":
                guard = args[0]
                assert guard[0] == "cmp" and (
                    guard[2] in [2, 330] or guard[3] in [2, 330]
                ), guard
                # Node in [7.949,8.201], so the active HLO comparisons are unambiguous.
                truth = guard[1] == "GT" and (guard[2] == 330 or guard[3] == 2)
                v = args[1 if truth else 2]
            elif op == "multiply" and F(1) in args:
                v = args[1] if args[0] == 1 else args[0]
            elif op == "slice":
                tags = tail.split("slice={")[1].split("}")[0]
                v = e("hi" if "[1:5]" in tags else "lo", *args)
            elif op == "reduce":
                axis = tail.split("dimensions={")[1].split("}")[0]
                assert args[1] == 0
                v = e("sum" + axis, args[0])
            else:
                v = e(op, *args)
            terms[key] = v
        return terms, v

    C = lambda x: F(float(x))
    M = lambda a, b: e("multiply", a, b)
    A = lambda a, b: e("add", a, b)
    sub = lambda a, b: e("subtract", a, b)
    div = lambda a, b: e("divide", a, b)

    def node(a, c, b, g, i, t, rt):
        return A(A(A(A(a, M(c, rt)), M(b, t)), M(M(g, t), rt)), M(M(i, t), t))

    def tang(c, b, g, i, t, rt, dt, ds):
        return A(
            A(A(M(c, ds), M(b, dt)), A(M(M(g, dt), rt), M(M(g, t), ds))),
            A(M(M(i, dt), t), M(M(i, t), dt)),
        )

    p = lambda i: "P" + str(i)
    _terms, root = parse(256)
    du = M(A(p(11), M(sub(p(10), p(11)), p(9))), p(8))
    dw = sub(e("hi", du), e("lo", du))
    dt = A(e("lo", du), M(dw, p(5)))
    t = A(e("lo", p(8)), M(p(6), p(5)))
    ds = M(dt, p(4))
    a, b, c, d, ef, f, g, h, i = map(
        C,
        [
            2.2154,
            -0.47461,
            -0.88068,
            0.13871,
            0.29505,
            -0.02043,
            -0.04831,
            0.001281,
            0.003207,
        ],
    )
    nprime = tang(c, ef, g, i, t, p(3), dt, ds)
    dprime = tang(b, d, f, h, t, p(3), dt, ds)
    den = node(F(1), b, d, f, h, t, p(3))
    dz = div(sub(nprime, M(p(2), dprime)), den)
    dk = M(dz, M(p(1), C("2.3025850929940459")))
    answer = e("sum2", A(M(dw, p(7)), M(p(6), e("sum3", M(dk, p(0))))))
    assert root == answer
    # Companion producers bound to P[1..4] (pow, z, sqrt, 0.5/sqrt).
    t2 = A(e("lo", p(3)), M(p(2), p(1)))
    _, root = parse(260)
    assert root == div(node(a, c, ef, g, i, t2, p(0)), node(F(1), b, d, f, h, t2, p(0)))
    _, root = parse(259)
    assert root == e("power", F(10), p(0))
    _, root = parse(257)
    assert root == div(F(".5"), p(0))
    _, root = parse(261)
    assert root == e("sqrt", A(e("lo", p(2)), M(p(1), p(0))))
    _, root = parse(258)
    assert root == e("sum2", M(p(0), p(1)))
    _, root = parse(262)
    assert root == sub(e("hi", p(0)), e("lo", p(0)))
    _, root = parse(263)
    assert root == e("exponential", A(p(2), M(sub(p(1), p(2)), p(0))))


def check_assembly(text):
    """Check donor/receiver signs, accumulators, stage scales and the LU operand."""

    def block(n):
        return text.split(f"\n%fused_computation.{n} ", 1)[1].split("\n}", 1)[0]

    def operation(key, source):
        line = next(
            line
            for line in source.splitlines()
            if line.strip().removeprefix("ROOT ").startswith("%" + key + " = ")
        )
        line = re.sub(r"/\*index=\d+\*/", "", line).split(", metadata=")[0]
        g = re.search(r" ([a-z0-9-]+)\(([^()]*)\)", line.split(" = ", 1)[1])
        return (
            g[1],
            tuple(x.strip().removeprefix("%") for x in g[2].split(",") if x.strip()),
            line,
        )

    z = "param_1.809"
    ident = "param_0.519"
    terms = {
        "bitcast.1217": "wire",
        "bitcast.1215": "ht",
        "add.16171": "qc",
        ident: "I",
        z: "0",
        "add_any.474": "radiation",
        "mul.21569": "copper",
    }
    for line in block(245).splitlines()[1:]:
        key = line.strip().removeprefix("ROOT ").split(" = ", 1)[0].removeprefix("%")
        if key in terms:
            continue
        op, args, info = operation(key, line)
        if not args or not all(a in terms for a in args):
            continue
        vals = tuple(terms[a] for a in args)
        if op == "slice":
            match = re.search(r"slice=\{\[0:7\], \[(\d+):(\d+)\]\}", info)
            if not match:
                continue
            assert int(match[2]) == int(match[1]) + 1
            terms[key] = vals[0] + match[1]
        elif op in ["bitcast", "copy", "broadcast"]:
            terms[key] = vals[0]
        elif op == "reduce":
            assert (
                vals == ("radiation", "0")
                and "dimensions={1}, to_apply=%region_66.156" in info
            )
            terms[key] = "sumR"
        elif op == "transpose":
            assert "dimensions={1,0}" in info
            terms[key] = ("transpose", *vals)
        elif op == "concatenate":
            assert "dimensions={1}" in info
            terms[key] = ("stack", *vals)
        elif op in ["subtract", "add"]:
            terms[key] = (op, *vals)
    expected = (
        "stack",
        ("subtract", "wire", "ht"),
        ("subtract", ("add", "ht", "radiation0"), "copper0"),
        ("subtract", ("add", "copper0", "radiation1"), "copper1"),
        ("subtract", ("add", "copper1", "radiation2"), "qc"),
        "0",
        ("add", "sumR", "wire"),
        "qc",
    )
    assert terms["copy.109"] == ("transpose", ("subtract", "I", expected))
    assert "%reduce_sum.124 = f64[] add(%reduce_sum.122, %reduce_sum.123)" in text
    # Stage-rate dot and partial energy dot have seven terms; use h times
    # the partial energy dot before adding the old stage-rate product.
    for key in ("dot.196", "dot.197"):
        _, args, line = operation(key, text)
        assert (
            args[1] == "arg_tuple.52#1"
            and "f64[1,7]" in line
            and "lhs_contracting_dims={0}, rhs_contracting_dims={0}" in line
        )
    checks = {
        "mul.21605": ("multiply", "mul.21606", "param_20.63"),
        "mul.21604": ("multiply", "mul.21607", "mul.21605"),
        "add.16182": ("add", "param_19.56", "mul.21604"),
        "mul.21603": ("multiply", "broadcast.13002", "neg.136"),
        "mul.21602": ("multiply", "broadcast.13000", "sub.4170"),
        "sub.4170": ("subtract", "multiply.216", "unstack.797"),
        "neg.136": ("negate", "multiply.216"),
        "mul.21569": ("multiply", "mul.21582", "add.16175"),
        "mul.21597": ("multiply", "mul.21599", "mul.21598"),
        "add_any.474": ("add", "mul.21589", "mul.21583"),
        "mul.21589": ("multiply", "add_any.475", "mul.21590"),
        "add_any.475": ("add", "mul.21594", "mul.21591"),
        "mul.21583": ("multiply", "mul.21587", "mul.21584"),
        "add.16171": ("add", "add.16172", "bitcast.1204"),
    }
    for key, (want, *inputs) in checks.items():
        op, args, _ = operation(key, block(245))
        assert (op, args) == (want, tuple(inputs))
    for n, key, a, b in [
        (350, "eq.3548", "iota.99", "iota.98"),
        (351, "eq.3549", "iota.101", "iota.100"),
    ]:
        body = block(n)
        op, args, info = operation(key, body)
        assert op == "compare" and args == (a, b) and "direction=EQ" in info
        assert (
            "iota_dimension=0" in operation(a, body)[2]
            and "iota_dimension=1" in operation(b, body)[2]
        )
    for n, key, op, args in [
        (351, "convert_element_type.2046", "convert", ["eq.3549"]),
        (350, "select.1335", "select", ["eq.3548", "mul.22262", "broadcast.13439"]),
        (350, "mul.22261", "multiply", ["mul.22263", "select.1335"]),
        (350, "broadcast.13439", "broadcast", ["constant.27320"]),
        (350, "mul.22262", "broadcast", ["param_0.898"]),
        (350, "mul.22263", "broadcast", ["bitcast.1516"]),
        (350, "bitcast.1516", "bitcast", ["dynamic_slice.323"]),
    ]:
        got, inputs, _ = operation(key, block(n))
        assert (got, inputs) == (op, tuple(args))
    assert (
        "constant({0, 0.26, 0.26, 0.26, 0.26, 0.26, 0.26})"
        in operation("constant.867", text)[2]
    )
    assert operation("constant.23529", text)[:2] == ("constant", ("0",))
    assert operation("constant.27320", block(350))[:2] == ("constant", ("0",))
    tup = operation("tuple.2115", text)[1]
    assert tup[6] == "multiply_add_fusion.3" and tup[11:13] == (
        "compare_convert_fusion",
        "select_multiply_fusion",
    )
    fargs = operation("transpose_copy_fusion", text)[1]
    assert fargs[0:2] == ("wide.wide.arg_tuple.31#11", "constant.23529")
    assert fargs[11] == "add_reduce_fusion.1" and fargs[18:] == (
        "wide.wide.arg_tuple.31#12",
        "wide.wide.arg_tuple.31#6",
        "copy.289",
        "wide.wide.arg_tuple.31#4",
        "wide.wide.arg_tuple.31#5",
    )
    op, args, line = operation("lu.348", text)
    assert (
        op == "custom-call"
        and args == ("transpose_copy_fusion",)
        and 'custom_call_target="lapack_dgetrf_ffi"' in line
    )


def read_pinned_hlo(path):
    text = path.read_text()
    # Source-location metadata includes the checkout path and the column of the
    # call in python -c. The remaining bytes pin the executable HLO.
    metadata, separator, body = text.partition("\n%")
    if not separator or not metadata.startswith("HloModule jit_solve,"):
        raise ValueError(f"{path} lacks the expected HLO header")
    executable = metadata.splitlines()[0] + separator + body
    if hashlib.sha256(executable.encode()).hexdigest() != (
        "d19e738d568cc6493e021fef217467e61b8da091fdcabfd59929fdfb9333130c"
    ):
        raise ValueError(f"{path} has an unexpected executable HLO digest")
    return text


def main():
    if not __debug__:
        raise ValueError("Run the Newton HLO checks without Python -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump", type=Path)
    folder = parser.parse_args().dump
    files = sorted(folder.glob("*jit_solve.cpu_after_optimizations.txt"))
    assert len(files) == 2, "expected both experimental cases in the production dump"
    for file in files:
        text = read_pinned_hlo(file)
        for kernel, digest in [
            (
                "transpose_copy_fusion",
                "7e56e422394a2d5d8c8ae3893c22b21ba04d6e30e003f79823d9fbcb8a2b8779",
            ),
            (
                "add_reduce_fusion.1",
                "e75ad1dfaecd9cbee712d656389b2f1546203e7b004fb80c75c1c9a9d0d10463",
            ),
        ]:
            obj = folder / (
                file.name.split(".cpu_")[0] + ".obj-file." + kernel + "_kernel_module.o"
            )
            assert hashlib.sha256(obj.read_bytes()).hexdigest() == digest
        check_copper(text)
        check_assembly(text)
        print(
            f"{file.name}: matched copper JVP, seven residual rows and LAPACK operand."
        )


if __name__ == "__main__":
    main()
