"""Audit the finite FORM-07 CPU Newton LU dispatch and its conditional residual."""

import argparse
import ctypes
import gzip
import hashlib
import json
import re
import subprocess
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

import jaxlib.lapack
from check_newton_matrix_hlo import read_pinned_hlo
from scipy.linalg import cython_blas, cython_lapack

HERE = Path(__file__).resolve().parent
DIGEST = {
    "trace": "f90031f76434da11782bb4d8ac0014343a24f4902ff8ccfc5b2fbdfd793ee470",
    "jax": "17379680528b735a2d5bda824fe317d4ffc9c06e5a7b26b6948aa26dca4120e0",
    "lapack": "d710277f4b904741c7d63fcac377f17578356f1f926637ef7ffd2db244d08a53",
    "blas": "ac79405ae0d508617382a9515cd5c16aeefc331f54757f16a905fde4ddeb89c9",
    "openblas": "2a5b4c1a6311873c59132b2ceaaf3c26258a17350b7cd27ea8782a47e3322981",
}
DISPATCH = {
    0x318: "idamax_k_SKYLAKEX",
    0x358: "ddot_k_SKYLAKEX",
    0x380: "dscal_k_SKYLAKEX",
    0x388: "dswap_k_SKYLAKEX",
    0x390: "dgemv_n_SKYLAKEX",
    0x3B8: "dgemm_kernel_SKYLAKEX",
    0x3D8: "dgemm_oncopy_SKYLAKEX",
    0x430: "dtrsm_kernel_LN_SKYLAKEX",
    0x438: "dtrsm_kernel_LT_SKYLAKEX",
    0x468: "dtrsm_iutncopy_SKYLAKEX",
    0x480: "dtrsm_iltucopy_SKYLAKEX",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_file(path, key):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == DIGEST[key], f"{path} has unexpected SHA256 {digest}")


def check_hlo(path):
    text = read_pinned_hlo(path)
    calls = [
        line for line in text.splitlines() if 'custom_call_target="lapack_d' in line
    ]
    require(len(calls) == 3, "unexpected LAPACK calls")
    require("lapack_dgetrf_ffi" in calls[0] and "f64[7,7]{0,1}" in calls[0], "LU shape")
    for line, diag, uplo in zip(calls[1:], ("85", "78"), ("76", "85"), strict=True):
        flags = f"diag = {diag} : ui8, side = 76 : ui8, trans_x = 78 : ui8, uplo = {uplo} : ui8"
        require(
            "lapack_dtrsm_ffi" in line and "f64[7,1]{0,1}" in line and flags in line,
            "TRSM signature",
        )


def address(function):
    return ctypes.cast(function, ctypes.c_void_p).value


def pointer(address):
    return ctypes.c_void_p.from_address(address).value


def bindings():
    # Verify material containing all private offsets before dereferencing any.
    jax_path = Path(jaxlib.lapack._lapack.__file__)
    lapack_path = Path(cython_lapack.__file__)
    blas_path = Path(cython_blas.__file__)
    lib_path = lapack_path.parents[2] / "scipy.libs/libscipy_openblas-5f890258.so"
    for path, key in [
        (jax_path, "jax"),
        (lapack_path, "lapack"),
        (blas_path, "blas"),
        (lib_path, "openblas"),
    ]:
        verify_file(path, key)
    jaxlib.lapack._lapack.initialize()
    jax_base = address(ctypes.CDLL(str(jax_path)).PyInit__lapack) - 0x5AFC0
    lib = ctypes.CDLL(str(lib_path))
    lib_base = address(lib.scipy_dgetrf_) - 0x29E070
    getname = ctypes.pythonapi.PyCapsule_GetName
    getname.argtypes = [ctypes.py_object]
    getname.restype = ctypes.c_char_p
    getptr = ctypes.pythonapi.PyCapsule_GetPointer
    getptr.argtypes = [ctypes.py_object, ctypes.c_char_p]
    getptr.restype = ctypes.c_void_p
    for module, name, jax_slot, init, wrapper, slot in [
        (cython_lapack, "dgetrf", 0x1A75F0, 0x2B195, 0x2CC90, 0x4AE58),
        (cython_blas, "dtrsm", 0x1A7410, 0xABF8, 0xBA20, 0x1E048),
    ]:
        cython_lib = ctypes.CDLL(module.__file__)
        module_name = module.__name__.rsplit(".", 1)[-1]
        cython_base = address(getattr(cython_lib, f"PyInit_{module_name}")) - init
        capsule = module.__pyx_capi__[name]
        require(
            pointer(jax_base + jax_slot)
            == getptr(capsule, getname(capsule))
            == cython_base + wrapper,
            f"FFI {name}",
        )
        require(
            pointer(cython_base + slot) == address(getattr(lib, f"scipy_{name}_")),
            f"GOT {name}",
        )
    table = pointer(lib_base + 0x15AD750)
    require(table is not None, "OpenBLAS dispatch table uninitialized")
    for offset, symbol in DISPATCH.items():
        require(
            pointer(table + offset) == address(getattr(lib, symbol)),
            f"dispatch {symbol}",
        )
    sizes = [
        ctypes.c_int.from_address(table + i).value for i in [0x2E0, 0x2E4, 0x2EC, 0x2F0]
    ]
    require(sizes == [192, 384, 16, 2], "unexpected kernel blocking")
    return lib_path


def trace_rows():
    path = HERE / "native_trace_offsets.jsonl.gz"
    verify_file(path, "trace")
    return [
        (name, int(pc, 16), op)
        for name, pc, op in map(
            json.loads, gzip.decompress(path.read_bytes()).splitlines()
        )
    ]


def rebind_trace(lib_path, rows):
    blocks = []
    for pc in sorted({pc for _, pc, _ in rows}):
        if not blocks or pc - blocks[-1][-1] > 4096:
            blocks.append([])
        blocks[-1].append(pc)
    native = {}
    for block in blocks:
        dump = subprocess.check_output(
            [
                "objdump",
                "-d",
                "--no-show-raw-insn",
                f"--start-address={block[0]}",
                f"--stop-address={block[-1] + 16}",
                str(lib_path),
            ],
            text=True,
        )
        for pc, op in re.findall(r"^\s*([0-9a-f]+):\s+(\S+)", dump, re.MULTILINE):
            native[int(pc, 16)] = op
    require(
        all(native.get(pc) == op for _, pc, op in rows), "trace disassembly mismatch"
    )


def audit_counts(rows):
    # Include fused and split scalar/packed arithmetic. Fail closed if an
    # unrecognized vector instruction appears in the fixed-shape trace.
    vector_moves = {"vbroadcastsd", "vshufpd", "vzeroupper", "vucomisd"}
    arithmetic = {
        "addpd",
        "addsd",
        "mulpd",
        "mulsd",
        "subsd",
        "divsd",
        "vaddpd",
        "vaddsd",
        "vdivsd",
        "vfmadd213pd",
        "vfmadd213sd",
        "vfmadd231pd",
        "vfmadd231sd",
        "vmulpd",
        "vmulsd",
    }
    for _, _, op in rows:
        if op.startswith("v"):
            require(
                op in arithmetic | vector_moves
                or op.startswith(("vmov", "vxor", "vpxor")),
                f"unreviewed vector op {op}",
            )
    for name, alpha_cmp, expected in [
        ("dtrsm_LNLU", 0x3D43B0, 26),
        ("dtrsm_LNUN", 0x3D3E63, 27),
    ]:
        path = [(pc, op) for driver, pc, op in rows if driver == name]
        require(
            [pc for pc, op in path if "comis" in op] == [alpha_cmp],
            f"{name} data branch",
        )
        require(
            sum(op in arithmetic for _, op in path) == expected,
            f"{name} arithmetic count",
        )
    path = [(pc, op) for driver, pc, op in rows if driver == "dgetf2_k"]
    for entry, counts in [
        (0x5F5232, [2, 2, 3, 2, 3, 4, 2, 3, 4, 9, 2, 3, 4, 9, 10]),
        (0x5F52C9, [0, 8, 6, 8, 11, 7, 7]),
        (0x5F53F5, [3, 2, 1, 3, 2, 1]),
    ]:
        lengths = []
        for i, (pc, _) in enumerate(path):
            if pc != entry:
                continue
            j = i + 1
            while not 0x5F5020 <= path[j][0] < 0x5F5400:
                j += 1
            lengths.append(sum(op in arithmetic for _, op in path[i + 1 : j]))
        require(lengths == counts, f"GETF2 callee {entry:#x}")
    return dict(Counter(n for n, _, _ in rows))


def residual_bounds():
    # Matrix input has ||A||_1 <= 2000, strict column diagonal-dominance
    # margin >= 0.9. Hence ||A^-1||_inf <= 7/0.9 < 8. RHS max <=50 W.
    n = 7
    u = F(1, 2**53)
    tau = F(1, 2**1022)
    g = 32 * u / (1 - 32 * u)
    ell = (1 + u) ** 2
    a = F(2000)
    factor_floor = 2**54 * tau
    # GETF2 computes left-looking dot products against previously stored
    # rows. The factor 2 below leaves room for reciprocal followed by scaling.
    upper = []
    for _ in range(n):
        upper.append((1 + g) * (a + ell * sum(upper)) + factor_floor)
    require(max(upper) < 65 * a, "factor growth")
    lu = (n * ell) * (n * max(upper))
    coarse = 2 * g * (n * a + lu) + factor_floor
    # Before normalizing each column, PAx=(0,v)+Ex for
    # x=(-U11^-1 u12,1,0). Thus max|v| >= (1/8-||E||inf)||x||inf.
    require(F(1, 8) - coarse > F(".124"), "pivot can be tiny")
    # Exact factored matrix is CDD and matches the computed pivot sequence.
    # Since a nondiagonal pivot would force a multiplier above ell, no swap
    # occurs, and every Schur column norm is <= a+coarse.
    perturbed_norm = a + coarse
    require(1 + (F(".9") - coarse) / perturbed_norm > ell, "ambiguous pivot")
    lu1 = 2 * n * perturbed_norm  # ||L||1<=2, ||U||1<=n*perturbed_norm
    factor_relative = 2 * g * (a + lu1)
    alpha = 2 * g / (1 - g)  # absorb RHS in each triangular row residual
    relative = factor_relative + (2 * alpha + alpha**2) * lu1
    require(relative < F("6.111e-10"), "relative residual budget")
    # Handle arbitrary subnormal RHS or matrix entries, including DAZ/FTZ.
    # No assumption of a small correction is used to establish these ranges.
    lmax = F(2)
    umax = F(2**18)
    invpivot = F(9)
    forward = []
    backward = []
    for _ in range(n):
        forward.append(2 * (50 + lmax * sum(forward) + 1))
    for _ in range(n):
        backward.append(2 * invpivot * (max(forward) + umax * sum(backward) + 1))
    require(
        max(backward) < 2**214
        and 2 * (max(forward) + n * umax * max(backward) + 1) < 2**240,
        "intermediate range",
    )

    def absolute_row(max_operand):
        # A local bilinear product/FMA drops at most two subnormal inputs,
        # its tiny addend, and its tiny output. Only signs and the bounded
        # diagonal scaling follow the dot. Multiply by the pivot to express
        # the residual in the original triangular equation.
        per_op = (2 * max_operand + tau + 3) * tau
        return 32 * per_op * 2 * (1 + invpivot) * (1 + umax)

    require(n * absolute_row(umax) < factor_floor, "factor underflow terms")
    additive = 4 * (
        n * absolute_row(F(2**240)) * (1 + n * lmax) + factor_floor * n * max(backward)
    )
    require(additive < 2**285 * tau < F("1e-25"), "absolute residual budget")
    return {"upper_relative_coefficient": "6.111e-10", "upper_additive_W": "1e-25"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "hlo", type=Path, help="frozen jit_solve.cpu_after_optimizations.txt"
    )
    args = parser.parse_args()
    check_hlo(args.hlo)
    path = bindings()
    rows = trace_rows()
    rebind_trace(path, rows)
    counts = audit_counts(rows)
    print(
        json.dumps(
            {
                "instructions_by_driver": counts,
                "unique_instruction_addresses": len({pc for _, pc, _ in rows}),
                **residual_bounds(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
