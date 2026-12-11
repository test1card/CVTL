"""Check the frozen spline constants and replay the fixed-input XLA rate kernels."""

import ast
import ctypes
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from formal.inference.forward.floating_rates import POWER_SCALE, THERMAL_COEFFICIENTS

COEFFICIENT_KERNEL = "slice_exponential_fusion"
SCALE_KERNEL = "select_multiply_fusion.3"
OBJECT_HASHES = {
    COEFFICIENT_KERNEL: "b2688cc403986bc31cd939b0ed0705b4b2fcbfd599b856509b6149e8813a4b98",
    SCALE_KERNEL: "188dbc8ec77de96299c289e2b5c5cfa78a1e4ce3f18aa49fd2080f8f082f70ce",
}


def aligned(size):
    storage = ctypes.create_string_buffer(size + 63)
    return storage, (ctypes.addressof(storage) + 63) & -64


def replay(obj, name, inputs, out_size):
    # The pinned XLA kernels take a call frame pointing to four 64-byte
    # aligned arguments: original theta, fallback theta, validity and output.
    with tempfile.TemporaryDirectory() as directory:
        library_path = Path(directory) / "kernel.so"
        subprocess.run(
            ["ld", "-shared", "-z", "notext", "-o", str(library_path), str(obj)],
            check=True,
        )
        library = ctypes.CDLL(str(library_path))
        function = getattr(library, name)
        buffers = [aligned(n) for n in (168, 168, 1, 8 * out_size)]
        addresses = [pointer for _, pointer in buffers]
        blob = struct.pack("<21d", *inputs)
        ctypes.memmove(addresses[0], blob, len(blob))
        ctypes.memmove(addresses[1], blob, len(blob))
        ctypes.memset(addresses[2], 1, 1)
        descriptors = (ctypes.c_void_p * 8)(
            *[v for pointer in addresses for v in (pointer, None)]
        )
        frame = (ctypes.c_void_p * 4)(None, None, None, ctypes.addressof(descriptors))
        function.argtypes = [ctypes.c_void_p]
        function.restype = ctypes.c_void_p
        assert function(ctypes.byref(frame)) is None
        return struct.unpack(
            f"<{out_size}d", ctypes.string_at(addresses[3], 8 * out_size)
        )


def check(directory):
    data = json.loads((HERE.parent / "kernel-inputs.json").read_text())
    dumps = sorted(directory.glob("*.jit_solve.cpu_after_optimizations.txt"))
    assert len(dumps) == 2
    inputs = [0.0] * 21
    inputs[8:12] = data["source_log_coefficients"]
    for path in dumps:
        prefix = path.name.removesuffix(".cpu_after_optimizations.txt")
        mlir = (directory / prefix / "module.mlir").read_text()
        tables = [
            ast.literal_eval(value)
            for value in re.findall(
                r"dense<(\[\[\[.*?\]\]\])> : tensor<3x4x4xf64>", mlir
            )
        ]
        assert tables == [data["contact_spline_basis"]] * 3

        for name, expected in OBJECT_HASHES.items():
            obj = directory / f"{prefix}.obj-file.{name}_kernel_module.o"
            assert hashlib.sha256(obj.read_bytes()).hexdigest() == expected
            if name == COEFFICIENT_KERNEL:
                values = replay(obj, name, inputs, 4)
                assert values == THERMAL_COEFFICIENTS
            else:
                assert replay(obj, name, inputs, 1) == (POWER_SCALE,)
    print("Both StableHLO spline tables and fixed thermal rate kernels match.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run the CPU graph checks without -O")
    check(Path(sys.argv[1]))
