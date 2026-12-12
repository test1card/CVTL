"""Match the two FORM-07 production CPU readout graphs to the audited objects."""

import hashlib
import sys
from pathlib import Path

SUFFIXES = {
    "bitcast_concatenate_fusion.9": "e3a4c422354e46857eb5afe8f028cf8947d3c120d913d54766bae6c8e6c24a6d",
    "call.228": "df16373a6cd110efe4e7fa095e32e38f9ca2420714836876ecd98c2b950755a0",
    "broadcast_add_fusion.3": "6b1cfbe50b5717e44881825e2495680dc0754a1bd3f4202a60ce41768d1a435a",
    "select_dynamic-update-slice_fusion.12": "75112cdec2832d4018baa53c9c5cb39a605ca82e91b615ae297d5901a788819d",
}
GRAPH = "69f02dcbe06f21c2a901bec23e1fe63c9c629ae5e3759a31f042529836597293"


def check(directory):
    graphs = sorted(directory.glob("*.jit_solve.cpu_after_optimizations.txt"))
    if len(graphs) != 2:
        raise ValueError("expected two freshly dumped production solve modules")
    for path in graphs:
        hlo = path.read_bytes()
        # The source location of the calling Python CLI changes the preamble.
        if hashlib.sha256(hlo[hlo.index(b"\n%") :]).hexdigest() != GRAPH:
            raise ValueError(f"unrecognized optimized solve HLO in {path}")
        prefix = path.name.removesuffix(".cpu_after_optimizations.txt")
        for suffix, digest in SUFFIXES.items():
            obj = directory / f"{prefix}.obj-file.{suffix}_kernel_module.o"
            if hashlib.sha256(obj.read_bytes()).hexdigest() != digest:
                raise ValueError(f"unrecognized CPU readout kernel in {obj}")
    print("Both FORM-07 optimized HLO graphs and all 8 readout objects match.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
