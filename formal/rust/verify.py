"""Verify two source excerpts with Kani 0.68.0 on x86_64-unknown-linux-gnu.

Run python3 formal/rust/verify.py NEW_OUTPUT_DIRECTORY with kani on PATH.
KANI_BIN can point to the official standalone kani-driver. The output directory
retains the checked Rust source, its provenance and Kani's JSON report.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
UNITS = (
    (
        "crates/cvtl-cli/src/export/table.rs",
        b"fn parquet_unsigned(",
        b"\n}\n",
        "117851646cfe1d80928cdab71c33e8d29f0bf302a4bfd8f10cf363a29dff0631",
    ),
    (
        "crates/cvtl-safety/src/lib.rs",
        b"#[derive(Clone, Copy, Debug, PartialEq, Eq)]\npub enum Branch {",
        b"\n}\n\n#[derive",
        "aa625bb6f69dde1e4f7c9a3fc2f30706e0af1583cc6135ce7cd59bd8e63a776c",
    ),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)

    sources = {}
    excerpts = []
    for path, anchor, boundary, expected in UNITS:
        source = (ROOT / path).read_bytes()
        if source.count(anchor) != 1:
            raise ValueError(f"{path}: expected a unique source anchor")
        start = source.index(anchor)
        end = source.index(boundary, start) + len(b"\n}\n")
        unit = source[start:end]
        if digest(unit) != expected:
            raise ValueError(f"{path}: source excerpt differs from checked SHA-256")
        sources[path] = {"file_sha256": digest(source), "excerpt_sha256": expected}
        excerpts.append(unit)

    units = b"\n".join(excerpts)
    (output / "units.rs").write_bytes(units)
    harness = output / "harness.rs"
    shutil.copyfile(HERE / harness.name, harness)
    inputs = {
        "sources": sources,
        "units_sha256": digest(units),
        "harness_sha256": digest(harness.read_bytes()),
    }
    (output / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    receipt = output / "kani.json"
    subprocess.run(
        [
            os.environ.get("KANI_BIN", "kani"),
            harness.name,
            "-Z",
            "unstable-options",
            "--export-json",
            receipt.name,
        ],
        cwd=output,
        check=True,
    )
    report = json.loads(receipt.read_text())
    if report["metadata"]["target"] != "x86_64-unknown-linux-gnu":
        raise ValueError("unexpected verification target")
    tools = report["tools"]
    if (tools["kani"], tools["cbmc"], tools["rustc"]) != (
        "0.68.0",
        "6.11.0 (cbmc-6.11.0)",
        "rustc 1.100.0-nightly (8925ea358 2026-08-20)",
    ):
        raise ValueError("unexpected Kani, CBMC or rustc version")
    results = report["verification_results"]["results"]
    expected_names = ["branch_selects_its_slot", "parquet_preserves_bits"]
    if sorted(row["harness_id"] for row in results) != expected_names:
        raise ValueError("unexpected set of executed harnesses")
    for row in results:
        checks = row["checks"]
        if (
            row["status"] != "Success"
            or any(c["status"] != "Success" for c in checks)
            or not any(c["category"] == "assertion" for c in checks)
        ):
            raise ValueError(f"incomplete proof for {row['harness_id']}")
    print(f"Verified both Rust contracts. Evidence directory: {output}")


if __name__ == "__main__":
    main()
