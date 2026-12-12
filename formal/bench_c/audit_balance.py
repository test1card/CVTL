"""Standard-library audit of a saved frozen Bench C CPU window balance."""

import argparse
import json
import math
import struct
from collections import Counter
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MANIFEST = HERE / "certificate-inputs.json"
# The numerical receipt is stable across revisions of the supporting Lean source.
NUMERICAL_RECEIPT_SHA = (
    "92943eafcc3d07ea24961fb10f6b8c9d5f413c4a8c5852840f3c19092209ece9"
)
ARCHIVED_STABILITY_SHA = (
    "615eb226b420aed236a976797ea5ac150f45f88ccbc92fb1d2856750a355575b"
)
RETURNED_SHA = "4a19c63df3d9917252d4bce39c33863bd217c893fd8f7ee784506cbbb80386cb"
RAW_SHA = "2703d80fac9619d1caf8be53220eb829e23aeb5cbbd624b8b0ae6cd579b3e42a"
TARGETS = ("q_c_W", "q_c_minus_B_object_W", "N_W", "Q_2_W")
PREFIX_SHA = "94882b31174c97ec1bec149ef5356590d6a997c19375123da60da6538ffadc08"
PREFIX_HORIZONS = (6, 12, 24)
PREFIX_TARGETS = ("q_c_W", "N_W", "Q_2_W")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(content):
    return sha256(content).hexdigest()


def read(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        require(digest(raw) == expected, f"hash mismatch for {path}")
    return json.loads(raw)


def load_archive(archive):
    """Verify the fixed analytic certificate and the frozen input bytes it covers."""
    receipt = read(archive / "certificate.json")
    require(receipt["status"] == "VALIDATED_NUMERIC_BOUND", "missing numerical bound")
    prov = receipt["provenance"]
    numerical = {
        **receipt,
        "provenance": {k: v for k, v in prov.items() if k != "stability_lean_sha256"},
    }
    require(
        digest(
            json.dumps(
                numerical, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        )
        == NUMERICAL_RECEIPT_SHA,
        "numerical receipt differs",
    )
    frozen = read(MANIFEST, prov["checker_sha256"]["certificate-inputs.json"])
    require(
        all(
            prov[k] == frozen[k]
            for k in (
                "versions",
                "backend",
                "source_sha256",
                "candidate_sha256",
                "reconstruction_sha256",
            )
        ),
        "provenance",
    )
    for folder, table in (
        (ROOT, frozen["source_sha256"]),
        (MANIFEST.parent, prov["checker_sha256"]),
    ):
        for name, value in table.items():
            require(
                digest((folder / name).read_bytes()) == value, f"source mismatch {name}"
            )
    require(
        prov["stability_lean_sha256"]
        in (
            ARCHIVED_STABILITY_SHA,
            digest((HERE.parent / "numerics/ThermalStability.lean").read_bytes()),
        ),
        "stability theorem source mismatch",
    )
    reconstruction = (archive / "reconstruction.npz").read_bytes()
    require(
        digest(reconstruction) == frozen["reconstruction_sha256"],
        "Radau archive hash mismatch",
    )
    candidate = read(archive / "candidate.json")
    archived_rows = candidate["per_window"]
    windows = [r["window_s"] for r in archived_rows]
    temps = candidate["trajectory"]["diffrax_K"]
    times = candidate["trajectory"]["times_s"]
    require(
        len(times) == len(temps) == 55 and all(len(row) == 4 for row in temps),
        "trajectory shape",
    )
    require(
        len(windows) == len(set(map(tuple, windows))) == 26
        and all(len(w) == 2 for w in windows),
        "window shape",
    )
    powers = [[r["diffrax_W"][k] for k in TARGETS] for r in archived_rows]
    block = [
        *times,
        *(x for row in temps for x in row),
        *(x for row in windows for x in row),
        *(x for row in powers for x in row),
    ]
    require(
        digest(struct.pack(f"<{len(block)}d", *block)) == frozen["candidate_sha256"],
        "archived candidate bits differ",
    )
    return frozen, receipt, candidate, reconstruction


def audit(ledger_path, archive):
    frozen, _, candidate, _ = load_archive(archive)
    archived_rows = candidate["per_window"]
    windows = [r["window_s"] for r in archived_rows]
    powers = [[r["diffrax_W"][k] for k in TARGETS] for r in archived_rows]
    ledger = read(ledger_path, RETURNED_SHA)
    require(
        all(
            ledger[k] == frozen[k]
            for k in ("versions", "backend", "source_sha256", "candidate_sha256")
        ),
        "replayed candidate provenance",
    )
    require(ledger["window_s"] == windows, "window order differs")
    v = ledger["balance_fields"]
    require(
        len(v) == 14 and all(len(x) == 26 for x in v.values()),
        "returned ledger dimensions",
    )
    require(
        Counter(b - a for a, b in windows) == {6: 11, 12: 8, 24: 6, 54: 1},
        "window durations",
    )
    rows = []
    for i, (a, b) in enumerate(windows):
        binary = {k: float.fromhex(x[i]) for k, x in v.items()}
        require(all(math.isfinite(x) for x in binary.values()), "nonfinite ledger")
        projections = (
            binary["qc_w"],
            binary["qc_w"] - binary["e_b_object_j"] / binary["length_s"],
            binary["n_w"],
            binary["q2_w"],
        )
        require(
            struct.pack("<4d", *projections) == struct.pack("<4d", *powers[i]),
            f"published target bytes differ at row {i}",
        )
        d = {k: F(x) for k, x in binary.items()}
        duration = d["length_s"]
        require(duration == F(b) - F(a) and duration > 0, "window length")
        common = d["e_h_j"] + d["e_b_object_j"] - d["delta_h_object_j"]
        object_w = (common - d["e_qc_j"]) / duration
        total_w = (common + d["e_b2_j"] - d["e_q2_j"] - d["delta_h2_j"]) / duration
        result = {
            "returned_object_W": d["object_residual_w"],
            "returned_total_W": d["total_residual_w"],
            "exact_returned_ledger_object_W": object_w,
            "exact_returned_ledger_total_W": total_w,
            "object_evaluation_difference_W": d["object_residual_w"] - object_w,
            "total_evaluation_difference_W": d["total_residual_w"] - total_w,
        }
        rows.append({"window_s": [int(a), int(b)], **result})
    maxima = {}
    for key in rows[0].keys() - {"window_s"}:
        row = max(rows, key=lambda r: abs(r[key]))
        maxima[key] = {"abs_W": abs(row[key]), "window_s": row["window_s"]}
    for key, limit in (
        ("returned_object_W", F(9622, 10**18)),
        ("returned_total_W", F(2665, 10**17)),
        ("exact_returned_ledger_object_W", F(9585, 10**18)),
        ("exact_returned_ledger_total_W", F(2665, 10**17)),
        ("object_evaluation_difference_W", F(6662, 10**19)),
        ("total_evaluation_difference_W", F(6292, 10**19)),
    ):
        require(
            maxima[key]["abs_W"] <= limit < F(1, 10**6),
            f"{key} exceeds published bound",
        )
    return {
        "archive_numerical_receipt_sha256": NUMERICAL_RECEIPT_SHA,
        "returned_sha256": RETURNED_SHA,
        "candidate_sha256": frozen["candidate_sha256"],
        "count": len(rows),
        "maxima": maxima,
        "signed_per_window": rows,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("returned", type=Path)
    ap.add_argument("archive", type=Path)
    args = ap.parse_args()
    print(
        json.dumps(
            audit(args.returned, args.archive), sort_keys=True, indent=2, default=str
        )
    )
