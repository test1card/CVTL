from collections import Counter
from datetime import datetime
from hashlib import sha256
from pathlib import Path
import json
import sys

import numpy as np
import protocol_pilot as pilot

base = Path.home() / ".local/share/cvtl-pilots"
calibration = json.loads((base / "expand.uJ8dlFqJ/base/calibration.json").read_text())
nominal = pilot.PilotModel(calibration, pilot.Scenario("nominal", 0), pilot.Protocol("F", "free"))
wanted = [("expand.uJ8dlFqJ", "WIDE_CORNER", 600)]
output = []
for job, stage, expected in wanted:
    p = base / job / "results"
    status = json.loads((p / "matrix-status.json").read_text())
    raw = (p / "matrix-manifest.json").read_bytes()
    assert sha256(raw).hexdigest() == status["manifest_sha256"]
    runs = {r["run_id"]: r for r in json.loads(raw)["runs"] if r["stage"] == stage}
    assert len(runs) == expected
    assert len(list((p / stage).glob("*/result.json"))) == expected
    for index, (run_id, factors) in enumerate(runs.items()):
        run = p / stage / run_id
        result = json.loads((run / "result.json").read_text())
        tr = result["trajectory"]
        estimates_path = run / "estimates.npz"
        if estimates_path.is_file():
            keys = ("Q2", "Q2_radius", "begin_s", "end_s", "delivery_s", "duration_s",
                    "quality", "stage2_bg_w")
            with np.load(estimates_path, allow_pickle=False) as archive:
                estimates = {name: archive[name] for name in keys}
        else:
            obs = pilot.load_arrays(run / "observations.npz")
            estimates = pilot.estimate_windows(obs, nominal)
        reference = pilot.load_arrays(run / "window_reference.npz")
        n = len(estimates.get("Q2", ()))
        assert len(reference.get("Q2", ())) == n
        if "begin_s" in reference:
            np.testing.assert_array_equal(reference["begin_s"], estimates["begin_s"])
            np.testing.assert_array_equal(reference["end_s"], estimates["end_s"])
        points = []
        if n:
            cell = reference["cell"]
            lower = pilot.EDGES[np.maximum(cell, 0)]
            valid = (estimates["quality"] & (abs(estimates["duration_s"] - 24) < 1e-7)
                     & reference["strict"] & (cell >= 0) & (lower >= 4) & (lower < 30)
                     & (estimates["delivery_s"] <= tr["stop_time_s"] + 1e-8)
                     & np.isfinite(estimates["Q2"]) & np.isfinite(reference["Q2"]))
            # Earliest usable 24 s window per true cold cell, without a power-error or budget gate.
            positions = np.flatnonzero(valid)
            positions = positions[np.argsort(estimates["delivery_s"][positions], kind="stable")]
            chosen = positions[np.sort(np.unique(cell[positions], return_index=True)[1])]
            for k in chosen:
                q_true = float(reference["Q2"][k])
                q_est = float(estimates["Q2"][k])
                correction = (float(factors["A2_factor"]) - 1.) * float(estimates["stage2_bg_w"][k])
                points.append(dict(cell=int(cell[k]), lower_k=float(lower[k]),
                                   begin_s=float(estimates["begin_s"][k]), end_s=float(estimates["end_s"][k]),
                                   q_true_w=q_true, q_est_w=q_est, error_w=q_est - q_true,
                                   error_with_known_A2_w=q_est + correction - q_true))
        output.append(dict(stage=stage, factors=factors, status=tr["status"],
                           stop_s=tr["stop_time_s"], coverage=sum(z["confirmed"] for z in result["coverage"]["end"]["Q2_supported"]["zones"] if z["zone"] in {"30–20","20–10","10–6","6–4.2","4.2–4"}), points=points))
        if (index + 1) % 100 == 0:
            print(f"{stage}: {index + 1}/{expected}", file=sys.stderr, flush=True)

current = {}
for job, rel in (("weekend.J7yzae46", "results/matrix-status.json"),
                 ("expand.uJ8dlFqJ", "results/matrix-status.json"),
                 ("steady-cont.bc3KlWKi", "continuation/continuation-status.json")):
    path = base / job / rel
    current[job] = json.loads(path.read_text())
p = base / "steady-cont.bc3KlWKi/continuation/plot-data.json"
continued = json.loads(p.read_text()) if p.is_file() else None
print(json.dumps(dict(captured=datetime.now().astimezone().isoformat(), rows=output,
                      states=current, continuation=continued), ensure_ascii=False, allow_nan=False))
