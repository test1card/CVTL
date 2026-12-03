import json

import numpy as np

from cvtl_v2._oed_parity import NODES, compare_frozen, estimate_layouts
from cvtl_v2.materials import load_nist
from cvtl_v2.oed import LAYOUTS


def test_public_multipart_layouts_before_reference(tmp_path):
    times = np.arange(49, dtype=float)
    assembly = (0.20, 0.35, 0.422, 2.2, 0.01, 0.01)
    material = load_nist("ofhc_rrr100")
    layouts = {k: LAYOUTS[k] for k in ("cu_top", "cu_top+cu_bot", "cu_top+cu_mid+cu_bot", "all_4")}
    jumps = (10.0, 25.0)
    p = 2.5 * ((times >= jumps[0]) & (times < jumps[1]))
    t2 = 10.0 - 0.03 * times
    estimates_path = tmp_path / "estimates.json"
    truth_path = tmp_path / "truth-reference.json"
    for spread in (0, 1):
        temperatures = (12.0 - 0.06 * times)[:, None] + spread * (
            np.sin(times[:, None] / 18) * np.arange(len(NODES))[None, :] / 4)
        estimates = estimate_layouts(times, temperatures, t2, p, assembly, "test", layouts, stride=6)
        estimates_path.write_text(json.dumps(estimates), encoding="utf-8")
        h = temperatures[:, 0] * assembly[3] + np.asarray(material.specific_enthalpy(
            temperatures[:, 1:])) @ np.array(assembly[:3])
        b = times * 0.13
        eh = np.r_[0, np.cumsum(p[:-1])]
        truth_path.write_text(json.dumps({"times_s": times.tolist(), "E_B_J": b.tolist(),
                                         "E_qc_J": (eh + b - h + h[0]).tolist()}), encoding="utf-8")
        rows = list(compare_frozen(estimates_path, truth_path, jumps))
        errors = {name: max(abs(r["correction_mW"]) for r in rows if r["layout"] == name)
                  for name in layouts}
        print(f"multipart max correction (mW), gradient case {spread}: {errors}")
        assert any(row["front"] for row in rows) and any(not row["front"] for row in rows)
        assert errors["all_4"] < 1e-8
        if spread:
            assert all(errors[layout] > 0.1 for layout in layouts if layout != "all_4")
        else:
            assert max(errors.values()) < 1e-8
