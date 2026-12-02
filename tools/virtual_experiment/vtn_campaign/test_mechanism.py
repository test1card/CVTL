"""The expanded campaign keeps its original comparison support and disk guard."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from tools.virtual_experiment.vtn_campaign import mechanism


class MechanismExpansionTests(TestCase):
    def test_all_remaining_paired_laws_and_no_nominal_duplicates(self):
        laws = [{"law_id": f"L{i}"} for i in range(51)]
        physics = {key: {"scenario_id": key} for key in
                   ("N", *(f"P{i}" for i in range(14)))}
        jobs = mechanism.design(laws, physics)
        self.assertEqual(len(jobs), 1428)
        self.assertEqual(len({job["run_id"] for job in jobs}), 1428)
        self.assertEqual(set(mechanism.run.blocks(jobs)), {
            f"P{i}-{seed}" for i in range(14) for seed in mechanism.run.SEEDS
        })
        self.assertEqual([job["law"] for job in jobs[:51]], laws)

    def test_qualification_is_exact_and_requires_all_pairs(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "qualification.json"
            report = {"software_identity": {"version": 1}, "passed": True,
                      "pairs": [{"passed": True}] * 8, "fixed_actuation_check": {"passed": True},
                      "observed_resource_max": {"export_bytes": 143357272}}
            path.write_text(json.dumps(report))
            self.assertEqual(mechanism.qualification_resources(path, {"version": 1}), 286714544)
            with self.assertRaises(ValueError):
                mechanism.qualification_resources(path, {"version": 2})
            report["pairs"].pop()
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                mechanism.qualification_resources(path, {"version": 1})
