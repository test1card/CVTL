"""Check the explicitly reduced balanced design and unmodified failure report."""

from pathlib import Path
import tempfile
from unittest import TestCase

from tools.virtual_experiment.vtn_campaign import laws, n1_screen as screen


class ScreenTest(TestCase):
    def test_nominal_first_with_both_rate_laws_removed_in_all_groups(self):
        controls = laws.build_laws({"law_id": f"F{i:03d}"} for i in range(256))
        cases = {name: {"scenario_id": name} for name in ("N", *(f"J{i}" for i in range(14)))}
        jobs, groups = screen.screen_jobs(cases, controls)
        allowed = {law["law_id"] for law in controls} - {"R06", "R24"}
        self.assertEqual(len({job["run_id"] for job in jobs}), 8580)
        self.assertEqual(len(groups), 30)
        self.assertEqual({job["scenario_private"]["scenario_id"] for job in jobs[:572]}, {"N"})
        self.assertTrue(all({job["law"]["law_id"] for job in group} == allowed for group in groups.values()))

    def test_unknown_qualification_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "q.json"
            path.write_text('{"passed": false}')
            with self.assertRaisesRegex(ValueError, "оригиналом"):
                screen.check_qualification(path, {})
