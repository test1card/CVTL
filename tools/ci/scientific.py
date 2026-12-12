"""One partition of the existing scientific CI. Run in the locked Python environment."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PYTHON = ROOT / "python"
# Slow files measured on Actions. Keep modules intact for module-scoped fixtures.
GROUPS = {
    "planner": ["adaptive_oed_m2_m4"],
    "physics": ["bucket2_physics_diagnostics"],
    "adaptive": [
        "adaptive_oed_m1", "adaptive_oed_m6", "adaptive_oed_certify",
        "adaptive_oed_aba_regressions", "adaptive_oed_pr25_regressions",
    ],
    "formal": ["formal_oed_audit", "formal_schedule_posterior"],
    "convergence": ["sciml_convergence", "ude"],
    "modular": ["sciml_modular", "differentiability"],
    "bayes": ["bayes_v2"],
}
BAYES_FILTER = "not double_likelihood_sbc and not round2_audit"


def partitions():
    allocated = set()
    suites = {}
    for name, modules in GROUPS.items():
        paths = [f"tests/test_{module}.py" for module in modules]
        for path in paths:
            if path in allocated or not (PYTHON / path).is_file():
                raise ValueError(f"Duplicate or missing test file: {path}")
            allocated.add(path)
        suites[name] = paths
    suites["bayes"] += ["-k", BAYES_FILTER]
    # Use pytest's default discovery for everything else, including new files.
    suites["remaining"] = [f"--ignore={path}" for path in sorted(allocated)]
    return suites


def main():
    suites = partitions()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=["matrix", "checks", *suites])
    parser.add_argument("--collect-only", action="store_true")
    args = parser.parse_args()
    if args.suite == "matrix":
        print(json.dumps(["checks", *suites]))
    elif args.suite == "checks":
        subprocess.run([
            sys.executable, "-B", "-m", "unittest", "tools/contact_flow/test_analyze.py",
            "tools/phase_b/test_cryodaq_check.py",
        ], cwd=ROOT, check=True)
        subprocess.run([
            "ruff", "check", "src", "tests", "../tools/phase_b/cryodaq_check.py",
            "../tools/phase_b/test_cryodaq_check.py", "../tools/ci/scientific.py",
        ], cwd=PYTHON, check=True)
    else:
        flags = ["--collect-only", "-q"] if args.collect_only else ["--durations=10"]
        return subprocess.call(
            ["pytest", "-p", "no:cacheprovider", *flags, *suites[args.suite]], cwd=PYTHON,
        )


if __name__ == "__main__":
    sys.exit(main())
