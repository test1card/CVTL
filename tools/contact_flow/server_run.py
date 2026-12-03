#!/usr/bin/env python3
"""Self-contained Linux server entry for the CVTL first-trial A1 campaign.

Contract: RESOURCE_CONTRACT.md (24.11.2026) - <=32 logical CPUs and <=64 GiB, never
more than half of measured free, no wall timeout, own cgroup, no restart. The outer
call is `server_run.py --root CAMPAIGN --action a1|pilot|all`; it re-launches itself
inside one named systemd user service and the inner copy (--inside + env token) works.

No network, no lab instruments, no global toolchain: Rust comes from the bootstrap
archives into CAMPAIGN/local/toolchain via the official install.sh, crates from
vendor.tar.gz, NumPy/SciPy from the existing PYTHONPATH runtime. The runtime directory
is an import path only - it has no bin/python3, so Python is this interpreter.
"""
from __future__ import annotations

import argparse, hashlib, json, os, resource, shutil, subprocess, sys, threading, time
from pathlib import Path

INSIDE_ENV = "CVTL_SERVER_RUN_INSIDE"
GIB = 1024 ** 3
MAX_NEW, MAX_ROOT, FREE_FLOOR = 2 * GIB, 8 * GIB, 20 * GIB
MAX_CPUS, MAX_RAM = 32, 64 * GIB
PY_RUNTIME = "/home/rrandy/.local/share/cvtl-pilots/steady-cont.bc3KlWKi/runtime"
RUST_RELEASE = "1.94.1"
# Published dist hashes for the three allowed components, from this campaign's
# rust-components.json. Bootstrap-manifest hashes must agree with these; vendor is local.
RUST_ALLOWED = {
    "rustc-1.94.1-x86_64-unknown-linux-gnu.tar.xz":
        "0a6b16ca476461c6238f48efcb74a7aa08a3983e61adf587f208ba48504d87e1",
    "cargo-1.94.1-x86_64-unknown-linux-gnu.tar.xz":
        "03595624775204f80ff3a67986f69c8918e4cd311877ced635108888013a1e39",
    "rust-std-1.94.1-x86_64-unknown-linux-gnu.tar.xz":
        "74109ee2c19098f1d7122087dd338a8f643203b3ce678c9d58169db733e17a03",
}
COMPONENTS = ("rustc", "cargo", "rust-std")
PILOT_REL = "tools/contact_flow/pilot.py"
PLAN_REL = ".local/output/cvtl-first-trial-20261124/pilot-plan.json"


class MissingInterface(RuntimeError):
    """The worker pilot interface is not staged; nothing is run."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default


def resolve_campaign(root: Path) -> Path:
    """CAMPAIGN/ has source/; a bare staged source tree is accepted as CAMPAIGN/source."""
    if (root / "source").is_dir():
        return root
    if (root / "Cargo.toml").is_file() and (root / "Cargo.lock").is_file():
        return root.parent
    raise RuntimeError("--root must be the campaign directory holding source/ (got %s)" % root)


def find_manifest(campaign: Path, name: str) -> Path:
    for candidate in (campaign / name, campaign.parent / name, campaign / "source" / name):
        if candidate.is_file():
            return candidate
    raise RuntimeError("required manifest not found: %s (looked in %s)" % (name, campaign))


def allocation() -> dict:
    """Measure now; never exceed 32 CPU / 64 GiB nor half of what is free."""
    cores = len(os.sched_getaffinity(0))
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        key, _, rest = line.partition(":")
        if rest:
            mem[key] = int(rest.split()[0]) * 1024
    idle = 0.0
    for _ in range(2):
        a = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        time.sleep(1.0)
        b = [int(v) for v in Path("/proc/stat").read_text().splitlines()[0].split()[1:9]]
        idle = max(idle, cores * (b[3] - a[3]) / max(1, sum(b) - sum(a)))
    free_cores = max(0.0, min(idle, cores - os.getloadavg()[0]))
    cpus = int(min(MAX_CPUS, free_cores // 2, cores))
    ram = int(min(MAX_RAM, mem.get("MemAvailable", 0) // 2))
    if cpus < 1 or ram < GIB:
        raise RuntimeError("no permitted half-free allocation: %d cpus, %.1f GiB" % (cpus, ram / GIB))
    return {"cpus": cpus, "ram_bytes": ram, "affinity": sorted(os.sched_getaffinity(0))[:cpus],
            "measured_cores": cores, "measured_mem_available": mem.get("MemAvailable", 0),
            "half_free_cores": free_cores / 2, "half_mem_available": mem.get("MemAvailable", 0) / 2}


def measured_caps() -> tuple:
    cores = len(os.sched_getaffinity(0))
    mem = int(Path("/proc/meminfo").read_text().split("MemAvailable:")[1].split()[0]) * 1024
    return cores, mem


def verify_manifest(campaign: Path) -> list[str]:
    """Re-hash every entry of the stager's source-manifest.json {'files_sha256': {path: sha}}."""
    manifest = read_json(find_manifest(campaign, "source-manifest.json"), {}) or {}
    entries = manifest.get("files_sha256")
    if not isinstance(entries, dict) or not entries:
        raise RuntimeError("source-manifest.json has no non-empty files_sha256 map")
    bad = []
    for rel, expected in sorted(entries.items()):
        path = campaign / rel
        if not path.is_file() and (campaign / "source" / rel).is_file():
            path = campaign / "source" / rel  # entries may be relative to source/
        if not path.is_file():
            bad.append("missing:" + rel)
        elif sha256_file(path) != expected:
            bad.append("sha256:" + rel)
    return bad


def bootstrap_pins(campaign: Path) -> dict:
    """Rust archives must equal the hardcoded published hash AND the server manifest entry.

    The server bootstrap manifest is {'files_sha256': {basename: sha}, 'rust_release': ...};
    the vendor archive is pinned by that manifest only, since it is produced locally.
    """
    manifest = read_json(find_manifest(campaign, "bootstrap-manifest.json"), {}) or {}
    listed = manifest.get("files_sha256")
    if not isinstance(listed, dict) or not listed:
        raise RuntimeError("bootstrap-manifest.json has no non-empty files_sha256 map")
    if str(manifest.get("rust_release", "")) != RUST_RELEASE:
        raise RuntimeError("bootstrap-manifest rust_release is %r, expected %s"
                           % (manifest.get("rust_release"), RUST_RELEASE))
    pins = {}
    for name, published in RUST_ALLOWED.items():
        entry = listed.get(name)
        if entry is None:
            raise RuntimeError("bootstrap-manifest does not pin %s" % name)
        if entry != published:
            raise RuntimeError("bootstrap-manifest hash for %s is not the published Rust 1.94.1 hash" % name)
        pins[name] = (campaign / "bootstrap" / name, published, published)
    vendor = [k for k in listed if k.endswith("vendor.tar.gz")]
    if len(vendor) != 1:
        raise RuntimeError("bootstrap-manifest must pin exactly one vendor.tar.gz")
    pins["vendor"] = (campaign / "bootstrap" / vendor[0], listed[vendor[0]], None)
    # Nothing may be installed that is not one of the three components plus the bundle.
    for extra in set(listed) - set(RUST_ALLOWED) - {vendor[0]}:
        if not extra.endswith(".json"):
            raise RuntimeError("bootstrap-manifest pins an unallowed archive: %s" % extra)
    return pins


def check_bootstrap(pins: dict) -> dict:
    report = {}
    for name, (path, expected, published) in pins.items():
        if not path.is_file():
            raise RuntimeError("bootstrap archive missing: %s" % path)
        actual = sha256_file(path)
        if expected and actual != expected:
            raise RuntimeError("bootstrap sha256 mismatch for %s" % path.name)
        if published and actual != published:
            raise RuntimeError("bootstrap published-hash allowlist mismatch for %s" % path.name)
        report[name] = {"file": path.name, "sha256": actual, "pinned": True}
    return report


def check_platform() -> dict:
    machine = os.uname().machine
    if machine != "x86_64":
        raise RuntimeError("queue is Linux x86_64 only, this host is %s" % machine)
    libstd = next((p for p in ("/lib/x86_64-linux-gnu/libstdc++.so.6",
                               "/usr/lib/x86_64-linux-gnu/libstdc++.so.6") if Path(p).exists()), None)
    if libstd is None:
        raise RuntimeError("x86_64 libstdc++ runtime missing; no package install is attempted")
    return {"machine": machine, "libstdcxx": libstd, "glibc": os.confstr("CS_GNU_LIBC_VERSION")}


def require_linger() -> dict:
    """Read the user manager's Linger state; never enable it from a compute job."""
    user = os.environ.get("USER") or os.environ.get("LOGNAME") or ""
    if not user:
        raise RuntimeError("USER is unset; cannot prove the systemd user manager survives SSH exit")
    out = subprocess.run(["loginctl", "show-user", user, "-p", "Linger"],
                         capture_output=True, text=True, timeout=20).stdout.strip()
    if out != "Linger=yes":
        raise RuntimeError("systemd user lingering is not enabled for %s (%r); get it enabled on "
                           "serv2 before the RUN - this job does not change global login state" % (user, out))
    return {"user": user, "linger": out, "changed_by_this_job": False}


def install_toolchain(campaign: Path, pins: dict) -> dict:
    """Official install.sh into CAMPAIGN/local/toolchain; rustc, cargo, std only, no root/network."""
    local, toolchain = campaign / "local", campaign / "local" / "toolchain"
    complete = all((toolchain / p).is_file() for p in ('bin/cargo','bin/rustc')) and bool(list((toolchain/'lib/rustlib').glob('*/lib/libstd-*.rlib')))
    for name in (() if complete else COMPONENTS):
        archive = next(p for n, p in pins.items() if n.startswith(name + "-"))
        stage = local / "bootstrap-extract" / name
        if not stage.is_dir():
            stage.mkdir(parents=True)
            subprocess.run(["tar", "-xJf", str(archive[0]), "-C", str(stage)], check=True)
        found = sorted(stage.glob("*/install.sh"))
        if len(found) != 1:
            raise RuntimeError("expected one install.sh in %s, found %d" % (archive[0].name, len(found)))
        component = (found[0].parent / "components").read_text().strip()
        expected_component = "rust-std-x86_64-unknown-linux-gnu" if name == "rust-std" else name
        if component != expected_component:
            raise RuntimeError("unexpected official archive component: " + component)
        subprocess.run([str(found[0]), "--prefix=" + str(toolchain), "--disable-ldconfig",
                        "--without=rust-docs", "--components=" + component],
                       check=True, cwd=str(found[0].parent),
                       env={**os.environ, "RUSTUP_HOME": str(local / "rustup")})
    for needed in ("bin/rustc", "bin/cargo"):
        if not (toolchain / needed).is_file():
            raise RuntimeError("toolchain incomplete: %s missing" % needed)
    if not list((toolchain / "lib" / "rustlib").glob("*/lib/libstd-*.rlib")):
        raise RuntimeError("toolchain incomplete: rust-std rlib missing")
    # rustc/std include mandatory COPYRIGHT and licence files under doc/rust.
    # The installed COMPONENT registry, not that directory name, identifies docs.
    docs = (toolchain / "share" / "doc" / "rust").exists()
    installed=(toolchain/'lib/rustlib/components').read_text().splitlines()
    if set(installed)!={'rustc','cargo','rust-std-x86_64-unknown-linux-gnu'}:
        raise RuntimeError('unexpected installed Rust component: '+repr(installed))
    vendor = local / "vendor"
    if not vendor.is_dir():
        vendor.mkdir(parents=True)
        subprocess.run(["tar", "-xzf", str(pins["vendor"][0]), "-C", str(vendor), "--strip-components=1"],
                       check=True)
    cargo_home = local / "cargo-home"
    cargo_home.mkdir(parents=True, exist_ok=True)
    (cargo_home / "config.toml").write_text(
        '[source.crates-io]\nreplace-with = "vendored-sources"\n\n'
        '[source.vendored-sources]\ndirectory = "%s"\n\n[net]\noffline = true\n' % vendor)
    version = lambda exe: subprocess.run([str(toolchain / "bin" / exe), "--version"],
                                         capture_output=True, text=True).stdout.strip()
    return {"reused": complete, "prefix": str(toolchain), "components": installed,
            "rustc": version("rustc"), "cargo": version("cargo"), "docs_dir": docs,
            "vendor": str(vendor), "cargo_home": str(cargo_home)}


def campaign_env(campaign: Path, runtime: Path, alloc: dict) -> dict:
    toolchain = campaign / "local" / "toolchain"
    env = dict(os.environ)
    env.update({
        "PATH": "%s/bin:%s" % (toolchain, env.get("PATH", "/usr/bin:/bin")),
        "CARGO_HOME": str(campaign / "local" / "cargo-home"),
        "CARGO_TARGET_DIR": str(campaign / "build"), "CARGO_NET_OFFLINE": "true",
        "RUSTUP_HOME": str(campaign / "local" / "rustup"),
        "RUSTUP_TOOLCHAIN": RUST_RELEASE + "-x86_64-unknown-linux-gnu",
        "PYTHONPATH": "%s:%s" % (runtime, campaign / "source"),
        "PYTHONDONTWRITEBYTECODE": "1", "PYTHON": sys.executable,
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1", "RAYON_NUM_THREADS": str(alloc["cpus"]),
        "CUDA_VISIBLE_DEVICES": "", "GPU_COUNT": "0"})
    return env


def log_run(out: Path, name: str, argv: list, env: dict, cwd: Path) -> dict:
    """One leaf command; full output in output/newleaf/<name>.log."""
    logs = out / "newleaf"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / (name + ".log")
    before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    start = time.monotonic()
    with log.open("wb") as fh:
        done = subprocess.run(argv, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(cwd))
    after = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return {"name": name, "argv": argv, "exit_code": done.returncode,
            "wall_s": round(time.monotonic() - start, 6),
            "maxrss_bytes": int(max(after, before) * 1024), "maxrss_scope": "children_cumulative_max",
            "log": str(log.relative_to(out.parent))}


def status_write(campaign: Path, action: str, entry: dict) -> dict:
    """Atomic jobstatus keyed by the action hash; a completed entry is never re-run."""
    path = campaign / "output" / "jobstatus.json"
    state = read_json(path, {"schema_version": 2, "actions": {}}) or {"schema_version": 2, "actions": {}}
    key = hashlib.sha256(action.encode()).hexdigest()[:16]
    state["actions"][key] = {**entry, "action": action, "updated_epoch": time.time()}
    write_json(path, state)
    return state["actions"][key]


def guard_trip(campaign: Path, out: Path, trips: list, unit: str, stop: threading.Event) -> None:
    """30 s guard on outputs/root/disk; stops only our own unit."""
    while not stop.wait(30):
        event = {"epoch": time.time(),
                 "output_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
                 "root_bytes": sum(p.stat().st_size for p in campaign.rglob("*") if p.is_file()),
                 "free_bytes": shutil.disk_usage(out).free}
        if (event["output_bytes"] > MAX_NEW or event["root_bytes"] > MAX_ROOT
                or event["free_bytes"] < FREE_FLOOR):
            trips.append(event)
            subprocess.run(["systemctl", "--user", "stop", unit], capture_output=True, timeout=30)
            return
        write_json(out / "guard.json", {"last": event, "trips": trips})


def pilot_interface(campaign: Path, runtime: Path) -> list[str]:
    """Worker owns pilot.py; without a declared --plan CLI nothing runs.

    python3 goes first so a read-only chmod 0444 pilot.py is still runnable; the plan
    is passed explicitly and the run directory comes from the plan/worker contract.
    """
    pilot, plan = campaign / "source" / PILOT_REL, campaign / "source" / PLAN_REL
    if not pilot.is_file():
        raise MissingInterface("source/%s is absent; the pilot worker interface is not available" % PILOT_REL)
    if not plan.is_file():
        raise MissingInterface("source/%s is absent; pilot inputs are not staged" % PLAN_REL)
    probe = subprocess.run([sys.executable, "-B", str(pilot), "--help"],
                           capture_output=True, text=True, timeout=60,
                           env={**os.environ, "PYTHONPATH": "%s:%s" % (runtime, campaign / "source")})
    if probe.returncode != 0:
        raise MissingInterface("source/%s --help exited %d: %s"
                               % (PILOT_REL, probe.returncode, probe.stderr.strip()[-200:]))
    if "--plan" not in probe.stdout:
        raise MissingInterface("source/%s --help does not declare --plan; interface undecided" % PILOT_REL)
    argv = [sys.executable, "-B", str(pilot), "--plan", str(plan)]
    if "--output" in probe.stdout:
        argv += ["--output", str(campaign / "output" / "pilot")]
    return argv


def a1_steps(python: str, campaign: Path) -> list:
    out = campaign / "output"
    cargo = str(campaign / "local" / "toolchain" / "bin" / "cargo")

    def cmd(sub, *args):
        # flags go before any `--` passthrough, so they reach cargo, not the example
        return [cargo, sub, "--locked", "--offline", *args]

    return [
        ("py_windows", [python, "-B", "-m", "unittest", "tools.virtual_experiment.vtn_v3.test_windows"], {}),
        ("contact_flow_tests", [python, "-B", "-m", "unittest", "tools.contact_flow.test_analyze"], {}),
        ("local_5K_control", [python, "-B", "-m", "tools.contact_flow.local_5k", "--output",str(out/"local-5K")], {}),
        ("boundary_conditioned_information", [python, "-B", "-m", "tools.contact_flow.boundary_information", "--output",str(out/"local-5K-boundary")], {}),
        ("missing_part_sensitivity", [python, "-B", "-m", "tools.contact_flow.missing_part_sensitivity", "--catalog","data/materials/nist.csv", "--output",str(out/"material-sensitivity")], {}),
        ("phase_b_measure", [python, "-B", "tools/phase_b/measure.py",
                             "tools/phase_b/example-meta.json", "tools/phase_b/example-ticks.csv"], {}),
        ("example_m9_test", cmd("test", "-p", "cvtl-cli", "--example", "m9_a1_acceptance"), {}),
        ("example_m9_release", cmd("run", "--release", "-p", "cvtl-cli", "--example",
                                   "m9_a1_acceptance", "--", str(out / "linux-a1")), {}),
        ("cooldown_142s", cmd("run", "--release", "-p", "cvtl-cli", "--example",
                              "a1_virtual_experiment_nominal", "--", str(out / "cooldown")), {}),
        ("restart", cmd("test", "-p", "cvtl-daemon", "--test", "operator_http",
                        "process_restart_requires_new_arm_and_start"),
         {"CVTL_M9_RESTART_EVIDENCE_DIR": str(out / "restart")}),
        ("workspace_tests", cmd("test", "--workspace"), {}),
        # cargo build is the only thing that makes a release binary; run it through cargo.
        ("replay_cooldown", cmd("run", "--release", "--bin", "cvtl-cli", "--",
                                "replay", str(out / "cooldown" / "run-01")), {}),
        ("contact_flow_rehearsal", [python, "-B", "-m", "tools.contact_flow.rehearsal", "--run",
                                     str(out / "cooldown"), "--output", str(out / "flow-rehearsal")], {}),
    ]


def run_a1(campaign: Path, alloc: dict, runtime: Path, out: Path) -> dict:
    env = campaign_env(campaign, runtime, alloc)
    steps, failed = [], None
    for name, argv, extra in a1_steps(env["PYTHON"], campaign):
        checkpoint = out / "newleaf" / (name + ".completed.json")
        prior = read_json(checkpoint)
        if prior is not None:
            if prior.get("argv") != argv or prior.get("exit_code") != 0:
                raise RuntimeError("incompatible completed leaf: " + name)
            steps.append({**prior, "reused_completed": True})
            continue
        step = log_run(out, name, argv, {**env, **extra}, campaign / "source")
        steps.append(step)
        if step["exit_code"] != 0:
            failed = step
            break
        write_json(checkpoint, step)
    return {"steps": steps, "failed": failed}


def children_alive() -> list[int]:
    """Live direct children of this process, measured from /proc."""
    me, found = os.getpid(), []
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                fields = (entry / "stat").read_text().split()
                if int(fields[3]) == me and fields[2] not in ("Z", "X"):
                    found.append(int(entry.name))
            except (OSError, IndexError, ValueError):
                continue
    return found


def finish(campaign: Path, receipt: dict, trips: list) -> int:
    try:
        after = verify_manifest(campaign)
    except Exception as exc:
        after = ["manifest-error:" + str(exc)[:120]]
    try:
        alive = children_alive()
    except Exception:
        alive = []  # /proc unavailable (non-Linux dry run): no child can be proven either way
    receipt.update(finished_epoch=time.time(), source_unchanged=not after, source_diff=after[:5],
                   guard_trips=trips, restart_policy="no", workers_stopped=not alive,
                   own_children_alive=alive, child_probe="proc" if alive or Path("/proc").is_dir() else "unavailable")
    write_json(campaign / "output" / "shutdown-receipt.json", receipt)
    return 0 if receipt.get("state") == "completed" and not after else 1


def inside(root: Path, action: str, runtime: Path, unit: str) -> int:
    campaign = resolve_campaign(root)
    out = campaign / "output"
    out.mkdir(parents=True, exist_ok=True)
    receipt = {"schema_version": 2, "action": action, "unit": unit, "state": "running",
               "started_epoch": time.time(), "wall_timeout": None, "campaign": str(campaign),
               "infrastructure_runner_sha256":sha256_file(Path(__file__)),
               "source_manifest_sha256":sha256_file(campaign/'source-manifest.json')}
    trips, stop = [], threading.Event()
    try:
        contract = read_json(out / "resource-contract.json", {}) or {}
        alloc = {"cpus": int(contract.get("cpus", 0)), "ram_bytes": int(contract.get("ram_bytes", 0)),
                 "affinity": [int(x) for x in contract.get("affinity", [])]}
        cores, mem = measured_caps()
        if (alloc["cpus"] < 1 or alloc["cpus"] > min(MAX_CPUS, cores)
                or alloc["ram_bytes"] < GIB or alloc["ram_bytes"] > min(MAX_RAM, mem)):
            raise RuntimeError("signed allocation %r is not available now (%d cores, %.1f GiB free)"
                               % (alloc, cores, mem / GIB))
        receipt["allocation"] = alloc
        if not (campaign / "source" / "Cargo.lock").is_file():
            raise RuntimeError("source/Cargo.lock is absent; --locked cannot create it")
        bad = verify_manifest(campaign)
        if bad:
            raise RuntimeError("source manifest mismatch before work: %s" % ", ".join(bad[:5]))
        pins = bootstrap_pins(campaign)
        report = check_bootstrap(pins)
        platform = check_platform()
        linger = require_linger()
        if shutil.disk_usage(out).free < FREE_FLOOR:
            raise RuntimeError("free disk below the 20 GiB floor before work")
        # Guard first: the 8 GiB root ceiling must cover the build, not start after it.
        receipt["guard"] = {"max_new_output_bytes": MAX_NEW, "max_root_bytes": MAX_ROOT,
                            "free_floor_bytes": FREE_FLOOR, "interval_s": 30,
                            "started_before_toolchain": True}
        threading.Thread(target=guard_trip, args=(campaign, out, trips, unit, stop), daemon=True).start()
        write_json(out / "preflight.json", {"platform": platform, "bootstrap": report,
                                            "allocation": alloc, "linger": linger,
                                            "source_manifest": "verified", "phase": "before_toolchain"})
        toolchain = install_toolchain(campaign, pins)
        subprocess.run(["chmod", "-R", "a-w", str(campaign / "source")], check=True)
        write_json(out / "preflight.json", {"platform": platform, "bootstrap": report,
                                            "allocation": alloc, "linger": linger, "toolchain": toolchain,
                                            "source_manifest": "verified", "read_only_source": True})
        receipt.update(preflight=True, toolchain=toolchain.get("rustc", ""))
        states = read_json(out / "jobstatus.json", {"actions": {}})["actions"]
        a1_key = hashlib.sha256(b"a1").hexdigest()[:16]
        pilot_key = hashlib.sha256(b"pilot").hexdigest()[:16]
        a1_completed = states.get(a1_key, {}).get("state") == "completed"
        pilot_completed = states.get(pilot_key, {}).get("state") == "completed"
        if a1_completed:
            receipt["a1_reused_completed"] = True
        if action in ("a1", "all") and not a1_completed:
            if action == "all":
                pilot_interface(campaign, runtime)  # fail before any work: `all` is never invalid
            status_write(campaign, "a1", {"state": "running", "unit": unit})
            run = run_a1(campaign, alloc, runtime, out)
            receipt["a1"] = run
            if run["failed"]:
                name = run["failed"]["name"]
                receipt.update(state="failed", failure=name)
                status_write(campaign, "a1", {"state": "failed", "failure": name})
                tail = (out / "newleaf" / (name + ".log")).read_text(errors="replace")[-4000:]
                # A word 'replay' elsewhere in a workspace log is not evidence
                # of a floating-point mismatch. Keep failure and cause distinct.
                receipt['scientific_verdict']='incomplete_replay_requires_diagnosis' if name=='replay_cooldown' else 'failed_leaf_requires_diagnosis'
                return finish(campaign, receipt, trips)
            status_write(campaign, "a1", {"state": "completed", "unit": unit,
                                          "steps": [s["name"] for s in run["steps"]]})
        if pilot_completed:
            receipt["pilot_reused_completed"] = True
        if action in ("pilot", "all") and not pilot_completed:
            argv = pilot_interface(campaign, runtime)
            status_write(campaign, "pilot", {"state": "running", "unit": unit})
            step = log_run(out, "pilot", argv, campaign_env(campaign, runtime, alloc), campaign / "source")
            receipt["pilot"] = step
            if step["exit_code"] != 0:
                receipt.update(state="failed", failure="pilot")
                status_write(campaign, "pilot", {"state": "failed", "exit_code": step["exit_code"]})
                return finish(campaign, receipt, trips)
            status_write(campaign, "pilot", {"state": "completed", "unit": unit})
        receipt["state"] = "completed"
        return finish(campaign, receipt, trips)
    except MissingInterface:
        raise
    except Exception as exc:  # never leave a raw traceback or an orphan behind
        receipt.update(state="failed", error="%s: %s" % (type(exc).__name__, exc))
        return finish(campaign, receipt, trips)
    finally:
        stop.set()


def dummy_group_kill_proof(campaign: Path, alloc: dict, unit: str) -> dict:
    """A 3 s service must die with its child while unrelated work is untouched."""
    out = campaign / "output"
    proof_path = out / "dummy-kill-proof.json"
    probe = ("import json,os,subprocess,time\n"
             "child=subprocess.Popen(['/usr/bin/sleep','60'])\n"
             "cg=open('/proc/self/cgroup').read().strip()\n"
             "mem=open('/sys/fs/cgroup'+cg.split(':',2)[2]+'/memory.max').read().strip()\n"
             "json.dump({'pid':os.getpid(),'child':child.pid,'cgroup':cg,'memory_max':mem,"
             "'affinity':sorted(os.sched_getaffinity(0))},open(%r,'w'))\n"
             "time.sleep(60)\n" % str(proof_path))
    unrelated = subprocess.Popen(["/usr/bin/sleep", "25"])
    dummy = unit.replace(".service", "-killtest.service")
    argv = ["systemd-run", "--user", "--quiet", "--wait", "--unit=" + dummy,
            "--property=AllowedCPUs=" + ",".join(map(str, alloc["affinity"])),
            "--property=CPUQuota=%d%%" % (alloc["cpus"] * 100),
            "--property=MemoryMax=%d" % alloc["ram_bytes"], "--property=MemorySwapMax=0",
            "--property=RuntimeMaxSec=3", "--property=KillMode=control-group",
            "--property=Restart=no", sys.executable, "-c", probe]
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=120)
        record = read_json(proof_path, {}) or {}
        alive = lambda pid: (Path("/proc") / str(pid) / "stat").exists() and \
            (Path("/proc") / str(pid) / "stat").read_text().split()[2] not in ("Z", "X")
        proof = {"unit": dummy, "main_unit": unit, "exit_code": result.returncode,
                 "stderr": result.stderr.strip()[-400:],
                 "parent_stopped": bool(record) and not alive(record.get("pid", -1)),
                 "child_stopped": bool(record) and not alive(record.get("child", -1)),
                 "unrelated_control_alive": unrelated.poll() is None,
                 "memory_max": record.get("memory_max"), "cgroup": record.get("cgroup")}
        proof["passed"] = (proof["parent_stopped"] and proof["child_stopped"]
                           and proof["unrelated_control_alive"] and result.returncode != 0)
    finally:
        subprocess.run(["systemctl", "--user", "reset-failed", dummy], capture_output=True, timeout=20)
        unrelated.terminate()
        unrelated.wait(timeout=10)
    write_json(proof_path, proof)
    if not proof["passed"]:
        raise RuntimeError("3 s group-kill proof failed: %s" % proof)
    return proof


def launch(root: Path, action: str, runtime: Path) -> int:
    campaign = resolve_campaign(root)
    out = campaign / "output"
    out.mkdir(parents=True, exist_ok=True)
    state = {"schema_version": 2, "action": action, "state": "not_started",
             "campaign": str(campaign), "started_epoch": time.time()}
    try:
        previous = read_json(out / "shutdown-receipt.json", {}) or {}
        if previous.get("state") == "completed" and previous.get("action") == action:
            print(json.dumps({"already_completed": True, "receipt": str(out / "shutdown-receipt.json")}))
            return 0
        if action in ("pilot", "all"):
            pilot_interface(campaign, runtime)  # fail before launching: pilot/all are never half-valid
        alloc = allocation()
        if shutil.disk_usage(campaign).free < FREE_FLOOR:
            raise RuntimeError("free disk below the 20 GiB floor")
        bad = verify_manifest(campaign)
        if bad:
            raise RuntimeError("source manifest mismatch before launch: %s" % ", ".join(bad[:5]))
        pins = bootstrap_pins(campaign)
        state["bootstrap"] = check_bootstrap(pins)
        state["platform"] = check_platform()
        state["linger"] = require_linger()
        ident = hashlib.sha256(str(campaign.resolve()).encode() + action.encode()+sha256_file(Path(__file__)).encode()+sha256_file(campaign/'source-manifest.json').encode()).hexdigest()[:10]
        unit = "cvtl-firsttrial-%s.service" % ident
        counter = campaign / "local" / "run" / "launches.json"
        history = read_json(counter, {"launches": []}) or {"launches": []}
        for item in [i for i in history["launches"] if i.get("state") == "running"]:
            if subprocess.run(["systemctl", "--user", "is-active", "--quiet", item["unit"]]).returncode == 0:
                raise RuntimeError("another launch of this campaign is still running: %s" % item["unit"])
            item["state"] = "stale"
        write_json(out / "resource-contract.json", {
            "status": "owner-contract-24.11.2026", "unit": unit, "action": action,
            "cpus": alloc["cpus"], "ram_bytes": alloc["ram_bytes"], "affinity": alloc["affinity"],
            "cpu_quota_percent": alloc["cpus"] * 100, "swap": 0, "gpu": 0,
            "half_actual": {"cores": alloc["half_free_cores"], "mem_bytes": alloc["half_mem_available"]},
            "wall_timeout": None, "runtime_max_sec": "infinity", "restart": "no",
            "max_new_output_bytes": MAX_NEW, "max_root_bytes": MAX_ROOT, "free_floor_bytes": FREE_FLOOR,
            "grant_basis": "RESOURCE_CONTRACT.md: <=32 CPU / <=64 GiB, no more than half measured free"})
        proof = dummy_group_kill_proof(campaign, alloc, unit)
        history["launches"].append({"unit": unit, "action": action, "state": "running",
                                    "started_epoch": time.time(), "cpus": alloc["cpus"],
                                    "ram_bytes": alloc["ram_bytes"]})
        write_json(counter, history)
        argv = ["systemd-run", "--user", "--quiet", "--wait", "--pipe", "--collect", "--unit=" + unit,
                "--property=AllowedCPUs=" + ",".join(map(str, alloc["affinity"])),
                "--property=CPUQuota=%d%%" % (alloc["cpus"] * 100),
                "--property=MemoryMax=%d" % alloc["ram_bytes"],
                "--property=MemoryHigh=%d" % int(alloc["ram_bytes"] * 0.85),
                "--property=MemorySwapMax=0", "--property=Restart=no",
                "--property=RuntimeMaxSec=infinity", "--property=KillMode=control-group",
                "--property=TimeoutStopSec=20", "--setenv=%s=%s" % (INSIDE_ENV, ident),
                sys.executable, str(Path(__file__).resolve()), "--root", str(campaign),
                "--action", action, "--inside", "--unit", unit, "--python-runtime", str(runtime)]
        code = subprocess.call(argv)
        after = subprocess.run(["systemctl", "--user", "show", unit, "--property=ActiveState,ControlGroup"],
                               capture_output=True, text=True, timeout=30).stdout
        receipt = read_json(out / "shutdown-receipt.json", {}) or {}
        receipt.update(launch_exit_code=code, unit_after=after.strip(),
                       no_own_processes="ActiveState=active" not in after,
                       dummy_kill_proof=proof, automatic_restart=False, launched_by="server_run.py")
        write_json(out / "shutdown-receipt.json", receipt)
        for item in history["launches"]:
            if item["unit"] == unit:
                item.update(state="finished" if code == 0 else "failed", finished_epoch=time.time())
        write_json(counter, history)
        return code
    except MissingInterface as exc:
        write_json(out / "pilot-interface.json", {"state": "missing", "detail": str(exc), "ran": False})
        state.update(state="not_started", error=str(exc), pilot_interface="missing")
        write_json(out / "shutdown-receipt.json", state)
        print("pilot interface unavailable: %s" % exc, file=sys.stderr)
        return 3
    except Exception as exc:
        state.update(state="not_started", error="%s: %s" % (type(exc).__name__, exc))
        write_json(out / "shutdown-receipt.json", state)
        print("launch refused: %s" % state["error"], file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="CVTL first-trial campaign server entry")
    parser.add_argument("--root", required=True, help="campaign directory holding source/ and bootstrap/")
    parser.add_argument("--action", choices=("a1", "pilot", "all"), required=True)
    parser.add_argument("--python-runtime", default=PY_RUNTIME,
                        help="PYTHONPATH-only runtime with NumPy/SciPy (no bin/python3 needed)")
    parser.add_argument("--inside", action="store_true", help="run inside the already launched unit")
    parser.add_argument("--unit", default="", help="own unit name, set by the launcher")
    args = parser.parse_args()
    if not sys.platform.startswith("linux"):
        parser.error("this server entry runs only on the Linux A1 queue (x86_64)")
    root, runtime = Path(args.root).resolve(), Path(args.python_runtime).resolve()
    if not root.is_dir():
        parser.error("--root is not a directory: %s" % root)
    if not runtime.is_dir():
        parser.error("--python-runtime is not a directory: %s" % runtime)
    try:
        if args.inside:
            if not os.environ.get(INSIDE_ENV):
                raise RuntimeError("--inside requires the launcher environment token")
            if not args.unit.endswith(".service"):
                raise RuntimeError("--inside requires the own unit name")
            return inside(root, args.action, runtime, args.unit)
        return launch(root, args.action, runtime)
    except Exception as exc:  # last resort: a receipt, never a bare traceback
        campaign = root
        try:
            campaign = resolve_campaign(root)
        except Exception:
            pass
        out = campaign / "output"
        out.mkdir(parents=True, exist_ok=True)
        write_json(out / "shutdown-receipt.json", {"schema_version": 2, "action": args.action,
                                                   "state": "not_started", "campaign": str(campaign),
                                                   "error": "%s: %s" % (type(exc).__name__, exc)})
        print("refused: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
