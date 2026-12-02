"""Preserve exact N2 admissions and ranking inputs when payloads are archived."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from tempfile import NamedTemporaryFile

try:
    from .n2_archive_paths import MAC_BASES, final_archive
except ImportError:
    from n2_archive_paths import MAC_BASES, final_archive

from tools.virtual_experiment.vtn_v3 import run


LIVE_ROOT = Path("/mnt/disk3/cvtl-v3-post-n1-numerics.6tT9xzXC/results/N2")
LIVE_SHA = "2d089fc0c22db6ef10f4863eab83722cf28a90c0cad1e6760fe63ce3336e0e7a"
SPOOL_ROOT = PurePosixPath("/home/work/.local/share/cvtl-n2-spool")
HOMEDATA = PurePosixPath("/Volumes/HomeData")
N2_HOMEDATA = PurePosixPath(MAC_BASES[0])
OFFLOAD = "offloaded"
KEPT = {"summary.json", "checksums.sha256"}
_COMPONENT = re.compile(r"[A-Za-z0-9_+.-]+")
_DIGEST = re.compile(r"[a-f0-9]{64}")


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def manifest_digest(value):
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def safe_name(name):
    if not isinstance(name, str) or not _COMPONENT.fullmatch(name) or name in (".", ".."):
        raise ValueError(f"Небезопасное имя в архиве N2: {name!r}")
    return name


def safe_path(name):
    path = PurePosixPath(name)
    if path.is_absolute() or path.as_posix() != name or not path.parts:
        raise ValueError(f"Небезопасный путь в архиве N2: {name!r}")
    for part in path.parts:
        safe_name(part)
    return path


def file_record(path):
    if path.resolve(strict=True) != path:
        raise ValueError(f"Необычный путь файла N2: {path}")
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Ожидается обычный файл N2: {path}")
    return [info.st_size, run.digest(path)]


def read_series(root):
    if root.resolve(strict=True) != root:
        raise ValueError(f"Необычный путь серии N2: {root}")
    manifest_path = root / "series-manifest.json"
    if manifest_path.resolve(strict=True) != manifest_path or not manifest_path.is_file():
        raise ValueError(f"Необычный путь манифеста N2: {manifest_path}")
    series = run.read_json(manifest_path)
    identity = run.digest(manifest_path)
    if (series["schema"] != "cvtl-vtn-v3-post-n1" or series["stage"] != "N2"
            or series["profile"] != "test_only" or series["hardware_enabled"] is not False
            or not series["qualification_sha256"]):
        raise ValueError("Выгрузка доступна только допущенной серии N2")
    return identity, series


def published_status(root, identity, series):
    status = run.read_json(root / "status.json")
    published = [safe_name(name) for name in status["published_complete_blocks"]]
    if (status["manifest_sha256"] != identity
            or status["total"] != len(series["jobs"])
            or not set(published) <= series["intended_blocks"].keys()
            or len(published) != len(set(published))):
        raise ValueError("Список опубликованных блоков не совпадает с манифестом N2")
    return status, published


def catalog(root):
    identity, series = read_series(root)
    status, published = published_status(root, identity, series)
    released, spooled, home_archived = [], [], []
    for block in published:
        path = receipt_path(root, block)
        if not path.exists() and not path.is_symlink():
            continue
        packet = read_receipt(path)
        if packet["manifest"]["series_sha256"] != identity or packet["manifest"]["block"] != block:
            raise ValueError(f"Квитанция не относится к блоку N2: {block}")
        released.append(block)
        if is_spooled(packet["receipt"]):
            spooled.append(block)
        else:
            home_archived.append(block)
    return dict(series_sha256=identity, blocks=published,
                released=released, spooled=spooled, home_archived=home_archived,
                state=status["state"],
                completed=status["completed"], total=status["total"])


def block_record(root, block, jobs):
    path = root / "blocks" / f"{safe_name(block)}.json"
    file = file_record(path)
    raw = run.read_json(path)
    ids = [safe_name(job["run_id"]) for job in jobs]
    if (not jobs or raw["block"] != block or raw["complete"] is not True or raw["runs"] != ids
            or [row["run_id"] for row in raw["summaries"]] != ids):
        raise ValueError(f"Состав блока N2 не совпадает: {block}")
    return raw, file


def run_files(root, job, row, series_sha, evidence=None):
    run_id = safe_name(job["run_id"])
    path = root / "runs" / run_id
    prefix = f"runs/{run_id}/"
    summary_path = path / "summary.json"
    summary_record = file_record(summary_path)
    summary = run.read_json(summary_path)
    if (summary["series_manifest_sha256"] != series_sha or summary["run_id"] != run_id
            or summary["config_hash"] != run.digest_value({"series_hash": series_sha, "job": job})):
        raise ValueError(f"Хэш конфигурации прогона N2 не совпадает: {run_id}")
    expected_row = {"run_id": run_id, "law_id": job["law"]["law_id"],
                    "terminal_reason": summary["terminal_reason"], "target4_reached": summary["target4_reached"],
                    "first_4k_s": summary["crossings_s"]["4"], "stop_time_s": summary["stop_time_s"],
                    "metric_12s": summary["metrics"]["12"], "selection_metrics": summary["selection_metrics"]}
    if row != expected_row or summary["law_id"] != row["law_id"]:
        raise ValueError(f"Научные сводки прогона N2 не совпадают: {run_id}")
    payload = summary["files_sha256"]
    if (not payload or KEPT & payload.keys()
            or not all(isinstance(x, str) and _DIGEST.fullmatch(x) for x in payload.values())):
        raise ValueError(f"Пустые или неверные контрольные суммы: {run_id}")
    checksums = "".join(f"{digest}  {name}\n" for name, digest in sorted(payload.items()))
    if (path / "checksums.sha256").read_text() != checksums:
        raise ValueError(f"Прежние контрольные суммы не совпадают: {run_id}")
    expected = {**payload, **{name: None for name in KEPT}}
    files = {}
    for name, expected_sha in expected.items():
        item = path / safe_path(name)
        key = prefix + name
        if evidence is not None:
            entry = evidence.get(key)
            if (not isinstance(entry, list) or len(entry) != 2 or type(entry[0]) is not int
                    or entry[0] < 0 or (expected_sha is not None and entry[1] != expected_sha)):
                raise ValueError(f"Квитанция не фиксирует файл N2: {key}")
            if name not in KEPT and not item.exists() and not item.is_symlink():
                files[key] = entry
                continue
        record = summary_record if name == "summary.json" else file_record(item)
        if ((expected_sha is not None and record[1] != expected_sha)
                or (evidence is not None and record != evidence[key])):
            raise ValueError(f"Файл N2 изменился: {key}")
        files[key] = record
    for item in path.rglob("*"):
        if item.is_symlink() or (not item.is_dir() and item.relative_to(path).as_posix() not in expected):
            raise ValueError(f"В каталоге N2 есть неожиданный файл: {item}")
    return summary, files


def collect(root, block, series_sha, jobs, evidence=None):
    rows, block_file = block_record(root, block, jobs)
    files = {f"blocks/{block}.json": block_file}
    for job, row in zip(jobs, rows["summaries"], strict=True):
        _, members = run_files(root, job, row, series_sha, evidence)
        files.update(members)
    return dict(series_sha256=series_sha, block=block, block_sha256=block_file[1],
                runs=rows["runs"], files=files)


def receipt_path(root, block):
    return root / OFFLOAD / f"{safe_name(block)}.json"


def is_spooled(receipt):
    return PurePosixPath(receipt["archive"]).is_relative_to(SPOOL_ROOT)


def check_receipt(receipt, manifest):
    if (not isinstance(receipt, dict) or set(receipt) != {"manifest_sha256", "archive"}
            or not isinstance(receipt["archive"], str)
            or receipt["manifest_sha256"] != manifest_digest(manifest)):
        raise ValueError("Хэш квитанции выгрузки N2 не совпадает")
    archive = PurePosixPath(receipt["archive"])
    block = safe_name(manifest["block"])
    series_sha = manifest["series_sha256"]
    if (not isinstance(series_sha, str) or not _DIGEST.fullmatch(series_sha)
            or ".." in archive.parts or archive.name != block
            or archive.as_posix() != receipt["archive"]
            or not (archive.is_relative_to(HOMEDATA) or archive == SPOOL_ROOT / series_sha / block
                    or final_archive(archive, series_sha, block))):
        raise ValueError(f"Необычный путь проверенного архива N2: {archive}")


def read_receipt(path):
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f"Необычный путь квитанции N2: {path}")
    data = run.read_json(path)
    if set(data) != {"manifest", "receipt"}:
        raise ValueError(f"Необычный формат квитанции N2: {path}")
    check_receipt(data["receipt"], data["manifest"])
    return data


def selected_jobs(root, block):
    sha, series = read_series(root)
    _, published = published_status(root, sha, series)
    if block not in published:
        raise ValueError(f"Блок N2 не опубликован: {block}")
    jobs = run.blocks(series["jobs"])[block]
    if len(jobs) != series["intended_blocks"][block]:
        raise ValueError(f"Размер блока N2 не совпадает: {block}")
    return sha, jobs


def block_inventory(root, block):
    sha, jobs = selected_jobs(root, block)
    path = receipt_path(root, block)
    packet = read_receipt(path) if path.exists() or path.is_symlink() else None
    evidence = None if packet is None else packet["manifest"]
    current = collect(root, block, sha, jobs, None if evidence is None else evidence["files"])
    if evidence is not None and current != evidence:
        raise ValueError(f"Манифест N2 отличается от квитанции: {block}")
    return dict(manifest=current, receipt=None if packet is None else packet["receipt"])


def inventory(root, block):
    return block_inventory(root, block)["manifest"]


def location(root, block):
    """Read one coherent block inventory and its current durable location."""
    with (root / ".offload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return block_inventory(root, block)


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish_receipt(path, data):
    if path.exists() or path.is_symlink():
        previous = read_receipt(path)
        if previous == data:
            fsync_directory(path.parent)
            return
        manifest = data["manifest"]
        if (previous["manifest"] != data["manifest"] or not is_spooled(previous["receipt"])
                or not final_archive(data["receipt"]["archive"], manifest["series_sha256"], manifest["block"])):
            raise ValueError(f"Прежняя квитанция N2 отличается: {path}")
    path.parent.mkdir(exist_ok=True)
    if path.parent.resolve(strict=True) != path.parent:
        raise ValueError(f"Необычный путь квитанции N2: {path.parent}")
    fsync_directory(path.parent.parent)
    with NamedTemporaryFile(dir=path.parent, prefix=".receipt-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(canonical_bytes(data))
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            fsync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def release(root, manifest, receipt):
    """Publish durable destination evidence, then unlink only checked N2 payload."""
    block = safe_name(manifest["block"])
    check_receipt(receipt, manifest)
    if root.resolve(strict=True) != root:
        raise ValueError(f"Необычный путь серии N2: {root}")
    with (root / ".offload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = receipt_path(root, block)
        previous = block_inventory(root, block)
        if previous["manifest"] != manifest:
            raise ValueError(f"Состав выгрузки N2 не совпадает: {block}")
        files = {}
        for name in manifest["files"]:
            key = safe_path(name)
            if key.parts[0] != "runs" or key.name in KEPT:
                continue
            item = root / key
            try:
                info = item.lstat()
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError(f"Нельзя освободить связанный файл N2: {item}")
            files[item] = info.st_blocks * 512
        publish_receipt(path, {"manifest": manifest, "receipt": receipt})
        for item in files:
            item.unlink()
        for directory in {item.parent for item in files}:
            fsync_directory(directory)
    promoted = previous["receipt"] is not None and is_spooled(previous["receipt"]) and not is_spooled(receipt)
    return dict(block=block, runs=len(manifest["runs"]), files_removed=len(files),
                bytes_released=sum(files.values()), receipt=receipt, promoted=promoted)


def archive_reader(root, ordinary):
    """Wrap the legacy reader only at the exact N2 path in this dispatcher process."""
    sha, manifest = read_series(root)
    groups = run.blocks(manifest["jobs"])
    members = {job["run_id"]: (block, job, index) for block, jobs in groups.items()
               for index, job in enumerate(jobs)}
    validated = {}

    def checked(path, identity):
        if path.parent != root / "runs" or path.name not in members:
            return ordinary(path, identity)
        with (root / ".offload.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            return read_checked(path, identity)

    def read_checked(path, identity):
        block, job, index = members[path.name]
        receipt = receipt_path(root, block)
        if not receipt.exists() and not receipt.is_symlink():
            result = ordinary(path, identity)
            if result is None and (root / "blocks" / f"{block}.json").exists():
                raise ValueError(f"Опубликованный прогон N2 отсутствует без квитанции: {path}")
            return result
        stamp = tuple((s.st_ino, s.st_size, s.st_ctime_ns)
                      for s in (receipt.lstat(), (root / "blocks" / f"{block}.json").lstat()))
        if block not in validated or validated[block][0] != stamp:
            evidence = read_receipt(receipt)["manifest"]
            rows, file = block_record(root, block, groups[block])
            if (evidence["series_sha256"] != sha or evidence["block"] != block
                    or evidence["block_sha256"] != file[1] or evidence["runs"] != rows["runs"]
                    or evidence["files"].get(f"blocks/{block}.json") != file):
                raise ValueError(f"Квитанция не относится к блоку N2: {block}")
            validated[block] = stamp, rows["summaries"], evidence["files"]
        _, rows, files = validated[block]
        summary, actual = run_files(root, job, rows[index], sha, files)
        prefix = f"runs/{path.name}/"
        if summary["config_hash"] != identity or set(actual) != {key for key in files if key.startswith(prefix)}:
            raise ValueError(f"Квитанция не относится к прогону N2: {path.name}")
        return summary

    return checked


def install_reader(root):
    run.checked_result = archive_reader(root, run.checked_result)


def live_root(root):
    if root != LIVE_ROOT or read_series(root)[0] != LIVE_SHA:
        raise ValueError("Путь или хэш запущенного N2 отличается от утверждённого")
    return root


def read_check(root, block):
    sha, jobs = selected_jobs(root, block)
    reader = archive_reader(root, run.checked_result)
    summaries = [reader(root / "runs" / job["run_id"], run.digest_value({"series_hash": sha, "job": job}))
                 for job in jobs]
    if any(row is None for row in summaries):
        raise ValueError("Не все сводки блока N2 доступны")
    return dict(block=block, runs=len(summaries))


def main():
    if sys.argv[1:2] == ["resume"]:
        from tools.virtual_experiment.vtn_campaign import post_n1

        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--output", type=Path, required=True)
        args = sys.argv[2:]
        if args[:1] == ["--"]:
            args.pop(0)
        known, _ = parser.parse_known_args(args)
        install_reader(live_root(known.output / "N2"))
        sys.argv[1:] = args
        # The frozen dispatcher acquires its own campaign lock before any work.
        return post_n1.main()
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    for command in ("list", "inventory", "location", "release", "read-check"):
        item = sub.add_parser(command)
        item.add_argument("root", type=Path)
        if command in ("inventory", "location", "read-check"):
            item.add_argument("block")
    args = parser.parse_args()
    root = live_root(args.root)
    if args.mode == "list":
        result = catalog(root)
    elif args.mode == "inventory":
        result = location(root, args.block)["manifest"]
    elif args.mode == "location":
        result = location(root, args.block)
    elif args.mode == "release":
        packet = json.load(sys.stdin)
        result = release(root, packet["manifest"], packet["receipt"])
    else:
        result = read_check(root, args.block)
    print(canonical_bytes(result).decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
