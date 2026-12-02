"""Stage N2 blocks on work-pc and drain them to the verified HomeData archive."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import stat
import subprocess
import sys
import time

try:
    from . import transfer_n2 as transfer
    from .n2_archive_paths import MAC_BASES, final_archive
except ImportError:
    import transfer_n2 as transfer
    from n2_archive_paths import MAC_BASES, final_archive


SPOOL = Path("/home/work/.local/share/cvtl-n2-spool")
RESERVE = 30 * 1024**3
MANIFEST = "offload-manifest.json"
REMOVED_FROM_SOURCE = ".source-reclaimed"
RECLAIM_PENDING = ".source-reclaimed.tmp"


def sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def file_identity(path):
    if path.resolve(strict=True) != path or not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"Invalid spool file {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024**2), b""):
            digest.update(data)
    return [path.stat().st_size, digest.hexdigest()]


def block_directory(manifest):
    identity, block = manifest["series_sha256"], manifest["block"]
    if not re.fullmatch(r"[0-9a-f]{64}", identity) or not re.fullmatch(r"[A-Za-z0-9_+.-]+", block) or block in (".", ".."):
        raise ValueError("Invalid N2 block identity")
    return SPOOL / identity / block


def checked_paths(manifest):
    files = manifest["files"]
    if not files or any(not re.fullmatch(r"[A-Za-z0-9._/+\-]+", name)
                        or name.startswith(("/", "-"))
                        or any(part in ("", ".", "..") for part in name.split("/")) for name in files):
        raise ValueError("Invalid spool file names")
    return files


def check_tree(root, files, *, complete):
    if root.resolve(strict=True) != root:
        raise ValueError(f"Unsafe spool directory: {root}")
    paths = list(root.rglob("*"))
    if any(path.is_symlink() for path in paths):
        raise ValueError("Symlink in spool")
    present = {path.relative_to(root).as_posix() for path in paths if not path.is_dir()}
    if not present <= set(files) or (complete and present != set(files)):
        raise ValueError("Spool file inventory differs")
    for name in present:
        if file_identity(root / name) != files[name]:
            raise ValueError(f"Spool SHA mismatch: {name}")
    return present


def verified_archive(manifest, fetch):
    """Publish exact bytes on work-pc before creating any source receipt."""
    files = checked_paths(manifest)
    final = block_directory(manifest)
    packet = transfer.canonical(manifest)
    evidence = [len(packet), hashlib.sha256(packet).hexdigest()]
    if final.exists():
        allowed = {**files, MANIFEST: evidence}
        marker = final / REMOVED_FROM_SOURCE
        if marker.exists():
            allowed[REMOVED_FROM_SOURCE] = [len(packet), evidence[1]]
        check_tree(final, allowed, complete=True)
    else:
        stage = final.with_name(".incoming-" + final.name)
        stage.mkdir(mode=0o700, parents=True, exist_ok=True)
        if stage.resolve(strict=True) != stage:
            raise ValueError("Unsafe spool staging directory")
        for path in stage.rglob("*"):
            if path.is_symlink() or (not path.is_dir() and path.relative_to(stage).as_posix() not in set(files) | {MANIFEST}):
                raise ValueError(f"Unexpected spool staging member: {path}")
        pending = [name for name, record in files.items() if not (stage / name).is_file()
                   or file_identity(stage / name) != record]
        if shutil.disk_usage(stage).free < RESERVE + sum(files[name][0] + 4096 for name in pending):
            raise RuntimeError("work-pc spool reached its disk reserve")
        if pending:
            fetch(stage, pending)
        recorded = stage / MANIFEST
        recorded.write_bytes(packet)
        check_tree(stage, {**files, MANIFEST: evidence}, complete=True)
        for name in [*files, MANIFEST]:
            sync(stage / name)
        for path in sorted([stage, *(p for p in stage.rglob("*") if p.is_dir())],
                           key=lambda p: len(p.parts), reverse=True):
            sync(path)
        stage.rename(final)
    for path in (final.parent, SPOOL, SPOOL.parent):
        sync(path)
    return {"manifest_sha256": evidence[1], "archive": str(final)}


def remove_spool(manifest, durable_home):
    """Use only after a fresh HomeData receipt has been recorded at the source."""
    final = block_directory(manifest)
    packet = transfer.canonical(manifest)
    digest = hashlib.sha256(packet).hexdigest()
    if durable_home != dict(manifest_sha256=digest, archive=durable_home["archive"]):
        raise ValueError("Mismatched promoted receipt")
    archive = Path(durable_home["archive"])
    if ".." in archive.parts or not final_archive(archive, manifest["series_sha256"], manifest["block"]):
        raise ValueError("Invalid Mac archive receipt")
    if not final.exists():
        return
    files = checked_paths(manifest)
    present = check_tree(final, {**files, MANIFEST: [len(packet), digest],
                                REMOVED_FROM_SOURCE: [len(packet), digest]}, complete=False)
    for name in sorted(present):
        (final / name).unlink()
    for path in sorted([p for p in final.rglob("*") if p.is_dir()],
                       key=lambda p: len(p.parts), reverse=True):
        path.rmdir()
    final.rmdir()
    sync(final.parent)


def serv2(command):
    return ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes", "-o", "ConnectTimeout=12",
            "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2", "rrandy@serv2", command]


def core(args, mode, block=None, data=None):
    command = ["/bin/bash", str(args.core), mode, str(args.source)]
    if block:
        command.append(block)
    return json.loads(subprocess.run(serv2(shlex.join(command)), input=data, check=True,
                                     stdout=subprocess.PIPE).stdout)


def fetch_block(source, stage, paths):
    command = "cd " + shlex.quote(str(source)) + " && exec tar -cf - --no-recursion -T -"
    with subprocess.Popen(serv2(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE) as sender:
        with subprocess.Popen(["tar", "-xf", "-", "-C", str(stage)], stdin=sender.stdout) as receiver:
            sender.stdout.close()
            sender.stdin.write(("\n".join(paths) + "\n").encode())
            sender.stdin.close()
            received = receiver.wait()
            sent = sender.wait()
            if received or sent:
                raise RuntimeError("Institutional LAN transfer failed")


def fill(args):
    SPOOL.mkdir(parents=True, mode=0o700, exist_ok=True)
    if SPOOL.resolve() != SPOOL or SPOOL.stat().st_mode & 0o077:
        raise ValueError("work-pc spool must be private")
    with (SPOOL / ".fill.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                info = core(args, "list")
                for block in info["blocks"]:
                    if args.block and block != args.block:
                        continue
                    if block in info["home_archived"]:
                        continue
                    start = time.monotonic()
                    directory = SPOOL / info["series_sha256"] / block
                    marker = directory / REMOVED_FROM_SOURCE
                    if (block in info["spooled"] and marker.is_file() and not marker.is_symlink()
                            and marker.read_bytes() == (directory / MANIFEST).read_bytes()):
                        continue
                    temporary = directory / RECLAIM_PENDING
                    if temporary.is_symlink():
                        raise ValueError("Invalid pending reclaim marker")
                    temporary.unlink(missing_ok=True)
                    manifest = core(args, "inventory", block)
                    receipt = verified_archive(manifest, lambda stage, paths: fetch_block(args.source, stage, paths))
                    result = {"manifest": manifest, "receipt": receipt}
                    record = {"block": block, "bytes_verified": sum(x[0] for x in manifest["files"].values())}
                    if args.release:
                        record.update(core(args, "release", data=transfer.canonical(result)))
                        core(args, "read-check", block)
                        temporary.write_bytes(transfer.canonical(manifest))
                        sync(temporary)
                        temporary.replace(marker)
                        sync(marker.parent)
                    print(json.dumps(dict(record, seconds=time.monotonic()-start)), flush=True)
                if args.block and args.block not in info["blocks"]:
                    raise ValueError("Requested spool block is not published")
                if not args.follow or info["state"] in ("finished", "finished_with_errors"):
                    return
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                if not args.follow:
                    raise
                print(f"N2 spool: {type(error).__name__}: {error}", flush=True)
            time.sleep(20)


def drain(args):
    """On MacBook, continue the same immutable block from work-pc to Mac mini."""
    if args.copy_only and (not args.block or args.follow):
        raise ValueError("Copy-only checks require a single block")
    bases = [args.destination]
    if args.secondary_destination:
        bases.append(args.secondary_destination)
    if len(set(bases)) != len(bases) or any(Path(base) not in MAC_BASES for base in bases):
        raise ValueError("Only the pinned Mac archive roots are allowed")
    args.receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.receipts / ".drain.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata_done = set()
        while True:
            try:
                # Enumerate work-pc itself to retry cleanup after an already-promoted receipt.
                listing = transfer.remote(args.connections, "work_cmd",
                    "find " + shlex.quote(str(SPOOL)) + " -mindepth 2 -maxdepth 2 -type d -printf '%P\\n'").decode()
                for name in sorted(listing.splitlines()):
                    identity, _, block = name.partition("/")
                    if identity != args.series or block.startswith(".") or (args.block and block != args.block):
                        continue
                    if not re.fullmatch(r"[A-Za-z0-9_+.-]+", block):
                        raise ValueError("Invalid work-pc archive name")
                    start = time.monotonic()
                    current = transfer.call_core(args, "location", block)
                    if current["receipt"] is None:
                        continue
                    manifest = current["manifest"]
                    source = str(block_directory(manifest))
                    archived_at = Path(current["receipt"]["archive"])
                    if archived_at.is_relative_to(SPOOL):
                        expected = hashlib.sha256(transfer.canonical(manifest)).hexdigest()
                        marker = shlex.quote(str(Path(source) / REMOVED_FROM_SOURCE))
                        proof_path = transfer.remote(args.connections, "work_cmd", f"test ! -L {marker} && "
                            f"test -f {marker} && sha256sum {marker} || true")
                        if proof_path.decode().split()[:1] != [expected]:
                            continue
                        affinity = args.receipts / (block + ".volume")
                        if affinity.is_file():
                            destination = affinity.read_text().strip()
                            if destination not in bases:
                                raise ValueError("Block has a different pinned destination")
                        else:
                            destination = transfer.destination_for(args.connections, manifest, bases)
                            pending = affinity.with_suffix(".tmp")
                            pending.write_text(destination + "\n")
                            sync(pending)
                            pending.replace(affinity)
                            sync(affinity.parent)
                    else:
                        if not final_archive(archived_at, manifest["series_sha256"], block):
                            raise ValueError("Cannot switch a published Mac archive to a different volume")
                        destination = str(archived_at.parents[1])
                    if destination not in metadata_done:
                        transfer.campaign_metadata(args, transfer.call_core(args, "list"), archive_base=destination)
                        metadata_done.add(destination)
                    receipt = transfer.copy_block(args.connections, source, destination, manifest,
                                                  args.streams, origin="work_cmd")
                    proof = {"manifest": manifest, "receipt": receipt}
                    if args.copy_only:
                        print(json.dumps(proof), flush=True)
                        return
                    transfer.call_core(args, "release", data=transfer.canonical(proof))
                    verified = transfer.call_core(args, "location", block)
                    if verified != proof:
                        raise ValueError("Source did not record exact HomeData promotion")
                    transfer.remote(args.connections, "work_cmd",
                                    "umask 077; python3 " + shlex.quote(args.work_program) + " purge",
                                    data=transfer.canonical(verified))
                    print(json.dumps(dict(block=block, archive=receipt["archive"],
                                          bytes_verified=sum(x[0] for x in manifest["files"].values()),
                                          seconds=time.monotonic()-start)), flush=True)
                status = transfer.call_core(args, "list")
                if args.copy_only:
                    raise ValueError("Requested block is not ready in the spool")
                if not args.follow or (status["state"] in ("finished", "finished_with_errors")
                                       and not status["spooled"]):
                    return
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                if not args.follow:
                    raise
                print(f"N2 drain: {type(error).__name__}: {error}", flush=True)
            time.sleep(30)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("fill")
    d = sub.add_parser("drain")
    sub.add_parser("purge")
    for item in (f,d):
        item.add_argument("--core", type=Path, required=True)
        item.add_argument("--source", type=Path, required=True)
        item.add_argument("--block")
        item.add_argument("--follow", action="store_true")
    f.add_argument("--release", action="store_true")
    d.add_argument("--connections", type=Path, required=True)
    d.add_argument("--series", required=True)
    d.add_argument("--destination", required=True)
    d.add_argument("--secondary-destination")
    d.add_argument("--copy-only", action="store_true")
    d.add_argument("--work-program", required=True)
    d.add_argument("--receipts", type=Path, required=True)
    d.add_argument("--streams", type=int, choices=range(1,9), default=6)
    args = p.parse_args()
    os.umask(0o077)
    if args.mode == "fill":
        fill(args)
    elif args.mode == "drain":
        drain(args)
    else:
        proof = json.load(sys.stdin)
        remove_spool(proof["manifest"], proof["receipt"])


if __name__ == "__main__":
    main()
