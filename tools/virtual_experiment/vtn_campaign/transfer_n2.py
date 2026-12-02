"""Copy published N2 blocks over pinned SSH and verify them on HomeData."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tarfile
from tempfile import TemporaryFile
import time

try:
    from .n2_archive_paths import MAC_BASES, MAC_HOME_DATA, RESERVE_BYTES, VOLUME_CHECK
except ImportError:  # The reviewed SSH deployment ships sibling modules.
    from n2_archive_paths import MAC_BASES, MAC_HOME_DATA, RESERVE_BYTES, VOLUME_CHECK


# This runs on Mac mini. Only this endpoint can issue the read-back receipt.
VERIFY = VOLUME_CHECK + r"""
import hashlib, json, os, shutil, stat, sys
from pathlib import Path

base, series, block, mode = sys.argv[1:]
base = Path(base)
m = json.load(sys.stdin)
final = base / series / block
stage = final.with_name('.incoming-' + block)
root = final if final.exists() else stage

def digest(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for chunk in iter(lambda: f.read(1048576), b''):
   h.update(chunk)
 return h.hexdigest()

def sync(path):
 fd = os.open(path, os.O_RDONLY)
 try:
  os.fsync(fd)
 finally:
  os.close(fd)

free = checked_volume(base, root)
if m['series_sha256'] != series or m['block'] != block:
 raise ValueError('Offload manifest identity mismatch')
if mode == 'prepare':
 if not root.exists() and free < RESERVE + sum(n + 4096 for n, _ in m['files'].values()) + len(json.dumps(m).encode()) + 4096:
  raise ValueError('Insufficient archive space after the 30 GiB reserve')
 root.mkdir(mode=0o700, parents=True, exist_ok=True)
if root.resolve(strict=True) != root:
 raise ValueError('Unexpected archive path')
missing = []
missing_bytes = 0
for name, (length, value) in m['files'].items():
 p = root / name
 if p.resolve() != p:
  raise ValueError('Unexpected symlink: ' + name)
 if not p.is_file() or p.stat().st_size != length or digest(p) != value:
  if root == final or mode == 'finish':
   raise ValueError('Archived bytes mismatch: ' + name)
  missing.append(name)
  missing_bytes += length + 4096
 elif mode == 'finish' and root == stage:
  sync(p)
if mode == 'prepare':
 if root == stage and checked_volume(base, root) < RESERVE + missing_bytes + len(json.dumps(m).encode()) + 4096:
  raise ValueError('Insufficient archive space after the 30 GiB reserve')
 print(json.dumps(dict(path=str(root), missing=missing)))
else:
 packet = json.dumps(m, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()
 if root == stage:
  actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if not p.is_dir()}
  recorded = stage / 'offload-manifest.json'
  if recorded.is_symlink():
   raise ValueError('Unexpected staging manifest symlink')
  actual.discard(recorded.name)
  if actual != set(m['files']):
   raise ValueError('Unexpected files in staging')
  with recorded.open('wb') as f:
   f.write(packet)
   f.flush()
   os.fsync(f.fileno())
  for p in sorted(set(x.parent for x in stage.rglob('*')) | {stage}, key=lambda x: -len(x.parts)):
   sync(p)
  stage.rename(final)
 elif (final / 'offload-manifest.json').is_symlink() or (final / 'offload-manifest.json').read_bytes() != packet:
  raise ValueError('Stored manifest mismatch')
 if checked_volume(base, final) < RESERVE:
  raise ValueError('Archive volume is below its 30 GiB reserve')
 for p in (final, final.parent, base, base.parent, base.parent.parent, base.parent.parent.parent):
  sync(p)
 print(json.dumps(dict(manifest_sha256=hashlib.sha256(packet).hexdigest(), archive=str(final))))
"""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def choose_volume(manifest, volumes):
    present = [base for base, state in volumes.items() if state["present"]]
    if len(present) > 1:
        raise ValueError("Block directories are present on multiple Mac volumes")
    if present:
        if volumes[present[0]]["free"] < 0:
            raise RuntimeError("The volume already assigned to this block is unavailable")
        return present[0]
    required = RESERVE_BYTES + sum(size + 4096 for size, _ in manifest["files"].values()) + len(canonical(manifest)) + 4096
    eligible = [base for base, state in volumes.items() if state["free"] >= required]
    if not eligible:
        raise RuntimeError("No Mac volume can fit the block above its 30 GiB reserve")
    parity = hashlib.sha256(manifest["block"].encode()).digest()[0] % len(eligible)
    return eligible[parity]


def destination_for(connection_file, manifest, bases):
    script = VOLUME_CHECK + r"""
import json, sys
series, block, *bases = sys.argv[1:]
result = {}
for base in bases:
    directory = Path(base) / series
    final, stage = directory / block, directory / ('.incoming-' + block)
    present = any(p.exists() or p.is_symlink() for p in (final, stage))
    try:
        free = min(checked_volume(base, final), checked_volume(base, stage))
    except (OSError, ValueError, subprocess.CalledProcessError):
        free = -1
    result[base] = dict(free=free, present=present)
print(json.dumps(result))
"""
    command = shlex.join(["/usr/bin/python3", "-c", script, manifest["series_sha256"], manifest["block"], *bases])
    volumes = json.loads(remote(connection_file, "mini_cmd", command))
    if list(volumes) != list(bases):
        raise ValueError("Mac volume inventory differs from request")
    return choose_volume(manifest, volumes)


def ssh(connection_file, endpoint, command):
    return ["/bin/bash", "-c", 'source "$1"; "$2" "$3"', "_", str(connection_file), endpoint, command]


def remote(connection_file, endpoint, command, *, data=None):
    result = subprocess.run(ssh(connection_file, endpoint, command), input=data, check=True, stdout=subprocess.PIPE)
    return result.stdout


def receive(connection_file, source, destination, files, *, low_priority, origin="serv_cmd"):
    prefix = "nice -n 15 ionice -c 2 -n 7 " if low_priority else ""
    source_cmd = "cd " + shlex.quote(source) + " && exec " + prefix + "tar -cf - --no-recursion -T -"
    destination_cmd = ("umask 077; cd " + shlex.quote(destination)
                       + " && COPYFILE_DISABLE=1 /usr/bin/tar --no-mac-metadata -xf -")
    with subprocess.Popen(ssh(connection_file, origin, source_cmd), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as send:
        try:
            with subprocess.Popen(ssh(connection_file, "mini_cmd", destination_cmd), stdin=send.stdout) as receive:
                send.stdout.close()
                send.stdin.write(("\n".join(files) + "\n").encode())
                send.stdin.close()
                received = receive.wait()
                sent = send.wait()
        finally:
            if send.poll() is None:
                send.terminate()
        if sent or received:
            raise RuntimeError(f"SSH archive stream failed ({sent}, {received})")


def shard_files(files, sizes, streams):
    """Balance by remaining bytes, keeping each destination file in one stream."""
    groups = [[] for _ in range(min(streams, len(files)))]
    assigned = [0 for _ in groups]
    for name in sorted(files, key=lambda key: (-sizes[key][0], key)):
        i = min(range(len(groups)), key=assigned.__getitem__)
        groups[i].append(name)
        assigned[i] += sizes[name][0]
    return groups


def copy_block(connection_file, source, destination, manifest, streams, *, low_priority=False, origin="serv_cmd"):
    if not re.fullmatch(r"[0-9a-f]{64}", manifest["series_sha256"]) or not re.fullmatch(
            r"[A-Za-z0-9._+-]+", manifest["block"]) or manifest["block"] in {".", ".."}:
        raise ValueError("Unsafe block identity")
    files = manifest["files"]
    if not files or len({p.casefold() for p in files}) != len(files) or any(
            not re.fullmatch(r"[A-Za-z0-9._/+\-]+", p) or p.startswith(("/", "-")) or
            any(part in ("", ".", "..") for part in p.split("/")) for p in files):
        raise ValueError("Unsafe archive file names")
    script = shlex.join(["/usr/bin/python3", "-c", VERIFY, destination,
                         manifest["series_sha256"], manifest["block"]])
    payload = canonical(manifest)
    stage = json.loads(remote(connection_file, "mini_cmd", script + " prepare", data=payload))
    parent = Path(destination) / manifest["series_sha256"]
    if (Path(stage["path"]) not in (parent / manifest["block"], parent / (".incoming-" + manifest["block"]))
            or any(name not in files for name in stage["missing"]) or len(set(stage["missing"])) != len(stage["missing"])):
        raise ValueError("Unexpected destination stage")
    with ThreadPoolExecutor(max_workers=streams) as pool:
        futures = [pool.submit(receive, connection_file, source, stage["path"], group,
                               low_priority=low_priority, origin=origin)
                   for group in shard_files(stage["missing"], files, streams)]
        for future in futures:
            future.result()
    receipt = json.loads(remote(connection_file, "mini_cmd", script + " finish", data=payload))
    expected = {"manifest_sha256": hashlib.sha256(payload).hexdigest(),
                "archive": str(Path(destination) / manifest["series_sha256"] / manifest["block"])}
    if receipt != expected:
        raise ValueError("Destination receipt mismatch")
    return receipt


def call_core(args, mode, block=None, data=None):
    command = ["/bin/bash", str(args.core), mode, str(args.source)]
    if block is not None:
        command.append(block)
    return json.loads(remote(args.connections, "serv_cmd", shlex.join(command), data=data))


def campaign_metadata(args, catalog, *, archive_base=None):
    """Copy pre-freeze evidence; held-out material is kept in its existing location."""
    root = args.source.parent
    paths = ["N2/series-manifest.json", "N2-selection.json", "N2-qualification/qualification.json",
             "queue.json", "m1-compatibility.json"]
    command = "cd " + shlex.quote(str(root)) + " && sha256sum " + shlex.join(paths)
    reported = remote(args.connections, "serv_cmd", command).decode().splitlines()
    hashes = {name: digest for digest, name in (x.split(maxsplit=1) for x in reported)}
    if set(hashes) != set(paths) or hashes[paths[0]] != catalog["series_sha256"]:
        raise ValueError("Immutable campaign metadata changed")
    archive_base = str(archive_base or args.destination)
    destination = archive_base + "/" + catalog["series_sha256"] + "/metadata"
    script = VOLUME_CHECK + """
import hashlib, json, os, sys
from pathlib import Path
base, root, mode = sys.argv[1:]
root = Path(root)
free = checked_volume(base, root)
expected = json.load(sys.stdin)
def matches(name, value):
    path = root / name
    return path.is_file() and path.resolve(strict=True) == path and hashlib.sha256(path.read_bytes()).hexdigest() == value
if mode == 'prepare':
    missing = [name for name, value in expected.items() if not matches(name, value)]
    if missing:
        if free < RESERVE + 64 * 1024**2:
            raise ValueError('No space for campaign metadata above the reserve')
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    print(json.dumps(missing))
    sys.exit(0)
directories = {root.parent, root.parent.parent}
for name, digest in expected.items():
    path = root / name
    if path.resolve(strict=True) != path:
        raise ValueError('Unexpected metadata path')
    with path.open('rb') as stream:
        if hashlib.sha256(stream.read()).hexdigest() != digest:
            raise ValueError('Server metadata checksum differs: ' + name)
        os.fsync(stream.fileno())
    directories.update(p for p in path.parents if root.parent in p.parents)
for directory in sorted(directories, key=lambda p: len(p.parts), reverse=True):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
"""
    prefix = shlex.join(["/usr/bin/python3", "-c", script, archive_base, destination])
    missing = json.loads(remote(args.connections, "mini_cmd", prefix + " prepare", data=canonical(hashes)))
    if missing:
        receive(args.connections, str(root), destination, missing, low_priority=False)
    remote(args.connections, "mini_cmd", prefix + " finish", data=canonical(hashes))


def transfer(args):
    args.receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.receipts / ".transfer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        metadata_done = False
        while True:
            try:
                catalog = call_core(args, "list")
                if not metadata_done:
                    campaign_metadata(args, catalog)
                    metadata_done = True
                for block in catalog["blocks"]:
                    if args.block is not None and block != args.block:
                        continue
                    done = args.receipts / (block + (".released.json" if args.release else ".verified.json"))
                    if done.is_file():
                        continue
                    start = time.monotonic()
                    manifest = call_core(args, "inventory", block)
                    receipt = copy_block(args.connections, str(args.source), args.destination, manifest, args.streams)
                    proof = {"manifest": manifest, "receipt": receipt}
                    record = {"block": block, "bytes_verified": sum(v[0] for v in manifest["files"].values())}
                    if args.release:
                        record.update(call_core(args, "release", data=canonical(proof)))
                        call_core(args, "read-check", block)
                    with done.with_suffix(".tmp").open("wb") as f:
                        f.write(canonical(dict(record, **proof)))
                    done.with_suffix(".tmp").replace(done)
                    print(json.dumps(dict(record, elapsed_s=time.monotonic() - start)), flush=True)
                if args.block is not None and args.block not in catalog["blocks"]:
                    raise ValueError("Requested block is not published")
                if not args.follow or catalog["state"] in ("finished", "finished_with_errors"):
                    return
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                print(f"N2 offload: {type(error).__name__}: {error}", file=sys.stderr, flush=True)
                if not args.follow:
                    raise
            time.sleep(20)


def restore(args):
    """Restore one block on the machine running this client, with atomic publication."""
    if args.block is None or args.follow or args.release:
        raise ValueError("Restoration needs one block and no release/follow options")
    manifest = call_core(args, "inventory", args.block)
    packet = call_core(args, "location", args.block) if args.spool_aware else None
    receipt = packet["receipt"] if packet else None
    if packet and (receipt is None or packet["manifest"] != manifest):
        raise ValueError("No matching published archive receipt")
    archive = Path(receipt["archive"]) if receipt else Path(args.destination) / manifest["series_sha256"] / manifest["block"]
    origin = "work_cmd" if archive.is_relative_to("/home/work/.local/share/cvtl-n2-spool") else "mini_cmd"
    target = args.restore_to.resolve()
    stage = target.with_name(".incoming-" + target.name)
    if target.exists():
        raise FileExistsError(target)
    stage.mkdir(mode=0o700, exist_ok=True)
    if stage.resolve() != stage:
        raise ValueError("Unexpected restore staging path")
    expected = manifest["files"].copy()
    if origin == "mini_cmd":
        bases = [base for base in MAC_BASES if archive.is_relative_to(base)]
        if len(bases) != 1:
            raise ValueError("Unrecognised Mac archive path")
        script = VOLUME_CHECK + "\nimport sys\nchecked_volume(sys.argv[1], sys.argv[2])\nos.chdir(sys.argv[2])\nos.execv('/usr/bin/tar', ['tar', '-cf', '-', '-T', '-'])"
        command = shlex.join(["/usr/bin/python3", "-c", script, str(bases[0]), str(archive)])
    else:
        command = "cd " + shlex.quote(str(archive)) + " && exec /usr/bin/tar -cf - -T -"
    with TemporaryFile() as listing:
        listing.write(("\n".join(expected) + "\n").encode())
        listing.seek(0)
        with subprocess.Popen(ssh(args.connections, origin, command), stdin=listing,
                              stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as archive_stream:
                for entry in archive_stream:
                    if entry.name not in expected or not entry.isfile():
                        raise ValueError(f"Unexpected restored file: {entry.name}")
                    size, checksum = expected.pop(entry.name)
                    output = stage / entry.name
                    if output.resolve() != output or not output.is_relative_to(stage) or entry.size != size:
                        raise ValueError(f"Unsafe or invalid restored file: {entry.name}")
                    output.parent.mkdir(parents=True, exist_ok=True)
                    digest = hashlib.sha256()
                    with archive_stream.extractfile(entry) as source, output.open("wb") as dest:
                        for data in iter(lambda: source.read(1024**2), b""):
                            digest.update(data)
                            dest.write(data)
                        dest.flush()
                        os.fsync(dest.fileno())
                    if digest.hexdigest() != checksum:
                        raise ValueError(f"Restored file checksum mismatch: {entry.name}")
            if proc.wait() or expected:
                raise ValueError("Incomplete restored block")
    stage.rename(target)
    fd = os.open(target.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connections", type=Path, required=True)
    p.add_argument("--core", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--destination", required=True)
    p.add_argument("--receipts", type=Path, required=True)
    p.add_argument("--streams", type=int, choices=range(1, 9), default=6)
    p.add_argument("--block")
    p.add_argument("--follow", action="store_true")
    p.add_argument("--release", action="store_true")
    p.add_argument("--restore-to", type=Path)
    p.add_argument("--spool-aware", action="store_true", help="Use the current published receipt for restoration")
    args = p.parse_args()
    if args.restore_to:
        restore(args)
    else:
        transfer(args)


if __name__ == "__main__":
    main()
