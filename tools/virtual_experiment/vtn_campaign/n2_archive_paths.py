"""Pinned delivery paths and a volume check for the existing Mac mini SSH receiver."""

from pathlib import Path


MAC_HOME_DATA = Path("/Volumes/HomeData/CVTL-archives/2026-11-14-vtn-v3/n2")
MAC_INTERNAL = Path("/Users/vladimir/CVTL-archives/2026-11-14-vtn-v3/n2")
MAC_BASES = (MAC_HOME_DATA, MAC_INTERNAL)
RESERVE_BYTES = 30 * 1024**3


def final_archive(archive, series, block):
    return Path(archive) in {root / series / block for root in MAC_BASES}


# These UUIDs are for the actual APFS data volumes. Linux sees only the receipt.
_VOLUMES = {
    str(MAC_HOME_DATA): ("/Volumes/HomeData", "3CBC9CAF-52A2-4924-B40B-3B7ACAA2585A"),
    str(MAC_INTERNAL): ("/System/Volumes/Data", "19CD613D-C4AC-459A-88D8-3017433E8CA4"),
}
VOLUME_CHECK = "VOLUMES = " + repr(_VOLUMES) + "\nRESERVE = " + str(RESERVE_BYTES) + "\n" + r'''
import os, plistlib, shutil, subprocess
from pathlib import Path

def checked_volume(base, target):
    base, target = Path(base), Path(target)
    if str(base) not in VOLUMES or not target.is_relative_to(base):
        raise ValueError('Archive path is outside the pinned roots')
    if base.resolve() != base or target.resolve() != target or '..' in target.parts:
        raise ValueError('Unexpected archive path or symlink')
    anchor, expected_uuid = VOLUMES[str(base)]
    anchor = Path(anchor)
    info = plistlib.loads(subprocess.check_output(['/usr/sbin/diskutil', 'info', '-plist', str(anchor)]))
    if info.get('MountPoint') != str(anchor):
        raise ValueError('Expected archive volume is not mounted')
    if info.get('VolumeUUID') != expected_uuid:
        raise ValueError('Archive volume UUID differs')
    existing = next(p for p in (target, *target.parents) if p.exists())
    if existing.stat().st_dev != anchor.stat().st_dev:
        raise ValueError('Archive destination is on a different filesystem')
    return shutil.disk_usage(anchor).free
'''
