"""Bind stationary plot certificate readings to the frozen journal v1 records."""

import hashlib
import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from itertools import pairwise

from formal.holdout.assess_family import (
    digest_text,
    interval,
    invalid_constant,
    keyed,
    name,
    rational,
    read,
    unique_object,
)
from formal.holdout.reference_watts import MissingReference, required


@dataclass
class _Journal:
    digest: str
    channels: dict
    records: dict
    good_times: dict
    clock_anomalies: dict

    def good_in(self, channel, window):
        times = self.good_times.get(channel, [])
        a, b = window
        return times[bisect_left(times, a) : bisect_right(times, b)]


class PlotSources:
    def __init__(
        self,
        base,
        paths,
        allowed,
        *,
        origin,
        assembly_id=None,
        primary=None,
        cooldown=False,
        cadence_limits=None,
        alignment_uncertainty_s=None,
        alignment_windows_s=None,
    ):
        if origin not in {"physical", "test_only"}:
            raise ValueError("unknown planned plot origin")
        self.base = base
        self.paths = paths
        self.allowed = allowed
        self.origin = origin
        self.assembly_id = assembly_id
        self.primary = primary
        self.journals = {}
        self.cooldown = cooldown
        self.enforce_cadence = cooldown and (
            origin == "physical" or cadence_limits is not None
        )
        self.cadence_limits = {
            name(channel): Fraction(limit)
            for channel, limit in (cadence_limits or {}).items()
        }
        self.alignment_errors = {
            digest_text(digest): Fraction(error)
            for digest, error in (alignment_uncertainty_s or {}).items()
        }
        self.alignment_windows = alignment_windows_s or {}
        if any(limit <= 0 for limit in self.cadence_limits.values()):
            raise ValueError("cooldown cadence limits must be positive")
        if any(error < 0 for error in self.alignment_errors.values()):
            raise ValueError("negative cooldown clock alignment uncertainty")
        self.temperature_sources = {}
        self.temperature_certificates = {}
        self.quality_by_window = {}
        if primary is not None:
            self._journal(primary[0])

    def _journal(self, digest):
        if digest not in self.allowed:
            raise ValueError("plot source journal has no frozen timebase link")
        if digest not in self.paths:
            raise MissingReference("no file declared for plot source journal")
        if digest not in self.journals:
            from cvtl_v2.contracts import validate_journal

            path = self.paths[digest]
            try:
                raw = path.read_bytes()
            except FileNotFoundError as error:
                raise MissingReference(
                    f"missing plot source journal: {path.name}"
                ) from error
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch: {path.name}")
            # Validate the canonical contract, then preserve the exact decimal
            # readings and times from the same immutable bytes for the comparison.
            validate_journal(
                json.loads(
                    raw,
                    object_pairs_hook=unique_object,
                    parse_constant=invalid_constant,
                )
            )
            journal = json.loads(raw, parse_float=Decimal)
            if (journal["origin"]["kind"] == "test_only") != (
                self.origin == "test_only"
            ):
                raise ValueError("plot source journal differs from the planned origin")
            if (
                self.assembly_id is not None
                and journal["assembly_id"] != self.assembly_id
            ):
                raise ValueError("plot source journal differs from the frozen assembly")
            if (
                self.primary is not None
                and digest == self.primary[0]
                and journal["run_id"] != self.primary[1]
            ):
                raise ValueError("plot source journal differs from the frozen run")
            records = {}
            good_times = {}
            for row in journal["records"]:
                channel_records = records.setdefault(row["channel"], {})
                time = rational(row["t_s"])
                if time in channel_records:
                    raise ValueError(f"{row['channel']}: duplicate journal time {time}")
                channel_records[time] = row
                if row["quality"] == "good":
                    good_times.setdefault(row["channel"], []).append(time)
            self.journals[digest] = _Journal(
                digest,
                journal["channels"],
                records,
                good_times,
                journal["snapshot"].get("clock_anomalies", {}),
            )
        return self.journals[digest]

    def _certificate(self, descriptor, journal_key):
        if descriptor is None:
            raise MissingReference("missing plot certificate descriptor")
        path = self.base / name(required(descriptor, "path"))
        try:
            certificate, _ = read(path, digest_text(required(descriptor, "sha256")))
        except FileNotFoundError as error:
            raise MissingReference(f"missing plot certificate: {path.name}") from error
        digest = digest_text(required(descriptor, "source_journal_sha256"))
        if digest_text(required(certificate, journal_key)) != digest:
            raise ValueError(
                "plot certificate differs from its declared source journal"
            )
        return certificate, self._journal(digest)

    def window_quality(self, window):
        """Return the raw checks performed for this window, including electrical subsegments."""
        return list(self.quality_by_window.get(tuple(window), {}).values())

    def primary_temperature_cadence(self, channel, window):
        """Check the primary K readings even when no window certificate is available."""
        if not self.enforce_cadence:
            return None
        journal = self._journal(self.primary[0])
        if journal.channels.get(channel, {}).get("unit") != "K":
            return None
        quality = self._cadence(
            journal, channel, window, journal.good_in(channel, window)
        )
        self.quality_by_window.setdefault(window, {})[
            journal.digest, channel, window
        ] = quality
        return quality

    def _cadence(self, journal, channel, window, good):
        a, b = window
        journal_limit = rational(journal.channels[channel]["max_gap_s"])
        limit = min(journal_limit, self.cadence_limits.get(channel, journal_limit))
        observed = journal.good_times.get(channel, [])
        left = bisect_right(observed, a)
        right = bisect_left(observed, b)
        # A window boundary cannot break a gap between real conversions.
        gaps = {
            (start, end)
            for start, end in pairwise(observed[max(0, left - 1) : right + 1])
        }
        if not gaps or not observed or a < observed[0] or observed[-1] < b:
            gaps.update(pairwise([a, *good, b]))
        max_gap = max((end - start for start, end in gaps), default=Fraction(0))
        excess_gaps = sorted((start, end) for start, end in gaps if end - start > limit)
        reasons = []
        if self.origin == "physical" and channel not in self.cadence_limits:
            reasons.append("no frozen cadence limit for physical channel")
        if not good:
            reasons.append("no good in-window sample")
        if max_gap > limit:
            reasons.append("measurement gap exceeds maximum cadence interval")
        anomalies = journal.clock_anomalies
        jumps = anomalies.get(
            "forward_jumps", anomalies.get("forward_jumps_sample", [])
        )
        if len(jumps) < anomalies.get("forward_jump_count", 0):
            reasons.append("incomplete forward clock jump inventory")
        if any(
            j["channel"] == channel
            and a < rational(j["t_to_s"])
            and rational(j["t_from_s"]) < b
            for j in jumps
        ):
            reasons.append("forward clock jump in window")
        rollback_channels = anomalies.get("rollback_channels", [])
        if (
            rollback_channels
            or anomalies.get("dropped_nonmonotonic_records", 0) > 0
            or anomalies.get("max_rollback_s", 0) > 0
        ) and (not rollback_channels or channel in rollback_channels):
            # The normalizer records affected channels but cannot locate each dropped reading.
            reasons.append("clock rollback on channel without bounded occurrence time")
        return {
            "source_journal_sha256": journal.digest,
            "channel": channel,
            "window_s": window,
            "good_sample_count": len(good),
            "maximum_observed_gap_s": max_gap,
            "excess_gap_intervals_s": excess_gaps,
            "max_gap_s": limit,
            "journal_max_gap_s": journal_limit,
            "frozen_max_gap_s": self.cadence_limits.get(channel),
            "first_good_s": good[0] if good else None,
            "last_good_s": good[-1] if good else None,
            "enforced": self.enforce_cadence,
            "status": "unresolved" if reasons else "qualified",
            "reasons": reasons,
        }

    def _samples(self, journal, channel, unit, samples, reading, window, report_window):
        if self.cooldown and self.origin == "physical":
            primary = self._journal(self.primary[0]) if self.primary else None
            if primary is not None and channel in primary.channels:
                authoritative = primary.digest
            else:
                candidates = [
                    digest
                    for digest in sorted(self.allowed)
                    if channel in self._journal(digest).channels
                ]
                if len(candidates) != 1:
                    raise ValueError(
                        f"{channel}: no unique physical plot source journal"
                    )
                (authoritative,) = candidates
            if journal.digest != authoritative:
                raise ValueError(
                    f"{channel}: cooldown must use its authoritative source journal"
                )
        if channel not in journal.channels or journal.channels[channel]["unit"] != unit:
            raise ValueError(f"{channel}: plot channel absent or journal unit mismatch")
        good = journal.good_in(channel, window)
        quality = None
        if self.cooldown:
            quality = self._cadence(journal, channel, window, good)
            self.quality_by_window.setdefault(tuple(report_window), {})[
                journal.digest, channel, window
            ] = quality
        if not samples:
            raise MissingReference(f"{channel}: no plot certificate samples")
        channel_records = journal.records.get(channel, {})
        seen = set()
        alignment = self.alignment_errors.get(journal.digest)
        alignment_window = self.alignment_windows.get(journal.digest)
        alignment_shortfall = False
        outside_alignment_window = False
        for sample in samples:
            time = rational(sample["time_s"])
            seen.add(time)
            record = channel_records.get(time)
            if record is None or record["quality"] != "good":
                raise ValueError(f"{channel}: no good journal reading at {time}")
            if rational(record["value"]) != rational(sample[reading]):
                raise ValueError(
                    f"{channel}: plot reading differs from journal at {time}"
                )
            start, end = interval(sample["aperture_support_offsets_s"])
            raw_start = rational(record["aperture_start_s"]) - time
            raw_end = rational(record["aperture_end_s"]) - time
            if not start <= raw_start <= 0 <= raw_end <= end:
                raise ValueError(
                    f"{channel}: plot aperture excludes journal support at {time}"
                )
            if alignment is not None:
                timestamp_error = sample.get("timestamp_error_s")
                if timestamp_error is None or rational(timestamp_error) < alignment:
                    alignment_shortfall = True
                elif alignment_window is not None:
                    error = rational(timestamp_error)
                    lo, hi = alignment_window
                    if time + start - error < lo or hi < time + end + error:
                        outside_alignment_window = True
        if not seen.issuperset(good):
            raise ValueError(
                f"{channel}: plot certificate omits a good journal reading in the window"
            )
        failures = list(quality["reasons"]) if self.enforce_cadence else []
        timing_failures = []
        if alignment_shortfall:
            timing_failures.append(
                "timestamp error does not cover clock alignment uncertainty"
            )
        if outside_alignment_window:
            timing_failures.append(
                "sample time support exceeds the clock alignment window"
            )
        if quality is not None and timing_failures:
            quality["status"] = "unresolved"
            quality["reasons"].extend(timing_failures)
        return failures + timing_failures

    def thermometer(self, descriptor, window):
        certificate, journal = self._certificate(descriptor, "journal_sha256")
        channel = name(required(descriptor, "temperature_coordinate"))
        if name(certificate["temperature_coordinate"]) != channel:
            raise ValueError("plot thermometer coordinate differs from its descriptor")
        window = tuple(window)
        if self.cooldown:
            if (
                self.temperature_sources.setdefault(channel, journal.digest)
                != journal.digest
            ):
                raise ValueError(
                    f"{channel}: cooldown temperature coordinate changed source journal"
                )
            cert = descriptor["sha256"]
            if (
                self.temperature_certificates.setdefault((window, channel), cert)
                != cert
            ):
                raise ValueError(
                    f"{channel}: cooldown uses different temperature certificates in one window"
                )
        reasons = self._samples(
            journal,
            channel,
            "K",
            certificate["samples"],
            "temperature_K",
            window,
            window,
        )
        if reasons:
            raise MissingReference(f"{channel}: {', '.join(reasons)}")

    def heater(self, descriptor, expected_branches, *, polarities=None):
        certificate, journal = self._certificate(descriptor, "source_journal_sha256")
        branches = keyed(certificate["branches"], lambda branch: name(branch["id"]))
        if not branches or branches.keys() != expected_branches.keys():
            raise ValueError("plot heater branch inventory differs from passport")
        used = set()
        cadence_failures = []
        whole = (
            interval(certificate["window_s"], strict=True) if self.cooldown else None
        )
        for identifier, branch in branches.items():
            voltage = name(branch["voltage_channel"])
            current = name(branch["current_channel"])
            if (voltage, current) != expected_branches[identifier]:
                raise ValueError(
                    f"{identifier}: plot electrical channels differ from passport"
                )
            if voltage == current or voltage in used or current in used:
                raise ValueError(
                    "plot heater branches must use distinct measured channels"
                )
            used.update((voltage, current))
            if branch.get("nonnegative_terminal_power") is not True:
                raise MissingReference(
                    f"{identifier}: no qualified dissipative polarity"
                )
            if (
                polarities is not None
                and branch["current_sign"] != polarities[identifier]
            ):
                raise ValueError(
                    f"{identifier}: plot current sign differs from passport"
                )
            if not branch["segments"]:
                raise MissingReference(
                    f"{identifier}: no continuous plot heater segment"
                )
            for segment in branch["segments"]:
                if segment["kind"] == "bounded_transition":
                    raise MissingReference(
                        f"{identifier}: bounded transition lacks journal samples"
                    )
                if segment["kind"] != "continuous":
                    raise ValueError(f"{identifier}: unknown electrical segment kind")
                for role, channel, unit in (
                    ("voltage", voltage, "V"),
                    ("current", current, "A"),
                ):
                    entry = segment[role]
                    if name(entry["channel"]) != channel or entry["unit"] != unit:
                        raise ValueError(
                            f"{identifier}: plot segment differs from branch channels or units"
                        )
                    reasons = self._samples(
                        journal,
                        channel,
                        unit,
                        entry["samples"],
                        "reading",
                        interval(segment["window_s"], strict=True),
                        whole,
                    )
                    if reasons:
                        cadence_failures.append(f"{channel}: {', '.join(reasons)}")
            if self.cooldown and len(branch["segments"]) > 1:
                # A cut between electrical segments must not hide a long gap
                # between the last good reading in one and the first in the next.
                for channel in (voltage, current):
                    quality = self._cadence(
                        journal, channel, whole, journal.good_in(channel, whole)
                    )
                    self.quality_by_window[whole][journal.digest, channel, whole] = (
                        quality
                    )
                    if self.enforce_cadence and quality["reasons"]:
                        cadence_failures.append(
                            f"{channel}: {', '.join(quality['reasons'])}"
                        )
        if cadence_failures:
            raise MissingReference("; ".join(cadence_failures))
