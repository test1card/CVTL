"""Bind stationary plot certificate readings to the frozen journal v1 records."""

import hashlib
import json
from decimal import Decimal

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


class PlotSources:
    def __init__(self, base, paths, allowed, *, origin, assembly_id=None, primary=None):
        if origin not in {"physical", "test_only"}:
            raise ValueError("unknown planned plot origin")
        self.base = base
        self.paths = paths
        self.allowed = allowed
        self.origin = origin
        self.assembly_id = assembly_id
        self.primary = primary
        self.journals = {}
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
            for row in journal["records"]:
                channel_records = records.setdefault(row["channel"], {})
                time = rational(row["t_s"])
                if time in channel_records:
                    raise ValueError(f"{row['channel']}: duplicate journal time {time}")
                channel_records[time] = row
            self.journals[digest] = journal["channels"], records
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

    @staticmethod
    def _samples(journal, channel, unit, samples, reading, window):
        channels, records = journal
        if channel not in channels or channels[channel]["unit"] != unit:
            raise ValueError(f"{channel}: plot channel absent or journal unit mismatch")
        if not samples:
            raise MissingReference(f"{channel}: no plot certificate samples")
        channel_records = records.get(channel, {})
        seen = set()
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
        a, b = window
        if any(
            a <= time <= b and row["quality"] == "good" and time not in seen
            for time, row in channel_records.items()
        ):
            raise ValueError(
                f"{channel}: plot certificate omits a good journal reading in the window"
            )

    def thermometer(self, descriptor, window):
        certificate, journal = self._certificate(descriptor, "journal_sha256")
        channel = name(required(descriptor, "temperature_coordinate"))
        if name(certificate["temperature_coordinate"]) != channel:
            raise ValueError("plot thermometer coordinate differs from its descriptor")
        self._samples(
            journal, channel, "K", certificate["samples"], "temperature_K", window
        )

    def heater(self, descriptor, expected_branches, *, polarities=None):
        certificate, journal = self._certificate(descriptor, "source_journal_sha256")
        branches = keyed(certificate["branches"], lambda branch: name(branch["id"]))
        if not branches or branches.keys() != expected_branches.keys():
            raise ValueError("plot heater branch inventory differs from passport")
        used = set()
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
                    self._samples(
                        journal,
                        channel,
                        unit,
                        entry["samples"],
                        "reading",
                        interval(segment["window_s"], strict=True),
                    )
