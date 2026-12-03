import hashlib
import json
import math
from importlib import import_module
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from cvtl_v2.contracts import (
    ContractError,
    build_receipt,
    export_synthetic_run,
    load_inference_config,
    load_journal,
    load_passport,
)

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def legacy(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT))
    return import_module("tools.contact_flow.examples")


@pytest.fixture
def fixture_data(legacy):
    journal, passport = legacy.analytic_case()
    return {
        "journal": journal,
        "passport": passport,
        "truth": legacy.build_truth(),
        "jump_ts": [12.0],
    }


@pytest.fixture
def config():
    return {
        "schema_version": 1,
        "target_quantity": "q_c",
        "model": {
            "node_count": 1,
            "boundary_mode": "stage2_boundary",
            "parameters": {"capacity_J_K": 10.0},
        },
        "noise_model": "white",
        "windows": {"lengths_s": [6, 12, 24], "step_s": 6},
        "seed": 20261124,
        "holdout_policy": {"exclude_holdout_sections": True, "exclude_c2": True},
    }


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return path


def test_repository_inference_config_is_reusable():
    data = load_inference_config(ROOT / "python" / "inference-config.yaml")
    assert data["schema_version"] == 1 and data["target_quantity"] == "q_c"
    assert not {"journal_ref", "passport_ref"}.intersection(data)


def test_export_legacy_fixtures_is_compatible_with_unchanged_analyzer(tmp_path, legacy):
    analyzer = import_module("tools.contact_flow.analyze")
    for case, build, jump in (
        ("analytic", legacy.analytic_case, 12),
        ("bench", legacy.bench_case, 15),
    ):
        journal, passport = build()
        truth = legacy.build_truth()
        public, private = tmp_path / case / "public", tmp_path / case / "checker"
        paths = export_synthetic_run(
            public,
            private,
            journal=journal,
            passport=passport,
            truth=truth,
            jump_ts=(jump,),
        )
        assert {p.name for p in public.iterdir()} == {
            "normalized-journal.json",
            "assembly-passport.json",
        }
        assert list(private.iterdir()) == [private / "truth-reference.json"]
        loaded = load_journal(paths["journal"]), load_passport(paths["passport"])
        assert loaded == (journal, passport)
        for kind in ("journal", "passport"):
            assert "truth-reference" not in paths[kind].read_text(encoding="utf-8")
        result = analyzer.analyze(*loaded)
        reference = json.loads(paths["truth"].read_bytes())
        assert reference == truth
        expected = reference["cases"][case]["windows"]
        assert {r["window_id"] for r in result["windows"]} == set(expected)
        for row in result["windows"]:
            assert row["status"] == "conditional_estimate"
            for key in ("E_h_J", "E_B_J", "delta_H_object_J", "qc_W"):
                assert row[key] == pytest.approx(
                    expected[row["window_id"]][key], rel=0, abs=1e-9
                )


@pytest.mark.parametrize(
    "key", ["truth", "Private_side", "qc_true_W", "contact_energy_J", "held-out"]
)
def test_forbidden_keys_in_legacy_extension_fields(tmp_path, fixture_data, key):
    journal = fixture_data["journal"]
    journal["commands"][0]["metadata"] = [{"nested": {key: 0}}]
    with pytest.raises(ContractError, match="private_or_truth_field"):
        load_journal(write_json(tmp_path / "journal.json", journal))
    with pytest.raises(ContractError, match="private_or_truth_field"):
        export_synthetic_run(tmp_path / "public", tmp_path / "checker", **fixture_data)
    assert not (tmp_path / "public").exists()
    assert not (tmp_path / "checker").exists()


def test_passport_physical_nulls_preserved(tmp_path, legacy):
    _, passport = legacy.unknown_case()
    passport["parts"][0]["mass_kg"] = None
    passport["parts"][0]["model"] = None
    passport["field_correction"].update(status="unvalidated", constant_W=None)
    path = write_json(tmp_path / "passport.json", passport)
    loaded = load_passport(path)
    assert loaded == passport
    assert loaded["parts"][0]["mass_kg"] is None
    assert loaded["parts"][0]["model"] is None
    assert loaded["background"]["constant_W"] is None
    assert loaded["field_correction"]["constant_W"] is None
    # Canonical schema leaves unknown covariance entries untyped.
    passport["uncertainty"]["covariance"] = [[{"qc_true_W": 0}]]
    with pytest.raises(ContractError, match="private_or_truth_field"):
        load_passport(write_json(path, passport))


@pytest.mark.parametrize(
    "change", ["no_commands", "undeclared_channel", "bad_aperture", "no_good_value"]
)
def test_journal_rejects_schema_and_record_errors(tmp_path, fixture_data, change):
    journal = fixture_data["journal"]
    if change == "no_commands":
        del journal["commands"]
    else:
        field, value = {
            "undeclared_channel": ("channel", "undefined"),
            "bad_aperture": ("aperture_start_s", 1),
            "no_good_value": ("value", None),
        }[change]
        journal["records"][0][field] = value
    with pytest.raises(ContractError):
        load_journal(write_json(tmp_path / "journal.json", journal))


@pytest.mark.parametrize(
    "target,mode,noise",
    [
        ("q_c", "stage2_boundary", "white"),
        ("N", "coupled_stage2", "ar1"),
        ("Q_2", "coupled_stage2", "gp"),
    ],
)
def test_config_v1_variants(tmp_path, config, target, mode, noise):
    schema = json.loads(
        (ROOT / "python/schemas/inference-config.schema.json").read_bytes()
    )
    Draft202012Validator.check_schema(schema)
    config.update(target_quantity=target, noise_model=noise)
    config["model"].update(boundary_mode=mode, spline_nodes=[2.0, 3.875, 5.0])
    Draft202012Validator(schema).validate(config)
    assert load_inference_config(write_json(tmp_path / "config.json", config)) == config


@pytest.mark.parametrize(
    "field,value",
    [
        ("schema_version", 2),
        ("target_quantity", "qc"),
        ("noise_model", "pink"),
        ("seed", -1),
        ("holdout_policy", {"exclude_holdout_sections": False, "exclude_c2": True}),
        ("holdout_policy", {"exclude_holdout_sections": True, "exclude_c2": 1}),
        ("holdout_policy", {"exclude_holdout_sections": True}),
        ("holdout_policy", {"exclude_c2": True}),
        ("windows", {"lengths_s": [6, 0], "step_s": 6}),
        ("windows", {"lengths_s": [6], "step_s": 0}),
        ("windows", {"lengths_s": [6], "step_s": 6, "origin_s": 0}),
        ("running_noise", "white"),
        ("holdout_sections", []),
        ("truth_ref", {}),
    ],
)
def test_config_rejects_invalid_or_out_of_contract_fields(
    tmp_path, config, field, value
):
    config[field] = value
    with pytest.raises(ContractError):
        load_inference_config(write_json(tmp_path / "config.json", config))


@pytest.mark.parametrize(
    "field",
    [
        "schema_version",
        "target_quantity",
        "model",
        "noise_model",
        "windows",
        "seed",
        "holdout_policy",
    ],
)
def test_config_requires_explicit_v1_fields(tmp_path, config, field):
    del config[field]
    with pytest.raises(ContractError, match="required"):
        load_inference_config(write_json(tmp_path / "config.json", config))


@pytest.mark.parametrize(
    "field,value",
    [
        ("node_count", 0),
        ("boundary_mode", "coupled"),
        ("parameters", [1]),
        ("parameters", {"Private_ordinate": 1}),
        ("spline_nodes", [5, 3]),
        ("running_noise", "white"),
    ],
)
def test_config_validates_nested_model(tmp_path, config, field, value):
    config["model"][field] = value
    with pytest.raises(ContractError):
        load_inference_config(write_json(tmp_path / "config.json", config))


def test_strict_config_yaml_and_json_decoding(tmp_path, config):
    path = tmp_path / "inference-config.yaml"
    yaml_config = """\
schema_version: 1
target_quantity: q_c
model: {node_count: 1, boundary_mode: stage2_boundary, parameters: {capacity_J_K: 10.0}}
noise_model: white
windows: {lengths_s: [6, 12, 24], step_s: 6}
seed: 20261124
holdout_policy:
  exclude_holdout_sections: true
  exclude_c2: true
"""
    path.write_text(yaml_config, encoding="utf-8")
    assert load_inference_config(path) == config
    for invalid in (
        yaml_config + "  exclude_c2: true\n",
        yaml_config.replace("exclude_c2: true", "exclude_c2: yes"),
        yaml_config.replace("capacity_J_K: 10.0", "capacity_J_K: .inf"),
        yaml_config.replace("capacity_J_K: 10.0", "capacity_J_K: &loop [*loop]"),
    ):
        path.write_text(invalid, encoding="utf-8")
        with pytest.raises(ContractError):
            load_inference_config(path)
    path = tmp_path / "inference-config.json"
    path.write_text(json.dumps(config)[:-1] + ', "seed": 20261124}', encoding="utf-8")
    with pytest.raises(ContractError, match="duplicate key"):
        load_inference_config(path)


@pytest.fixture
def referenced(tmp_path, config, fixture_data):
    records = tmp_path / "records"
    records.mkdir()
    settings = tmp_path / "settings"
    settings.mkdir()
    journal_path = write_json(records / "journal.json", fixture_data["journal"])
    passport_path = write_json(records / "passport.json", fixture_data["passport"])
    for name, path in (("journal", journal_path), ("passport", passport_path)):
        config[f"{name}_ref"] = {
            "path": f"../records/{path.name}",
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest().upper(),
        }
    return (
        journal_path,
        passport_path,
        write_json(settings / "inference-config.json", config),
    )


@pytest.mark.parametrize(
    "path", ["/tmp/journal.json", "C:/journal.json", "a\\journal.json", "a\x00b"]
)
def test_config_refs_only_accept_portable_relative_paths(tmp_path, config, path):
    config["journal_ref"] = {"path": path, "sha256": "0" * 64}
    with pytest.raises(ContractError, match="pattern"):
        load_inference_config(write_json(tmp_path / "config.json", config))


def test_config_verifies_reference_bytes_from_config_directory(
    referenced, config, tmp_path, monkeypatch
):
    journal_path, _, config_path = referenced
    monkeypatch.chdir(tmp_path / "records")
    assert load_inference_config(config_path) == config
    journal_path.write_bytes(journal_path.read_bytes() + b"\n")
    with pytest.raises(ContractError, match="SHA-256 mismatch for journal_ref"):
        load_inference_config(config_path)
    with pytest.raises(ContractError, match="SHA-256 mismatch for journal_ref"):
        build_receipt(*referenced, "2026.12", output_dir=tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("kind", ["journal", "passport"])
def test_matching_digest_does_not_admit_oracle_file(
    tmp_path, config, fixture_data, kind
):
    target = write_json(tmp_path / "truth-reference.json", fixture_data["truth"])
    config[f"{kind}_ref"] = {
        "path": target.name,
        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
    }
    with pytest.raises(ContractError, match="private_or_truth_field"):
        load_inference_config(write_json(tmp_path / "config.json", config))


def test_receipt_binds_raw_bytes_and_code_version(referenced, tmp_path):
    out = tmp_path / "out"
    receipt = build_receipt(*referenced, "v2-commit", output_dir=out)
    assert set(receipt) == {
        "schema_version",
        "code_version",
        "journal",
        "passport",
        "config",
    }
    assert receipt["schema_version"] == 1
    assert receipt["code_version"] == "v2-commit"
    for kind, path in zip(("journal", "passport", "config"), referenced, strict=True):
        assert receipt[kind] == {
            "schema_version": 1,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    before = (out / "receipt.json").read_bytes()
    assert json.loads(before) == receipt
    with pytest.raises(FileExistsError):
        build_receipt(*referenced, "other-version", output_dir=out)
    assert (out / "receipt.json").read_bytes() == before


def test_receipt_rejects_wrong_paths_and_assemblies(
    referenced, tmp_path, config, fixture_data
):
    journal_path, passport_path, config_path = referenced
    copy_path = tmp_path / "journal-copy.json"
    copy_path.write_bytes(journal_path.read_bytes())
    with pytest.raises(ContractError, match="does not name the supplied journal"):
        build_receipt(copy_path, passport_path, config_path, "v2")
    del config["journal_ref"], config["passport_ref"]
    write_json(config_path, config)
    fixture_data["passport"]["assembly_id"] = "different-assembly"
    write_json(passport_path, fixture_data["passport"])
    with pytest.raises(ContractError, match="assembly_id do not match"):
        build_receipt(*referenced, "v2")


def test_receipt_without_optional_refs_and_heldout_guard(
    tmp_path, config, fixture_data
):
    journal, passport = fixture_data["journal"], fixture_data["passport"]
    j = write_json(tmp_path / "journal.json", journal)
    p = write_json(tmp_path / "passport.json", passport)
    c = write_json(tmp_path / "inference-config.json", config)
    assert build_receipt(j, p, c, "v2")["code_version"] == "v2"
    journal["snapshot"]["provenance"] = [{"holdout_sections": []}]
    with pytest.raises(ContractError, match="private_or_truth_field"):
        build_receipt(write_json(j, journal), p, c, "v2")


@pytest.mark.parametrize(
    "change,reason",
    [
        ("same", "disjoint"),
        ("nested", "disjoint"),
        ("link", "disjoint"),
        ("external", "test_only"),
        ("owner", "test_only"),
        ("duplicate_time", "strictly increasing"),
        ("reordered_time", "strictly increasing"),
        ("linear", "previous"),
        ("missing_sense", "good record"),
        ("wrong_jump", "exact observed"),
        ("missing_jump", "exact observed"),
        ("extra_jump", "exact observed"),
        ("unordered_jumps", "strictly increasing"),
        ("masked_jump", "cannot resolve exact jump"),
        ("nonfinite", "nonfinite"),
    ],
)
def test_invalid_synthetic_exports_fail_before_writes(
    tmp_path, fixture_data, change, reason
):
    journal, passport = fixture_data["journal"], fixture_data["passport"]
    public, private = tmp_path / "public", tmp_path / "checker"
    if change == "same":
        private = public
    elif change == "nested":
        private = public / "nested"
    elif change == "link":
        private.symlink_to(public, target_is_directory=True)
    elif change == "external":
        journal["origin"]["kind"] = "external"
    elif change == "owner":
        passport["status"] = "owner_accepted"
    elif change == "duplicate_time":
        journal["records"].append(journal["records"][0])
    elif change == "reordered_time":
        journal["records"].reverse()
    elif change == "linear":
        journal["channels"]["I_sense"]["reconstruction"] = "linear"
    elif change == "missing_sense":
        journal["records"] = [
            r for r in journal["records"] if r["channel"] != "I_sense"
        ]
    elif change == "wrong_jump":
        fixture_data["jump_ts"] = [math.nextafter(12.0, 13.0)]
    elif change == "missing_jump":
        fixture_data["jump_ts"] = []
    elif change == "extra_jump":
        fixture_data["jump_ts"] = [12.0, 13.0]
    elif change == "unordered_jumps":
        fixture_data["jump_ts"] = [13.0, 12.0]
    elif change == "masked_jump":
        row = next(
            r
            for r in journal["records"]
            if r["channel"] == "U_sense" and r["t_s"] == 12
        )
        row.update(quality="bad", value=None)
    else:
        fixture_data["truth"] = {"qc_true_W": [float("nan")]}
    with pytest.raises(ContractError, match=reason):
        export_synthetic_run(public, private, **fixture_data)
    assert not public.exists()
    assert not private.exists()


def test_async_exact_u_i_steps_and_no_overwrite(tmp_path, fixture_data):
    journal = fixture_data["journal"]
    for row in journal["records"]:
        if row["channel"] == "I_sense":
            for field in (
                "t_s",
                "available_at_s",
                "aperture_start_s",
                "aperture_end_s",
            ):
                row[field] += 0.375
            if row["t_s"] >= 12.375:
                row["value"] = 0.625
    fixture_data["jump_ts"] = (12.0, 12.375)
    public, private = tmp_path / "public", tmp_path / "checker"
    paths = export_synthetic_run(public, private, **fixture_data)
    before = paths["truth"].read_bytes()
    fixture_data["truth"] = {"qc_true_W": 123}
    with pytest.raises(FileExistsError):
        export_synthetic_run(public, private, **fixture_data)
    assert paths["truth"].read_bytes() == before


def test_export_rejects_case_insensitive_directory_alias(tmp_path, fixture_data):
    public, private = tmp_path / "public", tmp_path / "PUBLIC"
    public.mkdir()
    if not private.exists():
        pytest.skip("filesystem uses case-sensitive path names")
    with pytest.raises(ContractError, match="disjoint"):
        export_synthetic_run(public, private, **fixture_data)
    assert not list(public.iterdir())
