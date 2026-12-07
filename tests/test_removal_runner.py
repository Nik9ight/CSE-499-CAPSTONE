"""Dependency-free checks of Section 7 treatments, orchestration, and paired reporting."""
import csv
from functools import partial
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_cumulative as runner
from cumulative_experiments import make_spec as cumulative_spec
from experiment_io import atomic_json
from model_settings import normalize_router_config
from removal_experiments import VARIANTS, make_spec, variant_settings
from removal_reuse import prepare_reuse, import_reuse, file_hash


def test_dry_run_is_dependency_free_and_writes_nothing(tmp_path):
    result = subprocess.run([sys.executable, "-S", str(ROOT / "run_removals.py"),
                             "--dry-run", "--output-root", str(tmp_path / "unused")],
                            capture_output=True, text=True, check=True)
    specs = json.loads(result.stdout.split("\n", 1)[1])
    assert len(specs) == len({s["run_dir"] for s in specs}) == 78
    assert not (tmp_path / "unused").exists()
    for spec in specs:
        full = cumulative_spec(spec["dataset"], "I11", spec["seed"], ROOT / "data", tmp_path)
        treatment = variant_settings(spec["experiment"])
        assert spec["settings"] == {**full["settings"], **treatment}
        assert spec["evaluation"] == full["evaluation"]


def test_removals_change_only_the_named_component(tmp_path):
    expected_keys = (
        set(), {"use_visual_refinement"}, {"use_prev_cross_attention", "router_config"},
        {"use_freq"}, {"use_aspp"}, {"use_high_res_tail"},
        {"deep_supervision", "deep_supervision_loss_weight"}, {"text_fusion_mode"},
        {"text_fusion_mode"}, {"peal_loss_weight"}, {"router_config"}, {"router_config"},
        {"use_text", "peal_loss_weight", "router_config"},
    )
    full = variant_settings("W0")
    for variant, keys in zip(VARIANTS, expected_keys):
        settings = variant_settings(variant)
        assert {k for k in full if full[k] != settings[k]} == keys
        normalize_router_config(settings["router_config"])
    for w, i in (("W0", "I11"), ("W10", "I10")):
        assert make_spec("qata", w, 42, tmp_path, tmp_path)["settings"] == \
            cumulative_spec("qata", i, 42, tmp_path, tmp_path)["settings"]
    with pytest.raises(ValueError, match="Unknown removal"):
        variant_settings("W13")


def test_uniform_reference_preserves_each_removal_and_recipe(tmp_path):
    full = variant_settings("W7")
    assert variant_settings("W0", reference_model="W7") == full
    for variant in VARIANTS:
        if variant == "W7":
            continue
        original = make_spec("qata", variant, 42, tmp_path, tmp_path / "original")
        uniform = make_spec("qata", variant, 42, tmp_path, tmp_path / "uniform", reference_model="W7")
        expected = dict(original["settings"])
        # Removing hierarchy still uses the final text layer; do not overwrite it.
        if variant != "W8":
            expected["text_fusion_mode"] = "uniform"
        assert uniform["settings"] == expected
        assert uniform["evaluation"] == original["evaluation"]
        assert uniform["reference_model"] == "W7"
        assert uniform["reference_experiment"] == "W0"
        assert uniform["study"] == "uniform_full_model_removals"
        assert "I10" not in uniform["description"]
    with pytest.raises(ValueError, match="already uses uniform"):
        variant_settings("W7", reference_model="W7")


def test_requested_uniform_matrix_dry_run(tmp_path):
    variants = ["W1", "W2", "W3", "W4", "W5", "W6", "W9", "W10", "W11"]
    destination = tmp_path / "uniform"
    result = subprocess.run([
        sys.executable, "-S", str(ROOT / "run_removals.py"), "--dry-run",
        "--reference-model", "W7", "--datasets", "qata", "MosMed",
        "--seeds", "42", "1337", "2026", "--experiments", *variants,
        "--output-root", str(destination),
    ], capture_output=True, text=True, check=True)
    specs = json.loads(result.stdout.split("\n", 1)[1])
    assert len(specs) == len({s["run_dir"] for s in specs}) == 54
    assert all(s["settings"]["text_fusion_mode"] == "uniform" for s in specs)
    assert all(s["settings"]["vit_depth"] == 2 and s["settings"]["geometric_augmentation"] for s in specs)
    assert not any("reused_from" in s for s in specs)
    assert not destination.exists()


@pytest.mark.parametrize("options", [("--experiments", "W7"), ("--reuse-cumulative", "cumulative_results")])
def test_uniform_reference_rejects_redundant_or_incompatible_runs(options):
    result = subprocess.run([sys.executable, str(ROOT / "run_removals.py"), "--dry-run",
                             "--reference-model", "W7", *options], capture_output=True, text=True)
    assert result.returncode == 2


@pytest.mark.parametrize("options", [("--seeds", "42", "42"), ("--workers", "-1"),
                                     ("--experiments", "I11"), ("--seeds", "-1")])
def test_cli_rejects_invalid_studies(options):
    result = subprocess.run([sys.executable, str(ROOT / "run_removals.py"), "--dry-run", *options],
                            capture_output=True, text=True)
    assert result.returncode == 2


def test_full_matrix_resume_and_signed_paired_differences(tmp_path, monkeypatch):
    specs = [make_spec(d, w, s, tmp_path / "data", tmp_path)
             for d in ("qata", "MosMed") for s in (42, 1337, 2026) for w in VARIANTS]
    calls = []
    def worker(path, stage, log):
        spec = runner.read_json(path)
        calls.append((spec["experiment"], stage))
        directory = Path(spec["run_dir"])
        checkpoint = str(directory / "models/best.ckpt")
        if stage == "train":
            result = {"checkpoint": checkpoint}
        else:
            assert runner.read_json(directory / "train_result.json")["checkpoint"] == checkpoint
            # W1 is worse; W2 is better. Retain both signs in the report.
            score = {"W0": 0.8, "W1": 0.7, "W2": 0.85}.get(spec["experiment"], 0.8)
            result = dict(checkpoint=checkpoint, dataset=spec["dataset"], protocol="native",
                          threshold=0.5, use_tta=False, batch_size=32, test_cases=2,
                          test_macro_dice=score, test_macro_iou=0.6,
                          test_global_dice=0.8, test_global_iou=2/3)
        atomic_json(directory / f"{stage}_result.json", result)
        return 0
    monkeypatch.setattr(runner, "run_stage", worker)
    writer = partial(runner.write_results, removals=True)
    assert runner.execute(specs, tmp_path, results_writer=writer) == 0
    assert len(calls) == 156
    with (tmp_path / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 78
    for row in rows:
        expected = {"W1": 10.0, "W2": -5.0}.get(row["experiment"], 0.0)
        assert float(row["full_minus_removal_macro_dice_pp"]) == pytest.approx(expected)
        assert float(row["paired_mean_drop_pp"]) == pytest.approx(expected)
        assert int(row["paired_seeds"]) == 3
        assert float(row["paired_std_drop_pp"]) == 0
    assert runner.execute(specs, tmp_path, results_writer=writer) == 0
    assert len(calls) == 156


def test_missing_reference_does_not_invent_a_zero_effect(tmp_path):
    specs = [make_spec("qata", w, 42, tmp_path, tmp_path) for w in ("W0", "W1")]
    directory = Path(specs[1]["run_dir"])
    atomic_json(directory / "train_result.json", {"checkpoint": "best.ckpt"})
    atomic_json(directory / "test_result.json", dict(
        checkpoint="best.ckpt", dataset="qata", protocol="native", threshold=0.5,
        use_tta=False, batch_size=32, test_cases=2, test_macro_dice=0.7,
        test_macro_iou=0.6, test_global_dice=0.8, test_global_iou=2/3))
    runner.write_results(specs, tmp_path / "results.csv", removals=True)
    with (tmp_path / "results.csv").open() as handle:
        row = list(csv.DictReader(handle))[1]
    assert row["full_minus_removal_macro_dice_pp"] == row["paired_mean_drop_pp"] == ""
    assert row["paired_seeds"] == "0"


@pytest.fixture
def reuse_study(tmp_path):
    source = tmp_path / "cumulative"
    destination = tmp_path / "removals"
    fingerprints = {"qata": {"sha256": "same-inputs", "counts": {"Train": 2, "Val": 2, "Test": 2}}}
    specs, originals = [], []
    for removal, cumulative in (("W0", "I11"), ("W10", "I10")):
        original = cumulative_spec("qata", cumulative, 42, tmp_path / "data", source)
        originals.append(original)
        directory = Path(original["run_dir"])
        atomic_json(directory / "spec.json", original)
        checkpoint = directory / "models/best.ckpt"
        checkpoint.parent.mkdir()
        checkpoint.write_bytes(b"synthetic checkpoint; never loaded by a model")
        atomic_json(directory / "train_result.json", {"checkpoint": str(checkpoint), "best_epoch": 2})
        atomic_json(directory / "test_result.json", dict(
            checkpoint=str(checkpoint), dataset="qata", protocol="native", threshold=0.5,
            use_tta=False, batch_size=32, test_cases=2, test_macro_dice=0.8,
            test_macro_iou=0.6, test_global_dice=0.8, test_global_iou=2/3,
            precision="32", tta_sizes=[224]))
        (directory / "test_cases.csv").write_text("case_id,dice\na,0.8\nb,0.8\n")
        spec = make_spec("qata", removal, 42, tmp_path / "data", destination)
        spec.update(reuse_cumulative_root=str(source), reused_experiment=cumulative, reused_from=str(directory))
        specs.append(spec)
    init = source / "initializations/seed_42.pt"
    init.parent.mkdir()
    init.write_bytes(b"synthetic common initialization")
    atomic_json(source / "study_manifest.json", dict(
        schema_version=1, source_sha256="historical-code-hash", data=fingerprints, runs=originals))
    return specs, fingerprints, source, destination


def test_reuse_skips_both_phases_keeps_reference_scores_and_source_unchanged(reuse_study, monkeypatch):
    specs, fingerprints, source, destination = reuse_study
    before = {str(p): file_hash(p) for p in source.rglob("*") if p.is_file()}
    prepared = prepare_reuse(specs, fingerprints)
    assert not destination.exists()  # preparation is read-only
    import_reuse(prepared)
    monkeypatch.setattr(runner, "run_stage", lambda *args: pytest.fail("Reused run executed a worker"))
    writer = partial(runner.write_results, removals=True)
    assert runner.execute(specs, destination, results_writer=writer) == 0
    with (destination / "results.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [r["experiment"] for r in rows] == ["W0", "W10"]
    assert [r["reused_experiment"] for r in rows] == ["I11", "I10"]
    assert all(r["status"] == "completed" and float(r["full_macro_dice"]) == 0.8 for r in rows)
    assert all(float(r["full_minus_removal_macro_dice_pp"]) == 0 for r in rows)
    # New variants may extend the private archive. Resume must not overwrite it.
    local_init = Path(specs[0]["initialization_path"])
    local_init.write_bytes(local_init.read_bytes() + b" plus removal-specific tensors")
    assert prepare_reuse(specs, fingerprints) == prepared
    import_reuse(prepared)
    assert local_init.read_bytes().endswith(b"plus removal-specific tensors")
    assert runner.execute(specs, destination, results_writer=writer) == 0
    assert before == {str(p): file_hash(p) for p in source.rglob("*") if p.is_file()}


@pytest.mark.parametrize("problem", ["settings", "data", "incomplete", "protocol", "checkpoint",
                                     "initialization", "manifest", "cases", "precision"])
def test_reuse_rejects_incompatible_or_missing_artifacts(reuse_study, problem):
    specs, fingerprints, source, destination = reuse_study
    directory = Path(specs[0]["reused_from"])
    manifest_path = source / "study_manifest.json"
    manifest = runner.read_json(manifest_path)
    if problem == "settings":
        original = runner.read_json(directory / "spec.json")
        original["settings"]["gradient_checkpointing"] = True
        atomic_json(directory / "spec.json", original)
        manifest["runs"][0] = original
        atomic_json(manifest_path, manifest)
    elif problem == "data":
        fingerprints["qata"]["sha256"] = "different-inputs"
    elif problem in ("protocol", "precision"):
        result = runner.read_json(directory / "test_result.json")
        result["threshold" if problem == "protocol" else "precision"] = 0.4 if problem == "protocol" else "16"
        atomic_json(directory / "test_result.json", result)
    else:
        path = {"incomplete": directory / "test_result.json",
                "checkpoint": directory / "models/best.ckpt",
                "initialization": source / "initializations/seed_42.pt",
                "manifest": manifest_path, "cases": directory / "test_cases.csv"}[problem]
        path.unlink()
    with pytest.raises((ValueError, FileNotFoundError)):
        prepare_reuse(specs, fingerprints)
    assert not destination.exists()


def test_reuse_detects_source_changes_and_conflicting_destination(reuse_study):
    specs, fingerprints, source, destination = reuse_study
    prepared = prepare_reuse(specs, fingerprints)
    path = source / "qata/I11/seed_42/models/best.ckpt"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed during preflight"):
        import_reuse(prepared)
    assert not destination.exists()
    prepared = prepare_reuse(specs, fingerprints)
    atomic_json(Path(specs[0]["run_dir"]) / "train_result.json", {"checkpoint": "different"})
    with pytest.raises(ValueError, match="replace existing"):
        import_reuse(prepared)


def test_reuse_refuses_different_existing_initialization(reuse_study):
    specs, fingerprints, source, destination = reuse_study
    init = Path(specs[0]["initialization_path"])
    init.parent.mkdir(parents=True)
    init.write_bytes(b"different initialization")
    with pytest.raises(ValueError, match="Existing initialization differs"):
        prepare_reuse(specs, fingerprints)


def test_reuse_dry_run_plans_66_new_runs_without_loading_source(tmp_path):
    output = tmp_path / "removals"
    source = tmp_path / "cumulative"
    result = subprocess.run([sys.executable, "-S", str(ROOT / "run_removals.py"),
                             "--dry-run", "--reuse-cumulative", str(source), "--output-root", str(output)],
                            capture_output=True, text=True, check=True)
    header, payload = result.stdout.split("\n", 1)
    assert "66 train/test runs; 12 reused" in header
    specs = json.loads(payload)
    assert len(specs) == 78
    assert sum("reused_from" in s for s in specs) == 12
    assert not source.exists() and not output.exists()


def test_reuse_preflight_checks_inputs_but_does_not_import(reuse_study, monkeypatch):
    from types import SimpleNamespace
    specs, fingerprints, source, destination = reuse_study
    monkeypatch.setattr(runner, "validate_data", lambda specs: fingerprints)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: None)
    args = SimpleNamespace(output_root=destination, preflight_only=True, fail_fast=False)
    assert runner.run_study(specs, args, prepare_study=prepare_reuse, initialize_study=import_reuse) == 0
    assert not (destination / "initializations").exists()
    assert not (destination / "qata").exists()


def test_mixed_study_trains_only_new_rows_with_reused_initialization(reuse_study, monkeypatch):
    from types import SimpleNamespace
    specs, fingerprints, source, destination = reuse_study
    removal = make_spec("qata", "W1", 42, Path(specs[0]["data_root"]), destination)
    specs.insert(1, removal)
    monkeypatch.setattr(runner, "validate_data", lambda specs: fingerprints)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: None)
    calls = []
    def worker(path, stage, log):
        spec = runner.read_json(path)
        assert spec["experiment"] == "W1"
        assert Path(spec["initialization_path"]).read_bytes() == (source / "initializations/seed_42.pt").read_bytes()
        calls.append(stage)
        # Synthetic outputs exercise orchestration; no claimed model scores.
        result = runner.read_json(source / "qata/I11/seed_42" / f"{stage}_result.json")
        result["checkpoint"] = str(Path(spec["run_dir"]) / "models/best.ckpt")
        if stage == "test":
            result["test_macro_dice"] = 0.7
        atomic_json(Path(spec["run_dir"]) / f"{stage}_result.json", result)
        return 0
    monkeypatch.setattr(runner, "run_stage", worker)
    args = SimpleNamespace(output_root=destination, preflight_only=False, fail_fast=False)
    options = dict(prepare_study=prepare_reuse, initialize_study=import_reuse,
                   results_writer=partial(runner.write_results, removals=True))
    assert runner.run_study(specs, args, **options) == 0
    assert calls == ["train", "test"]
    with (destination / "results.csv").open() as handle:
        row = next(r for r in csv.DictReader(handle) if r["experiment"] == "W1")
    assert float(row["full_minus_removal_macro_dice_pp"]) == pytest.approx(10)
    assert runner.run_study(specs, args, **options) == 0
    assert calls == ["train", "test"]
    result_path = source / "qata/I11/seed_42/test_result.json"
    result = runner.read_json(result_path)
    result["test_macro_dice"] = 0.9
    atomic_json(result_path, result)
    with pytest.raises(ValueError, match="study settings changed"):
        runner.run_study(specs, args, **options)


def test_reuse_resolves_copied_checkpoint_paths(reuse_study):
    specs, fingerprints, source, destination = reuse_study
    directory = Path(specs[0]["reused_from"])
    for stage in ("train", "test"):
        path = directory / f"{stage}_result.json"
        result = runner.read_json(path)
        result["checkpoint"] = r"C:\old-study\models\best.ckpt"
        atomic_json(path, result)
    prepared = prepare_reuse(specs, fingerprints)
    expected = str(directory / "models/best.ckpt")
    assert prepared["runs"][0]["training"]["checkpoint"] == expected
    assert prepared["runs"][0]["testing"]["checkpoint"] == expected
