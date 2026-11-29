"""Validate and import completed cumulative references without modifying their study."""
import hashlib
import os
from pathlib import Path
import shutil
import tempfile

from experiment_io import atomic_json
from model_settings import normalize_router_config
from removal_experiments import REUSABLE_VARIANTS
from run_cumulative import completed, read_json


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_settings(settings):
    return {**settings, "router_config": normalize_router_config(settings.get("router_config"))}


def prepare_reuse(specs, fingerprints):
    """Read-only preflight; missing or incompatible references never trigger retraining."""
    runs, initializations = [], {}
    for spec in specs:
        if "reused_from" not in spec:
            continue
        source = Path(spec["reused_from"])
        root = Path(spec["reuse_cumulative_root"])
        source_spec = read_json(source / "spec.json")
        manifest = read_json(root / "study_manifest.json")
        identity = (spec["dataset"], REUSABLE_VARIANTS[spec["experiment"]], spec["seed"])
        if tuple(source_spec.get(k) for k in ("dataset", "experiment", "seed")) != identity:
            raise ValueError(f"Missing or mismatched cumulative spec: {source}")
        if source_spec not in manifest.get("runs", []):
            raise ValueError(f"Cumulative spec is absent from its study manifest: {source}")
        if not manifest.get("source_sha256"):
            raise ValueError(f"Missing source-code provenance in {root / 'study_manifest.json'}")
        if normalized_settings(source_spec["settings"]) != normalized_settings(spec["settings"]):
            raise ValueError(f"Cumulative training settings differ from current {spec['experiment']}: {source}")
        if source_spec.get("evaluation") != spec["evaluation"]:
            raise ValueError(f"Cumulative evaluation settings differ: {source}")
        if manifest.get("data", {}).get(spec["dataset"]) != fingerprints[spec["dataset"]]:
            raise ValueError(f"Cumulative data fingerprint differs: {source}")
        if not completed({**source_spec, "run_dir": str(source)}):
            raise ValueError(f"Cumulative run is incomplete: {source}")
        training = read_json(source / "train_result.json")
        testing = read_json(source / "test_result.json")
        if testing.get("precision") != "32" or testing.get("tta_sizes") != [224]:
            raise ValueError(f"Cumulative test must use native 224 FP32 evaluation: {source}")
        # Resolve copied studies on this machine, rather than trust old absolute paths.
        basename = training["checkpoint"].replace("\\", "/").rsplit("/", 1)[-1]
        if not basename.startswith("best") or not basename.endswith(".ckpt"):
            raise ValueError(f"Expected best validation checkpoint in {source}")
        checkpoint = source / "models" / basename
        init_source = root / "initializations" / f"seed_{spec['seed']}.pt"
        files = [root / "study_manifest.json", source / "spec.json",
                 source / "train_result.json", source / "test_result.json",
                 source / "test_cases.csv", checkpoint, init_source]
        hashes = {str(p): file_hash(p) for p in files}
        train_copy = {**training, "checkpoint": str(checkpoint)}
        test_copy = {**testing, "checkpoint": str(checkpoint)}
        runs.append({"run_dir": spec["run_dir"], "source": str(source),
                     "experiment": spec["experiment"], "source_experiment": identity[1],
                     "source_sha256": manifest["source_sha256"], "files": hashes,
                     "training": train_copy, "testing": test_copy})
        init = {"source": str(init_source), "sha256": hashes[str(init_source)],
                "destination": spec["initialization_path"]}
        previous = initializations.setdefault(spec["seed"], init)
        if previous != init:
            raise ValueError(f"Inconsistent common initialization for seed {spec['seed']}")
    if not runs:
        return {}
    # Do not adopt old reference results after other removals have already trained
    # with a different initialization. Normal resume has a provenance marker.
    for init in initializations.values():
        destination = Path(init["destination"])
        marker = destination.with_suffix(".reuse.json")
        if marker.exists():
            if read_json(marker) != init or not destination.is_file():
                raise ValueError(f"Reused initialization provenance changed or archive missing: {destination}")
        elif destination.exists() and file_hash(destination) != init["sha256"]:
            raise ValueError(f"Existing initialization differs; use a new output root: {destination}")
    return {"runs": runs, "initializations": list(initializations.values())}


def copy_atomic(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    os.close(fd)
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def import_reuse(prepared):
    """Called under the destination study lock, after successful preflight."""
    if not prepared:
        return
    # Check every source before writing any imported artifact.
    for run in prepared["runs"]:
        for path, expected in run["files"].items():
            if file_hash(path) != expected:
                raise ValueError(f"Cumulative artifact changed during preflight: {path}")
        for name, result in (("train_result.json", run["training"]), ("test_result.json", run["testing"])):
            target = Path(run["run_dir"]) / name
            if target.exists() and read_json(target) != result:
                raise ValueError(f"Refusing to replace existing removal results: {target}")
    for init in prepared["initializations"]:
        destination = Path(init["destination"])
        marker = destination.with_suffix(".reuse.json")
        if not marker.exists():
            copy_atomic(init["source"], destination)
            atomic_json(marker, init)
        # Preserve any extra tensors the new removals added on an earlier attempt.
    for run in prepared["runs"]:
        directory = Path(run["run_dir"])
        copy_atomic(Path(run["source"]) / "test_cases.csv", directory / "test_cases.csv")
        atomic_json(directory / "reuse.json", run)
        atomic_json(directory / "train_result.json", run["training"])
        atomic_json(directory / "test_result.json", run["testing"])
        print(f"Reused {run['source_experiment']} as {run['experiment']}: {run['source']}", flush=True)
