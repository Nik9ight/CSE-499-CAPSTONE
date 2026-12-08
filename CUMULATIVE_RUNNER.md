# Run the 72 cumulative experiments on a cloud GPU

`run_cumulative.sh` runs **I0–I11 × qata/MosMed × seeds 42, 1337, 2026**. Both training and testing use **batch size 32**. Each training process finishes before a separate process tests its best validation checkpoint. The consolidated result is `<output-root>/results.csv`, with one row per run, including pending/failed/completed status.

## Start

Use a CUDA-enabled PyTorch environment with the dependencies in `requirements.txt` installed. Copy the project code and both datasets to the cloud machine. Run from a terminal session that will remain alive, such as tmux. Use persistent storage for the output directory.

Expected data layout, including case-sensitive dataset and folder names:

```text
/workspace/data/
  qata/
    Train/Images/    Train/GTs/
    Val/Images/      Val/GTs/
    Test/Images/     Test/GTs/
    prompt/train.csv
    prompt/val.csv
    prompt/test.csv
  MosMed/
    ...same layout...
```

Prompt CSVs need `Image,Description` columns, with `Image` matching each image filename, including its extension. Image-only models themselves never load prompts or BERT; the batch preflight checks prompts because later rows require them.

`kvasir` is also supported by the cumulative runner, removal runner, and I11/W7
visualizer. Select it explicitly with `--datasets kvasir` (or `--dataset kvasir`
for visualization). Omitting `--datasets` continues to select `qata MosMed`.
To run all three, pass `--datasets qata MosMed kvasir`.

Extract the supplied `kvasir.zip` from `s3://amzn-s3-runpod-cse499b/kvasir.zip` so
the following paths exist under your `--data-root`:

```text
<data-root>/kvasir/
  Train/Images/    Train/GTs/
  Val/Images/      Val/GTs/
  Test/Images/     Test/GTs/
  prompt/train.csv
  prompt/val.csv
  prompt/test.csv
```

The folder name is lowercase `kvasir`; split names remain `Train`, `Val`, and
`Test`. `--data-root` is the parent of `kvasir/`. The existing RGB image/binary
mask loader, prompt checks, and I0–I11/W0–W12 recipes apply unchanged, including
geometric augmentation during training and the configured text encoder.

```bash
# Preview Kvasir I0–I10, seed 42.
bash run_cumulative.sh --datasets kvasir --seeds 42 \
  --experiments I0 I1 I2 I3 I4 I5 I6 I7 I8 I9 I10 \
  --output-root cumulative_results_kvasir_seed42 --dry-run

# Train and test those runs; use --preflight-only to check the setup first.
bash run_cumulative.sh --datasets kvasir --seeds 42 \
  --experiments I0 I1 I2 I3 I4 I5 I6 I7 I8 I9 I10 \
  --output-root cumulative_results_kvasir_seed42

# Kvasir component removals, excluding W0 and W10.
bash run_removals.sh --datasets kvasir --seeds 42 \
  --experiments W1 W2 W3 W4 W5 W6 W7 W8 W9 W11 W12 \
  --output-root removal_results_kvasir_seed42
```

These examples assume `./data/kvasir`; supply `--data-root` for another parent
directory. CPU affinity can still be applied with `taskset -c "$ECORE_CPUS"`
after identifying the efficiency-core IDs. Use new study output directories for
this code version: the manifest checks the source hash when resuming older runs.

```bash
# List all 72 resolved configurations; works without PyTorch or local datasets.
bash run_cumulative.sh --dry-run

# Verify dataset/prompt files, CUDA, and tiny-model regression tests.
# This does not start any full dataset training run.
bash run_cumulative.sh \
  --data-root /workspace/data \
  --output-root /workspace/results/cumulative72 \
  --preflight-only

# Launch all 72 train → test pairs.
bash run_cumulative.sh \
  --data-root /workspace/data \
  --output-root /workspace/results/cumulative72
```

If the environment's Python is not `python3`, select it explicitly:

```bash
PYTHON=/opt/conda/bin/python bash run_cumulative.sh \
  --data-root /workspace/data \
  --output-root /workspace/results/cumulative72
```

The runner uses one visible GPU, respecting `CUDA_VISIBLE_DEVICES`. It does not provision a cloud instance or install dependencies. Preflight also runs the cumulative model regression tests using tiny local encoders, including two miniature CPU training/evaluation integrations. A failed preflight stops before the full study. Pretrained weights for the real runs are fetched by the existing model/tokenizer loaders into the project's configured `lib/` cache when absent.

## What runs

| ID | Addition / treatment |
|---|---|
| I0 | Image-only ConvNeXt, common feature interface, UNETR decoder, bilinear output |
| I1 | Add visual self-attention/MLP refinement |
| I2 | Add previous-stage memory |
| I3 | Add frequency enhancement |
| I4 | Add ASPP |
| I5 | Add high-resolution stems and learned upsampling |
| I6 | Add deep supervision; strong image-only reference |
| I7 | Add frozen BERT final-layer text guidance |
| I8 | Use fixed uniform mixtures in four text-depth groups |
| I9 | Learn the within-group mixtures |
| I10 | Add PEAL |
| I11 | Add joint regional routing; full architecture |

The recipe is resolved by `cumulative_experiments.py`, independently of edits to common training values in `Config.py`: depth 2, image size 224, 201 maximum epochs, five warmup/frozen-backbone epochs, LR 3e-4 for heads and 3e-5 for the backbone, early-stopping patience 20 and min_delta 5e-4. Every row trains independently. Shared untrained parameter tensors are cached by seed/name/shape across variants; pretrained backbone/BERT weights are excluded from that cache.

**Batch-32 protocol choices:** gradient checkpointing is off by default, and training uses `16-mixed`. Add `--checkpointing` to enable activation recomputation for a whole study; `--no-checkpointing` explicitly keeps the default. Use a separate output directory when changing checkpointing or precision. The runner never silently reduces the requested batch size on OOM. Small final batches are retained; preflight rejects a training split whose final batch would contain only one case when ASPP is used.

**Augmentation:** the current resolved recipe enables geometric transforms for every row, alongside photometric augmentation. `make_spec()` currently fixes `geometric_augmentation=True`, so the legacy `--legacy-geometric-augmentation` flag does not change it. The resolved value is recorded in every run and the result CSV. Older results with another augmentation policy should not be inserted into this study.

**Testing:** E0/native protocol, FP32, one 224 × 224 forward, threshold 0.5, no TTA. Saved calibration files are ignored. Test data is never used for checkpoint or threshold selection. This runner does not execute the plan's optional calibrated/TTA, boundary-metric, or router-removal studies.

## Results and resume

### Separate depth-4 study: QaTa I8/I9/I10, seed 42

`--vit-depth` sets the number of transformer blocks **per cascade stage** and
defaults to 2. Depth 4 means 16 blocks across the four stages. The value is saved
in each run's specification, model/checkpoint settings, and `results.csv`.
Testing restores the depth from the selected checkpoint.

From the project directory in the cloud GPU Python environment:

```bash
bash run_cumulative.sh \
  --datasets qata \
  --seeds 42 \
  --experiments I8 I9 I10 \
  --vit-depth 4 \
  --output-root cumulative_results_qata_depth4_seed42
```

This schedules **three independent train/test pairs**. The batch size stays 32,
training precision stays `16-mixed`, geometric augmentation stays on, and
gradient checkpointing stays off. The stochastic-depth maximum remains 0.2,
distributed across the 16 blocks. `Config.py` does not need editing.
Use `--data-root` if your dataset parent is not the project's `data/` directory.
Add `--dry-run` to inspect the specifications, or `--preflight-only` to validate
data, CUDA, and tiny-model checks before full training. Tiny-model checks do not
establish whether the real depth-4 batch fits in GPU memory.

If activation memory requires it, add `--checkpointing` and use a different
output directory, such as `cumulative_results_qata_depth4_seed42_checkpointed`.
There is no automatic checkpointing or batch-size fallback. For a matched depth
comparison, use the same checkpointing policy for its depth-2 reference.

Keep depth-4 outputs separate from depth-2 outputs and rerun the exact command
to resume. Changing depth inside an existing study is rejected by the manifest
and run-configuration checks. Use a new output directory for this code version;
older study manifests also check the source hash.

### Run artifacts

```text
<output-root>/
  results.csv                   # one consolidated table, 72 rows by default
  study_manifest.json           # configurations, source hash, input hashes/counts
  initializations/seed_42.pt    # shared untrained tensors; also 1337 and 2026
  qata/I0/seed_42/
    spec.json
    run_config.json
    state.json
    train.log
    test.log
    train_result.json
    test_result.json
    test_cases.csv
    training/version_*/metrics.csv
    models/best*.ckpt
  ...remaining dataset/variant/seed directories...
```

`results.csv` is rewritten atomically after each phase. It contains the configuration, best validation Dice/IoU, best epoch, epochs/optimizer steps, test macro/global Dice and IoU, case count, phase durations/attempts, checkpoint location, and errors. Best validation IoU is derived from the corresponding pooled Dice using `Dice / (2 - Dice)`. Test metrics are computed from predictions.

It also contains paired macro-Dice differences in percentage points versus the preceding variant, I0, and I6. These cells fill when both matching seed results exist. Mean and sample standard deviation across completed seeds are repeated on each completed row of the same dataset/variant; `completed_seeds` makes partial summaries explicit. Individual scores are on [0,1]. No failed/missing score is replaced by zero.

**Resume with the identical launch command and output directory.** Completed train/test pairs are skipped. If training completed but testing failed, only testing repeats. Interrupted training starts again from the beginning; only the best validation checkpoint is saved.

By default, a failed run is recorded and the runner continues with the other runs, then returns a nonzero exit code. Use `--fail-fast` to stop at the first failure. Ctrl-C/SIGTERM stops the active child and records interruption. Avoid launching multiple runners against the same output directory; an advisory lock enforces one writer. Changing source, data, or settings requires a new output directory rather than mixing incompatible results.

Monitor progress with:

```bash
tail -f /workspace/results/cumulative72/qata/I0/seed_42/train.log
```

Add `--save-predictions` at study creation to save prediction masks per run. The default saves per-case metric CSVs without thousands of mask images.

For a limited pilot, use a different output directory and selectors, for example `--datasets qata --seeds 42 --experiments I0 I7 I8 I11`. Selectors change the study manifest; a pilot directory cannot later be reused as the full-study directory without moving to a new study. The default command always schedules all 72 runs.

## Section 7: full-model component removals (W0–W12)

`removal_experiments.py` defines the Section 7 matrix from
`PUBLICATION_ABLATION_MEMORY.md`. Each row starts from the **current resolved I11
settings in `cumulative_experiments.py`**, then applies only the named removal.
`run_removals.sh` uses the same isolated train/test workers, common initialization,
manifest/data checks, best-only checkpoints, and phase-resume logic as the
cumulative runner.

The current recipe is batch **32**, 201 maximum epochs, two transformer blocks per
stage, `16-mixed` training, **gradient checkpointing off**, and **geometric
augmentation on**. Those values follow the current code, including where it differs
from the older protocol text above. Evaluation is native FP32 at threshold 0.5,
without TTA or calibration. `--precision` and `--workers` can override those two
settings consistently for the study; the other recipe settings are inherited.

| Row | Change from W0 / I11 |
|---|---|
| W0 | Full current I11 reference |
| W1 | Disable only cascade self-attention/MLP refinement; retain guidance and routing |
| W2 | Disable previous-stage memory and mask its router candidate |
| W3 | Disable all frequency modules |
| W4 | Replace ASPP with identity |
| W5 | Disable raw-image high-resolution tail; use the d1 head and bilinear output |
| W6 | Disable auxiliary-head execution and its loss |
| W7 | Fixed uniform layer means for all four groups, in guidance and PEAL |
| W8 | Layer 12 in all four guidance slots and all PEAL targets |
| W9 | PEAL coefficient zero; retain language guidance |
| W10 | Sequential guidance, equivalent to the current I10 settings |
| W11 | Mask the zero-update candidate |
| W12 | Remove BERT, text attention, hierarchy, and PEAL; route memory/zero only |

W12 keeps the router scorer width and six-slot diagnostic layout. Its four text
slots are unavailable, stage 1 selects only zero, and later stages select memory
or zero. It requires neither prompts nor a tokenizer. W10 and W12 are package
removals, as specified in Section 7.

```bash
# Preview all 78 run specifications without dependencies, downloads, or writes.
bash run_removals.sh --dry-run

# Check datasets, CUDA, and local model tests without starting study training.
bash run_removals.sh --data-root /workspace/data --preflight-only

# Full W0–W12 × two datasets × three seeds.
bash run_removals.sh --data-root /workspace/data --output-root /workspace/results/removals78

# Smaller pilot in its own output directory.
bash run_removals.sh --data-root /workspace/data --output-root /workspace/results/removal_pilot \
  --datasets qata --seeds 42 --experiments W0 W1 W9 W12
```

Set `PYTHON` to the Python executable in the CUDA environment when needed.
The default runs **78 train/test pairs**, including fresh W0 and W10 references.
To reuse completed cumulative references, pass their output root:

```bash
bash run_removals.sh --data-root /workspace/data \
  --output-root /workspace/results/removals66 \
  --reuse-cumulative /workspace/results/cumulative72

# Preview which rows will be reused, without reading artifacts or writing files.
bash run_removals.sh --reuse-cumulative /workspace/results/cumulative72 --dry-run
```

This maps **I11 → W0** and **I10 → W10**, per dataset and seed. The full matrix
then has **66 new train/test pairs and 12 reused rows**, all included in `results.csv`.
Only selected W0/W10 rows are reused; the other removals have no cumulative
equivalent. Both training and testing are skipped for reused rows.

Reuse requires completed training/testing metadata, `test_cases.csv`, the best
checkpoint under the source run's `models/`, the cumulative `study_manifest.json`,
and `initializations/seed_<seed>.pt`. Preflight checks run identity, resolved
training/evaluation settings, native FP32 test metadata, and input fingerprints.
Missing or mismatched artifacts cause an error before study training; there is no
silent fallback to a fresh reference. The source code hash is recorded for audit;
reuse does not establish that arbitrary historical code changes are equivalent.

The runner copies reference metadata and case metrics into the W0/W10 directories,
keeps checkpoint paths pointing to the cumulative study, and records provenance
in `reuse.json`, the removal manifest, and CSV columns `reused_experiment` and
`reused_from`. Keep the source study available and unchanged for resume. It may
be a copied study: checkpoint paths are resolved under the supplied root.
Prediction images, if requested in the original study, remain in that study.

Common untrained initialization archives are copied into the removal study before
new runs start, preserving paired initialization with the reused references.
Resume retains any new tensors added by the removal runs. Cumulative artifacts
are read-only; the two output directories must be separate and non-nested.
`--preflight-only` validates reuse but does not import results or initialization.
Selecting only W1–W12 omits reference training, but paired effects stay blank
without a completed W0 in the selected study. Select W0 when comparisons are needed.

Outputs use `<output-root>/<dataset>/Wn/seed_<seed>/` and one `results.csv`.
The CSV includes each removal's own scores, seed mean/sample SD, matched W0 score,
and `full_minus_removal_macro_dice_pp = 100 * (W0 Dice - Wn Dice)`.
Positive values mean removal hurts; negative values mean removal improves Dice.
`paired_seeds`, `paired_mean_drop_pp`, and `paired_std_drop_pp` summarize only
completed matched pairs. Missing pairs stay blank, and sample SD stays blank
with only one observation. These SDs are not confidence intervals. Boundary
metrics, confidence intervals, and parameter/latency benchmarks are outside this runner.

Rerun the identical command to skip completed train/test pairs or retry failed
phases. Interrupted training restarts from the beginning, as in current I11.
Use a new output directory when changing code, data, or the selected matrix.

```bash
python -m pytest tests/test_removal_runner.py tests/test_removal_models.py -q
```

### Removals from the uniform-mixing W7 reference

Use `--reference-model W7` to start from I11 with uniform text-layer mixing,
then apply each selected removal. The original I11 study remains the default.
To run only the nine configurations that need uniform-mixing counterparts:

```bash
bash run_removals.sh \
  --reference-model W7 \
  --datasets qata MosMed \
  --seeds 42 1337 2026 \
  --experiments W1 W2 W3 W4 W5 W6 W9 W10 W11 \
  --output-root removal_results_uniform
```

This schedules **54 train/test runs** with depth 2, batch size 32, and geometric
augmentation enabled. Add `--dry-run` to inspect them without training, or
`--preflight-only` to check the GPU/data environment. Use a separate output root
from the learned-mixing study. Transfer the updated runner files to the GPU machine
before using the new option.

Under this option, W0 denotes the uniform reference (the original W7 architecture).
W7 is excluded from the default matrix and rejected when explicitly selected,
because removing learned mixing again would duplicate the reference. W8 still
switches to final-layer text; W12 still removes language. Uniform W10 is not I10,
so `--reuse-cumulative` is rejected for this study.

The command above does not train or import the existing W7 reference. Its scores
can be reported alongside the new results, but automatic paired-difference columns
remain blank without a selected, completed W0 in this study. New runs share an
initialization archive within their own output root; matching initialization to
historical W7 runs is not verified by this command. Keep the exported uniform-study
results separate from the original I11-removal exports.

## Visualize the best I11 or W7 seed

`visualize_i11.py` compares **validation global Dice** in the selected experiment's three
`train_result.json` files (seeds 42, 1337, and 2026) for one dataset, then loads
the winning run's best checkpoint. It requires all three training results;
test scores do not participate in selection. Exact ties choose the lowest seed.
The script restores architecture settings from the checkpoint and needs no retraining.
The default experiment is I11; use `--experiment W7` for the uniform-mixing
model trained by `run_removals.sh --experiments W7` under the default I11 reference.

```bash
# Check the selected seed and paths without loading PyTorch or model weights.
python visualize_i11.py --study-root /workspace/results/cumulative72 --dataset qata --dry-run

# Export eight test cases from the winning seed.
python visualize_i11.py \
  --study-root /workspace/results/cumulative72 \
  --dataset qata \
  --data-root /workspace/data \
  --num-cases 8

# Choose exact cases, or use --num-cases 0 to export the entire split.
python visualize_i11.py \
  --study-root /workspace/results/cumulative72 \
  --dataset MosMed \
  --data-root /workspace/data \
  --cases example1.png example2.png

# Visualize the best W7 seed from the three Kvasir removal runs.
python visualize_i11.py \
  --study-root removal_w7_kvasir \
  --dataset kvasir \
  --experiment W7 \
  --num-cases 8
```

Add `--dry-run` to check W7 seed selection and checkpoint paths without exporting.
The W7 command reads `removal_w7_kvasir/kvasir/W7/seed_<seed>/`, restores uniform
mixing from the checkpoint, and labels the figures and selection metadata as W7.

Replace example filenames with names from the dataset. `--data-root` is the
parent of the selected dataset folder (`qata/`, `MosMed/`, or `kvasir/`); omit it
to use the path recorded in `spec.json`.
If copying results from another machine, retain each seed's `spec.json` and
`train_result.json`, plus the winning `models/best*.ckpt`. The script first looks
for that exact checkpoint basename inside the copied run, so old absolute paths
do not prevent loading. A missing winning checkpoint raises an error rather than
silently selecting a different seed.

Matplotlib is included in `requirements.txt`; install it with
`python -m pip install matplotlib` in an existing training environment if needed.
Existing model/tokenizer dependencies and cached BERT assets are also required.
The default device is CUDA when available; `--device cpu` is supported.
`--split val` selects validation images instead of test images.

Outputs go to a new timestamped directory under
`<study-root>/xai/<dataset>/seed_<winner>_<timestamp>/`. Use `--output-dir` to
choose an empty destination. The script does not overwrite previous exports.

Each case contains:

- `summary.png` and `summary.pdf`: preprocessed image, ground truth and prediction
  overlays, foreground probability, Seg-Grad-CAM, and false-positive/false-negative maps.
- `routing_stage1.png` through `routing_stage4.png`: all six source weights and
  contribution L2 norms, separately for every transformer block at native feature resolution.
- `prediction.png`: the binary mask, stored as 0/255.
- `maps.npz`: probabilities, raw and normalized CAM, the CAM target mask, ground truth,
  prediction, token IDs/mask, and unaveraged routing arrays. Routing arrays have shape
  `[blocks, height, width, 6]`; source names are included. Load with `allow_pickle=False`.
- `case.json`: the prompt, CAM target/fallback, and per-case Dice/IoU.

The export root contains `selection.json` with all three validation scores, the
winning checkpoint and hash, protocol, versions, selected filenames, and export
status, including the experiment and restored text-mixing mode, plus `cases.csv`
with per-case metrics. Cases default to the first sorted
filenames, not those with the highest test scores. Subset metrics are not full-test results.

The prediction protocol remains one native-size FP32 forward (224 square for the
cumulative study), threshold **strictly greater than 0.5**, no TTA, and no calibration
file. XAI processes one case at a time to limit memory. No optimizer is used.

Seg-Grad-CAM uses `decoder1` (56 square for a 224-square input), which combines
the cascade features before the high-resolution tail. Its scalar target is the
mean foreground logit within the detached predicted mask. An empty prediction
instead targets the maximum-logit pixel, explicitly labelled in the figure and
metadata. Ground truth is used for overlays and metrics, not to choose the CAM
target. A zero positive CAM response is exported as zeros and explicitly flagged.
The method follows the regional target principle in
[SEG-GRAD-CAM](https://arxiv.org/abs/2002.11434).

CAM is normalized independently for each case, so color intensity is not directly
comparable across cases. Router weights use a fixed 0–1 scale; contribution norms
share a scale across all blocks/sources within each stage figure. Raw values are
preserved in `maps.npz`. Text groups represent BERT layer depths, not labelled
anatomical concepts. No-update has zero contribution even when its weight is large;
previous-stage memory is unavailable at stage 1. These maps describe internal
computation and sensitivity, not causal proof or calibrated uncertainty.

## Validation

XAI selection and model/figure export checks:

```bash
python -m pytest tests/test_visualize_i11.py tests/test_visualize_i11_model.py -q
```

Local validation on 2026-11-20: these 17 checks and the cumulative model,
training/evaluation, and joint-router suites completed with **94 passed, 1 GPU-only
test skipped**. The export check uses a saved tiny GRACE I11 checkpoint, the real
dataset preprocessing, and local substitute encoders; it verifies prediction
parity and writes all figures/arrays without pretrained downloads. The cumulative
worker test fixture now restores global configuration between tests. Linux-only
orchestration tests could not be rerun on this Windows host because WSL failed to
start. Real pretrained checkpoints, datasets, and GPU execution remain unverified.

Dependency-free batch tests:

```bash
python -m pytest tests/test_cumulative_runner.py -q
```

In the ML environment, run the model and integration checks before the long study. These substitute tiny local encoders and require no model downloads:

```bash
python -m pytest tests/test_cumulative_models.py tests/test_training_evaluation.py tests/test_joint_router.py -q
```

Local validation on 2026-11-12: the eight orchestration tests passed, including all 72 simulated train/test pairs, resume, failure handling, summary arithmetic, and data preflight. Shell syntax and Python compilation passed. The model tests were added but could not run locally because PyTorch is absent and dependency installation was declined. Real-data cloud GPU training and batch-32 GPU memory validation have not been performed here.
