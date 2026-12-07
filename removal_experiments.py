"""Section 7 removals from I11, or its uniform-mixing W7 variant."""
from pathlib import Path

from cumulative_experiments import DATASETS, DEFAULT_DATASETS, SEEDS, make_spec as cumulative_spec
from cumulative_experiments import variant_settings as cumulative_settings


VARIANTS = tuple(f"W{i}" for i in range(13))
REUSABLE_VARIANTS = {"W0": "I11", "W10": "I10"}
VARIANT_NAMES = (
    "Full architecture (I11)", "Without visual transformer refinement",
    "Without previous-stage memory", "Without frequency enhancement",
    "Without ASPP", "Without high-resolution tail", "Without deep supervision",
    "Without learned within-group mixing", "Without text-depth hierarchy",
    "Without PEAL", "Without joint-routing package (I10)",
    "Without zero-update candidate", "Without language package",
)


def variant_settings(variant, *, reference_model="I11"):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown removal variant: {variant}")
    if reference_model not in ("I11", "W7"):
        raise ValueError(f"Unknown reference model: {reference_model}")
    if reference_model == "W7" and variant == "W7":
        raise ValueError("W7 already uses uniform mixing; use W0 for its reference run.")
    settings = cumulative_settings("I11")
    if reference_model == "W7":
        settings["text_fusion_mode"] = "uniform"
    changes = {
        "W0": {},
        "W1": {"use_visual_refinement": False},
        "W2": {"use_prev_cross_attention": False,
               "router_config": {"mode": "region", "memory": "off"}},
        "W3": {"use_freq": False},
        "W4": {"use_aspp": False},
        "W5": {"use_high_res_tail": False},
        "W6": {"deep_supervision": False, "deep_supervision_loss_weight": 0.0},
        "W7": {"text_fusion_mode": "uniform"},
        "W8": {"text_fusion_mode": "final"},
        "W9": {"peal_loss_weight": 0.0},
        "W10": {"router_config": {"mode": "off"}},
        "W11": {"router_config": {"mode": "region", "allow_none": False}},
        "W12": {"use_text": False, "peal_loss_weight": 0.0,
                "router_config": {"mode": "region", "language": "off"}},
    }
    return {**settings, **changes[variant]}


def make_spec(dataset, variant, seed, data_root, output_root, *, reference_model="I11", **options):
    """Inherit I11's resolved training/evaluation settings, not the older paper recipe."""
    treatment = variant_settings(variant, reference_model=reference_model)
    spec = cumulative_spec(dataset, "I11", seed, data_root, output_root, **options)
    spec["settings"].update(treatment)
    spec.update(experiment=variant, description=VARIANT_NAMES[VARIANTS.index(variant)],
                study="full_model_removals", reference_experiment="W0",
                run_dir=str(Path(output_root).resolve() / dataset / variant / f"seed_{seed}"))
    if reference_model == "W7":
        description = {
            "W0": "Full architecture (uniform mixing; original W7)",
            "W10": "Without joint-routing package",
        }.get(variant, VARIANT_NAMES[VARIANTS.index(variant)])
        spec.update(study="uniform_full_model_removals", reference_model="W7",
                    description=f"{description} [W7 reference]")
    return spec
