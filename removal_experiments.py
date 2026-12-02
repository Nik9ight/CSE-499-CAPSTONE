"""Section 7: one removal at a time from the current cumulative I11 recipe."""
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


def variant_settings(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown removal variant: {variant}")
    settings = cumulative_settings("I11")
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


def make_spec(dataset, variant, seed, data_root, output_root, **options):
    """Inherit I11's resolved training/evaluation settings, not the older paper recipe."""
    treatment = variant_settings(variant)
    spec = cumulative_spec(dataset, "I11", seed, data_root, output_root, **options)
    spec["settings"].update(treatment)
    spec.update(experiment=variant, description=VARIANT_NAMES[VARIANTS.index(variant)],
                study="full_model_removals", reference_experiment="W0",
                run_dir=str(Path(output_root).resolve() / dataset / variant / f"seed_{seed}"))
    return spec
