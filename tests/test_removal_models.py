"""Real removal-model checks with tiny local encoders; no pretrained downloads."""
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import Config as config
import nets.LViT_new as architecture
import test_model as evaluation
from cumulative_worker import shared_initialization
from lightning_module import LViTLightningModule
from model_settings import normalize_router_config
from nets.routing import JointGuidanceRouter
from removal_experiments import VARIANTS, make_spec, variant_settings
from test_training_evaluation import tiny_settings, sample_batch, sample_loader
from test_cumulative_models import restore_worker_config


def model_settings(tiny, variant, checkpointed=False, reference_model="I11"):
    treatment = variant_settings(variant, reference_model=reference_model)
    return {**tiny, **{k: v for k, v in treatment.items() if k in tiny},
            "use_checkpoint": checkpointed}


@pytest.mark.parametrize("variant,reference_model",
                         [(v, "I11") for v in VARIANTS] +
                         [(v, "W7") for v in ("W1", "W2", "W3", "W4", "W5", "W6", "W9", "W10", "W11")])
@pytest.mark.parametrize("checkpointed", [False, True])
def test_removal_backward_reload_and_component_behavior(tiny_settings, variant, reference_model, checkpointed, tmp_path, monkeypatch):
    treatment = variant_settings(variant, reference_model=reference_model)
    settings = model_settings(tiny_settings, variant, checkpointed, reference_model)
    if variant == "W12":
        monkeypatch.setattr(architecture, "TextEncoder", lambda **k: pytest.fail("BERT constructed"))
    module = LViTLightningModule(model_kwargs=settings, backbone_pretrained=False,
                                 peal_loss_weight=treatment["peal_loss_weight"],
                                 deep_supervision_loss_weight=treatment["deep_supervision_loss_weight"])
    batch = sample_batch()
    if variant == "W12":
        batch = {k: v for k, v in batch.items() if k in ("image", "label")}
    loss, _, _, _, terms = module._shared_step((batch, ["a", "b"]))
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(module.model.seg_head.weight.grad).all()
    blocks = [b for stage in (module.model.stage1, module.model.stage2,
                              module.model.stage3, module.model.stage4) for b in stage.blocks]
    if variant == "W1":
        assert all(b.self_attn is None and b.ffn is None and b.router is not None for b in blocks)
        assert any(p.grad is not None for p in blocks[0].text_cross_attn.parameters())
    if variant == "W3":
        assert all(s.freq is None for s in (module.model.stage1, module.model.stage2,
                                           module.model.stage3, module.model.stage4))
    if variant == "W4":
        assert isinstance(module.model.aspp, torch.nn.Identity)
    if variant == "W5":
        assert module.model.use_high_res_tail is False
    if variant == "W6":
        assert terms["deep_supervision_loss"] == 0
    if variant in ("W7", "W8") or reference_model == "W7":
        assert not module.model.text_fusion.alpha.requires_grad
        assert module.model.text_fusion.alpha.grad is None
    if variant == "W12":
        assert module.model.text_encoder is module.model.text_fusion is None
        assert len(module.model.peal_visual_projs) == 0
        assert terms["peal_loss"] == 0
        assert all(b.text_cross_attn is None and b.router.visual_proj.out_features == 64 for b in blocks)
        assert module.model.stage2.blocks[0].router.score.weight.grad is not None
    module.eval()
    text = batch if settings["use_text"] else None
    with torch.no_grad():
        output = module.model(batch["image"], text, return_routing=variant != "W10")
        expected = output["main"]
        assert expected.shape == (2, 1, 64, 64)
        if variant in ("W2", "W11", "W12"):
            for stage, maps in output["routing"].items():
                weights = maps["weights"]
                torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
                if variant == "W2":
                    assert torch.count_nonzero(weights[..., 4]) == 0
                if variant == "W11":
                    assert torch.count_nonzero(weights[..., 5]) == 0
                if variant == "W12":
                    assert torch.count_nonzero(weights[..., :4]) == 0
                    if stage == "stage1":
                        assert (weights[..., 5] == 1).all()
                        assert torch.count_nonzero(maps["contribution_norms"]) == 0
            if variant == "W12":
                torch.testing.assert_close(module.model(batch["image"], {"ignored": "text"})["main"], expected)
    path = tmp_path / "model.ckpt"
    torch.save({"hyper_parameters": {"model_kwargs": settings}, "state_dict": module.state_dict()}, path)
    restored, _ = evaluation.load_model("cpu", path)
    with torch.no_grad():
        torch.testing.assert_close(restored(batch["image"], text)["main"], expected)


@pytest.mark.parametrize("variant", ["W7", "W8"])
def test_text_control_changes_guidance_and_peal_targets(tiny_settings, variant, tmp_path):
    model = architecture.LViTN(None, backbone_pretrained=False,
                               **model_settings(tiny_settings, variant)).eval()
    # A nonuniform initialization archive must not turn W7 into learned mixing.
    with torch.no_grad():
        model.text_fusion.alpha[:, 0] = 9
    shared_initialization(model, tmp_path / "init.pt")
    hidden = torch.arange(12.0).view(1, 12, 1, 1).expand(2, 12, 5, 8)
    observed = []
    handle = model.stage1.register_forward_pre_hook(lambda m, args: observed.append(args[1]))
    with torch.no_grad():
        output = model(sample_batch()["image"], hidden)
    handle.remove()
    for i, target in enumerate(output["peal_text"]):
        expected = hidden[:, -1] if variant == "W8" else hidden[:, i*3:i*3+3].mean(1)
        torch.testing.assert_close(observed[0][:, i], expected)
        torch.testing.assert_close(target, expected.mean(1))


def test_language_free_router_rejects_invalid_controls():
    with pytest.raises(ValueError, match="zero candidate"):
        normalize_router_config({"mode": "region", "language": "off", "allow_none": False})
    with pytest.raises(ValueError, match="requires language"):
        normalize_router_config({"mode": "fixed", "language": "off"})
    router = JointGuidanceRouter(8, {"mode": "region", "language": "off"}, 0).eval()
    visual = torch.randn(2, 7, 8)
    candidates = torch.randn(2, 7, 6, 8)
    with pytest.raises(ValueError, match="requires language"):
        router(visual, candidates, False, override="fixed")


def test_w12_real_fit_and_native_test_without_text(tiny_settings, tmp_path, monkeypatch, restore_worker_config):
    import pytorch_lightning as pl
    import data_module
    import cumulative_worker

    def image_loader():
        items = [({k: v for k, v in sample.items() if k in ("image", "label")}, name)
                 for sample, name in sample_loader().dataset]
        return torch.utils.data.DataLoader(items, batch_size=2)

    class TinyData(pl.LightningDataModule):
        def __init__(self, **kwargs):
            super().__init__()
        def setup(self, stage=None):
            self.train_dataset = self.val_dataset = image_loader().dataset
        def train_dataloader(self):
            return image_loader()
        def val_dataloader(self):
            return image_loader()

    monkeypatch.setattr(data_module, "LViTDataModule", TinyData)
    monkeypatch.setattr(evaluation, "ImageToImage2D", lambda *a, **k: image_loader().dataset)
    monkeypatch.setattr(architecture, "TextEncoder", lambda **k: pytest.fail("BERT constructed"))
    spec = make_spec("qata", "W12", 42, tmp_path, tmp_path)
    spec["settings"].update(img_size=64, text_embed_dim=8, aspp_in_out_ch=32,
                            vit_depth=1, vit_heads=2, precision="32", epochs=2,
                            warmup_epochs=1, freeze_backbone_epochs=0,
                            vit_drop_path_rate=0.0, aspp_dropout=0.0, num_workers=0)
    trained = cumulative_worker.train(spec, accelerator="cpu")
    tested = cumulative_worker.test(spec, device_name="cpu")
    assert trained["checkpoint"] == tested["checkpoint"]
    assert tested["test_cases"] == 2 and tested["protocol"] == "native"
    assert not (Path(spec["run_dir"]) / "models/last.ckpt").exists()
