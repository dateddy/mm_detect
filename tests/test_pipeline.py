"""Fast CPU tests for mmd_core.pipeline and Trainer gradient accumulation.

Uses the metadata_only model on synthetic data, so no pretrained encoder is
downloaded and the whole file runs in a few seconds.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import Dataset

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from mmd_core.data.contract import validate_sample
from mmd_core.pipeline import (
    build_dataloaders,
    build_loss,
    compute_pos_weight,
    load_project_config,
    run_experiment,
)
from mmd_core.models import build_model
from mmd_core.training.trainer import Trainer

FB_ROOT = REPO_ROOT / "projects" / "fb_ads_vn"
N_META = 16


class SyntheticMetadataDataset(Dataset):
    def __init__(self, n: int, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, N_META, generator=g)
        self.y = (self.x[:, 0] > 0).float()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return {
            "metadata": self.x[idx],
            "label": self.y[idx],
            "sample_id": str(idx),
            "missing_image": False,
        }


def synthetic_builder(config, tokenizer, image_transforms):
    train, val, test = (SyntheticMetadataDataset(n, s) for n, s in ((80, 0), (32, 1), (32, 2)))
    return train, val, test, train.y.numpy().astype(int)


def make_config(tmp_path: Path, accumulation_steps: int = 1) -> dict:
    config = load_project_config("configs/base.yaml", FB_ROOT)
    config["ablation_mode"] = "metadata_only"
    config["paths"]["checkpoint_dir"] = str(tmp_path / "experiments")
    config["paths"]["log_dir"] = str(tmp_path / "logs")
    config["paths"]["runs_dir"] = str(tmp_path / "runs")
    config["data"]["num_workers"] = 0
    config["training"].update(
        batch_size=8,
        max_epochs=2,
        patience=5,
        use_amp=False,
        warmup_steps=2,
        accumulation_steps=accumulation_steps,
    )
    assert len(config["metadata_features"]) == N_META
    return config


def test_load_project_config_resolves_paths_against_project_root():
    config = load_project_config("configs/ablation/no_gating.yaml", FB_ROOT)
    assert config["ablation_mode"] == "full_no_gating"
    assert Path(config["paths"]["processed_dir"]).is_absolute()
    assert Path(config["paths"]["processed_dir"]).is_relative_to(FB_ROOT)
    assert Path(config["paths"]["runs_dir"]) == FB_ROOT / "runs"
    # base.yaml values survive the merge
    assert config["model"]["text_model_name"] == "vinai/phobert-base-v2"


def test_build_loss_forwards_aux_lambda(tmp_path):
    config = make_config(tmp_path)
    config["ablation_mode"] = "full"
    config["loss"]["aux_lambda"] = 0.0
    assert build_loss(config, pos_weight=1.0).aux_lambda == 0.0
    config["loss"]["aux_lambda"] = 0.3
    assert build_loss(config, pos_weight=1.0).aux_lambda == pytest.approx(0.3)


def test_compute_pos_weight():
    assert compute_pos_weight(np.array([0, 0, 0, 1])) == pytest.approx(3.0)
    with pytest.raises(ValueError):
        compute_pos_weight(np.array([0, 0]))


def test_validate_sample_reports_missing_modalities():
    sample = SyntheticMetadataDataset(4, 0)[0]
    validate_sample(sample, "metadata_only")
    with pytest.raises(ValueError, match="text modality"):
        validate_sample(sample, "text_metadata")


@pytest.mark.parametrize("accumulation_steps", [1, 3])
def test_trainer_steps_once_per_accumulation_window(tmp_path, accumulation_steps):
    config = make_config(tmp_path, accumulation_steps)
    train, val, test, labels = synthetic_builder(config, None, None)
    config["data"]["estimated_pos_rate"] = float(labels.mean())
    train_loader, val_loader, _ = build_dataloaders(train, val, test, config, torch.device("cpu"))

    torch.manual_seed(0)
    model = build_model(config)
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=build_loss(config, compute_pos_weight(labels)),
        config=config,
        device=torch.device("cpu"),
        experiment_name="accum",
    )
    trainer.train_epoch(0)

    n_batches = len(train_loader)  # 80 / 8 = 10
    assert trainer.global_step == math.ceil(n_batches / accumulation_steps)
    # No gradient may be left over after the final (partial) window.
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_run_experiment_end_to_end(tmp_path):
    config = make_config(tmp_path, accumulation_steps=2)
    result = run_experiment(
        config, synthetic_builder, experiment_name="smoke", device="cpu", verify=True
    )
    assert result["status"] == "success"
    assert result["verification"]["mode"] == "metadata_only"
    assert config["data"]["estimated_pos_rate"] == pytest.approx(result_pos_rate())

    run = Path(result["run_dir"])
    assert run.parent == tmp_path / "runs" / "smoke" and run.name.startswith("s42_")
    for name in ("config.yaml", "meta.json", "history.csv", "metrics.json", "train.log", "curves.png",
                 "predictions_val.csv", "predictions_test.csv"):
        assert (run / name).exists(), name
    # Only best.pt (weights) and last.pt (full state): no per-epoch files.
    assert sorted(p.name for p in (run / "checkpoints").iterdir()) == ["best.pt", "last.pt"]
    assert set(torch.load(run / "checkpoints" / "best.pt", weights_only=False)) == {"epoch", "metric", "model_state_dict"}
    assert "optimizer_state_dict" in torch.load(run / "checkpoints" / "last.pt", weights_only=False)

    saved = json.loads((run / "metrics.json").read_text())
    # The test split reuses the threshold tuned on val with the best checkpoint.
    assert saved["test_metrics"]["threshold"] == pytest.approx(saved["val_metrics"]["best_threshold"])
    meta = json.loads((run / "meta.json").read_text())
    assert meta["status"] == "success" and meta["seed"] == 42 and "git_commit" in meta

    history = pd.read_csv(run / "history.csv")
    assert list(history["epoch"]) == [1, 2]
    for col in ("train_loss", "train_auc_roc", "train_f1_macro_at_05", "train_accuracy_at_05",
                "val_loss", "val_auc_roc", "val_f1_macro", "val_accuracy", "is_best"):
        assert col in history, col
    assert history["is_best"].sum() >= 1 and saved["best_epoch"] in list(history["epoch"])

    # Saved predictions reproduce the reported test metrics.
    from sklearn.metrics import roc_auc_score
    pred = pd.read_csv(run / "predictions_test.csv")
    assert len(pred) == 32 and pred["sample_id"].notna().all()
    assert roc_auc_score(pred["label"], pred["proba"]) == pytest.approx(saved["test_metrics"]["auc_roc"], abs=1e-5)

    index = pd.read_csv(tmp_path / "runs" / "index.csv")
    assert len(index) == 1 and index.loc[0, "status"] == "success"
    assert index.loc[0, "test_auc_roc"] == pytest.approx(saved["test_metrics"]["auc_roc"])
    assert (tmp_path / "runs" / index.loc[0, "path"]) == run


def test_dry_run_is_kept_out_of_the_index(tmp_path):
    config = make_config(tmp_path)
    result = run_experiment(config, synthetic_builder, experiment_name="smoke", device="cpu", dry_run=True)
    assert Path(result["run_dir"]).is_relative_to(tmp_path / "runs" / "_dry_run")
    assert not (tmp_path / "runs" / "index.csv").exists()


def test_resume_after_interruption_matches_an_uninterrupted_run(tmp_path, monkeypatch):
    def four_epochs(root):
        cfg = make_config(root)
        cfg["training"].update(max_epochs=4, patience=10)
        return cfg

    full = run_experiment(four_epochs(tmp_path / "a"), synthetic_builder, experiment_name="x", device="cpu")

    original = Trainer._append_history

    def crash_on_third_epoch(self, epoch, *args, **kwargs):
        if epoch == 2:
            raise KeyboardInterrupt("simulated VM preemption")
        return original(self, epoch, *args, **kwargs)

    monkeypatch.setattr(Trainer, "_append_history", crash_on_third_epoch)
    with pytest.raises(KeyboardInterrupt):
        run_experiment(four_epochs(tmp_path / "b"), synthetic_builder, experiment_name="x", device="cpu")
    monkeypatch.setattr(Trainer, "_append_history", original)

    run_b = next((tmp_path / "b" / "runs" / "x").iterdir())
    assert json.loads((run_b / "meta.json").read_text())["status"] == "interrupted"
    resumed = run_experiment(four_epochs(tmp_path / "b"), synthetic_builder, experiment_name="x",
                             device="cpu", resume=str(run_b))
    assert resumed["run_dir"] == str(run_b)

    cols = lambda h: h.drop(columns="seconds")
    h_full = cols(pd.read_csv(Path(full["run_dir"]) / "history.csv"))
    h_res = cols(pd.read_csv(run_b / "history.csv"))
    pd.testing.assert_frame_equal(h_full, h_res)
    assert resumed["test_metrics"]["auc_roc"] == pytest.approx(full["test_metrics"]["auc_roc"])
    statuses = pd.read_csv(tmp_path / "b" / "runs" / "index.csv")["status"].tolist()
    assert statuses == ["interrupted", "success"]


def test_expected_param_ranges_cover_reference_models():
    from mmd_core.models.factory import expected_param_range

    reference = torch.load(REPO_ROOT / "tests" / "regression" / "reference.pt", weights_only=False)
    for mode, record in reference.items():
        lo, hi = expected_param_range(mode)
        assert lo <= record["n_params"] <= hi, (mode, record["n_params"], lo, hi)


def test_expected_head_param_ranges_cover_reference_models():
    """Head-only ranges (used by verify_model_construction) must hold for every mode."""
    from mmd_core.models import expected_head_param_range

    reference = torch.load(REPO_ROOT / "tests" / "regression" / "reference.pt", weights_only=False)
    for mode, record in reference.items():
        n_encoders = sum(
            math.prod(shape)
            for name, (shape, _, _) in record["checksums"].items()
            if name.startswith(("text_encoder.", "image_encoder."))
            and not name.endswith(("num_batches_tracked", "running_mean", "running_var"))
        )
        lo, hi = expected_head_param_range(mode)
        assert lo <= record["n_params"] - n_encoders <= hi, (mode, record["n_params"] - n_encoders)


def result_pos_rate() -> float:
    return float(SyntheticMetadataDataset(80, 0).y.mean())
