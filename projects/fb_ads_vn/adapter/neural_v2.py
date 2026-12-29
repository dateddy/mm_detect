"""Neural models and training loop for the version 2 experiments.

One network covers every fine-tuned method. A method is a set of ``inputs``
(text, image, meta) and a ``fusion``:

* ``concat``  - joined projections and an MLP (SpotFake style early fusion);
* ``max``     - element-wise maximum over modalities (the two-tower form that was
  best in MDVT);
* ``gmu``     - softmax gates on the projections;
* ``experts`` - the proposed fusion. Every modality has its own logit and its own
  loss, so a strong modality cannot starve the others during training. The final
  logit is their weighted sum; the weights depend on the sample and are zero for
  a missing modality.

``adversary: page`` adds an EANN-style gradient-reversal head that tries to name
the advertiser, to push page identity out of the shared representation.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from projects.fb_ads_vn.adapter.evaluation_v2 import text_weights
from projects.fb_ads_vn.adapter.table_v2 import METADATA_FEATURES

FUSIONS = ("concat", "max", "gmu", "experts")

DEFAULTS = {
    "inputs": ["text"],
    "fusion": "concat",
    "adversary": None,
    "adversary_weight": 0.1,
    "text_model": None,
    "image_model": None,
    "max_length": 256,
    "image_size": 224,
    "hidden": 256,
    "dropout": 0.2,
    "modality_dropout": 0.15,
    "expert_loss_weight": 0.5,
    "epochs": 5,
    "patience": 2,
    "batch_size": 32,
    "eval_batch_size": 128,
    "encoder_lr": 2e-5,
    "head_lr": 5e-4,
    "weight_decay": 0.01,
    "warmup": 0.1,
    "max_copies": 4,        # ads with one text that enter one epoch
    "freeze_encoders": False,
    "gradient_checkpointing": False,
    "num_workers": 4,
}


def resolve_config(config: dict) -> dict:
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown settings: {sorted(unknown)}")
    full = {**DEFAULTS, **config}
    if full["fusion"] not in FUSIONS:
        raise ValueError(f"fusion must be one of {FUSIONS}")
    for name in ("text", "image"):
        if name in full["inputs"] and not full[f"{name}_model"]:
            raise ValueError(f"inputs has '{name}' but {name}_model is not set")
    return full


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def metadata_matrix(df, train) -> np.ndarray:
    """Counts are heavy-tailed, so log first; scaled with training statistics only."""
    x = df[METADATA_FEATURES].to_numpy(float)
    x = np.sign(x) * np.log1p(np.abs(x))
    middle = np.nan_to_num(np.nanmedian(x[train], axis=0))
    x = np.where(np.isnan(x), middle, x)
    return np.clip(StandardScaler().fit(x[train]).transform(x), -5, 5).astype(np.float32)


class AdData(Dataset):
    """All ads; a sampler or subset decides which are used."""

    def __init__(self, df, config, meta, tokenizer=None, image_stats=None, creatives=None):
        self.inputs = config["inputs"]
        self.label = df["label"].to_numpy(np.float32)
        self.page = np.zeros(len(df), dtype=np.int64)
        self.meta = meta
        self.has_text = (df["text_key"] != "").to_numpy()
        self.has_image = np.zeros(len(df), dtype=bool)
        if "text" in self.inputs:
            encoded = tokenizer(df["text"].tolist(), truncation=True, max_length=config["max_length"])
            self.tokens = encoded["input_ids"]
        if "image" in self.inputs:
            self.files = [Path(creatives) / f"{i}.jpg" for i in df["id"]]
            self.has_image = df["image_usable"].to_numpy(bool)
            self.size, (mean, std) = config["image_size"], image_stats
            self.train_view = transforms.Compose([
                transforms.RandomResizedCrop(self.size, scale=(0.7, 1.0), ratio=(0.8, 1.25)),
                transforms.ToTensor(), transforms.Normalize(mean, std)])
            self.eval_view = transforms.Compose([
                transforms.Resize((self.size, self.size)),
                transforms.ToTensor(), transforms.Normalize(mean, std)])

    def __len__(self):
        return len(self.label)

    def get(self, i, training):
        item = {"label": self.label[i], "page": self.page[i], "meta": self.meta[i],
                "has": np.array([{"text": self.has_text[i], "image": self.has_image[i], "meta": True}[m]
                                 for m in self.inputs])}
        if "text" in self.inputs:
            item["tokens"] = self.tokens[i]
        if "image" in self.inputs:
            if self.has_image[i]:
                with Image.open(self.files[i]) as image:
                    view = self.train_view if training else self.eval_view
                    item["pixels"] = view(image.convert("RGB"))
            else:
                item["pixels"] = torch.zeros(3, self.size, self.size)
        return item


class View(Dataset):
    def __init__(self, data, rows, training):
        self.data, self.rows, self.training = data, rows, training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.data.get(self.rows[i], self.training)


def collate(items, pad_id=0):
    batch = {k: torch.as_tensor(np.stack([x[k] for x in items])) for k in ("label", "page", "meta", "has")}
    if "tokens" in items[0]:
        length = max(len(x["tokens"]) for x in items)
        batch["input_ids"] = torch.tensor([x["tokens"] + [pad_id] * (length - len(x["tokens"])) for x in items])
        batch["attention_mask"] = torch.tensor(
            [[1] * len(x["tokens"]) + [0] * (length - len(x["tokens"])) for x in items])
    if "pixels" in items[0]:
        batch["pixels"] = torch.stack([x["pixels"] for x in items])
    return batch


def epoch_rows(rows, keys, max_copies, rng) -> np.ndarray:
    """Shuffled training rows with at most ``max_copies`` ads per distinct text."""
    order = rng.permutation(rows)
    seen, keep = {}, []
    for row in order:
        key = keys[row]
        seen[key] = seen.get(key, 0) + 1
        if key == "" or seen[key] <= max_copies:
            keep.append(row)
    return np.array(keep)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.weight * grad, None


class AdModel(nn.Module):
    def __init__(self, config, n_meta, prior, n_pages=0, text_encoder=None, image_encoder=None):
        super().__init__()
        self.config, self.names = config, list(config["inputs"])
        hidden, dropout = config["hidden"], config["dropout"]
        self.encoders, self.project = nn.ModuleDict(), nn.ModuleDict()
        if "text" in self.names:
            self.encoders["text"] = text_encoder
            self.project["text"] = self._projection(text_encoder.config.hidden_size, hidden, dropout)
        if "image" in self.names:
            self.encoders["image"] = image_encoder
            self.project["image"] = self._projection(image_encoder.config.hidden_size, hidden, dropout)
        if "meta" in self.names:
            self.project["meta"] = nn.Sequential(
                nn.Linear(n_meta, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        n = len(self.names)
        self.absent = nn.Parameter(torch.zeros(n, hidden))
        fusion = config["fusion"]
        if fusion == "experts":
            self.experts = nn.ModuleDict({m: nn.Linear(hidden, 1) for m in self.names})
            self.weigh = nn.Sequential(nn.Linear(n * hidden + 2 * n, hidden), nn.GELU(), nn.Linear(hidden, n))
            nn.init.zeros_(self.weigh[-1].weight)  # starts as the plain mean of the experts
            nn.init.zeros_(self.weigh[-1].bias)
            for head in self.experts.values():
                nn.init.constant_(head.bias, math.log(prior / (1 - prior)))
        else:
            if fusion == "gmu":
                self.weigh = nn.Linear(n * hidden, n)
            width = n * hidden if fusion == "concat" else hidden
            self.head = nn.Sequential(nn.Linear(width, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
            nn.init.constant_(self.head[-1].bias, math.log(prior / (1 - prior)))
        if config["adversary"] == "page":
            self.adversary = nn.Sequential(nn.Linear(n * hidden, hidden), nn.GELU(), nn.Linear(hidden, n_pages))
        if config["freeze_encoders"]:
            self.encoders.requires_grad_(False)

    @staticmethod
    def _projection(size, hidden, dropout):
        return nn.Sequential(nn.LayerNorm(size), nn.Dropout(dropout), nn.Linear(size, hidden), nn.GELU())

    def _encode(self, name, batch):
        if name == "meta":
            return batch["meta"]
        encoder = self.encoders[name]
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.config["freeze_encoders"]):
            if name == "text":
                mask = batch["attention_mask"]
                states = encoder(input_ids=batch["input_ids"], attention_mask=mask).last_hidden_state
                mask = mask.unsqueeze(-1).to(states.dtype)
                return (states * mask).sum(1) / mask.sum(1).clamp(min=1)
            out = encoder(pixel_values=batch["pixels"])
            pooled = getattr(out, "pooler_output", None)
            return pooled if pooled is not None else out.last_hidden_state.mean(1)

    def forward(self, batch, adversary_strength=0.0):
        has = batch["has"].clone()
        rate = self.config["modality_dropout"]
        if self.training and rate > 0 and len(self.names) > 1:
            dropped = has & (torch.rand_like(has, dtype=torch.float) >= rate)
            has = torch.where(dropped.any(1, keepdim=True), dropped, has)  # keep at least one

        h = torch.stack([self.project[m](self._encode(m, batch)) for m in self.names], dim=1)
        h = torch.where(has.unsqueeze(-1), h, self.absent.unsqueeze(0).to(h.dtype))
        flat, out = h.flatten(1), {"has": has}
        fusion = self.config["fusion"]
        if fusion == "experts":
            logits = torch.cat([self.experts[m](h[:, j]) for j, m in enumerate(self.names)], dim=1)
            # The weights see each expert's confidence but do not send gradient into it.
            signals = torch.cat([flat.detach(), logits.detach(), has.to(flat.dtype)], dim=1)
            scores = self.weigh(signals).float().masked_fill(~has, -1e4)
            weights = scores.softmax(1) * has  # an ad with nothing gets weight 0 everywhere
            out.update(logit=(weights * logits.float()).sum(1), expert_logits=logits.float(), weights=weights)
        else:
            if fusion == "concat":
                fused = flat
            elif fusion == "max":
                fused = h.masked_fill(~has.unsqueeze(-1), -1e4).amax(1)
                fused = torch.where(has.any(1, keepdim=True), fused, torch.zeros_like(fused))
            else:
                scores = self.weigh(flat).float().masked_fill(~has, -1e4)
                fused = (scores.softmax(1).to(h.dtype).unsqueeze(-1) * h).sum(1)
            out["logit"] = self.head(fused).squeeze(1).float()
        if self.config["adversary"] == "page" and self.training:
            out["page_logits"] = self.adversary(_Reverse.apply(flat, adversary_strength)).float()
        return out


def compute_loss(config, out, batch, pos_weight):
    y = batch["label"]
    loss = F.binary_cross_entropy_with_logits(out["logit"], y, pos_weight=pos_weight)
    if "expert_logits" in out and config["expert_loss_weight"] > 0:
        each = F.binary_cross_entropy_with_logits(
            out["expert_logits"], y.unsqueeze(1).expand_as(out["expert_logits"]),
            pos_weight=pos_weight, reduction="none")
        has = out["has"].float()
        loss = loss + config["expert_loss_weight"] * (each * has).sum() / has.sum().clamp(min=1)
    if "page_logits" in out:
        loss = loss + F.cross_entropy(out["page_logits"], batch["page"])
    return loss


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def load_encoders(config):
    """(tokenizer, text encoder, image mean/std, image encoder); None where unused."""
    from transformers import AutoImageProcessor, AutoModel, AutoTokenizer

    tokenizer = text = stats = image = None
    if "text" in config["inputs"]:
        tokenizer = AutoTokenizer.from_pretrained(config["text_model"])
        text = AutoModel.from_pretrained(config["text_model"], dtype=torch.float32)
    if "image" in config["inputs"]:
        processor = AutoImageProcessor.from_pretrained(config["image_model"])
        stats = (list(processor.image_mean), list(processor.image_std))
        image = AutoModel.from_pretrained(config["image_model"], dtype=torch.float32)
        image = getattr(image, "vision_model", image)  # CLIP and SigLIP hold a text tower too
    if config["gradient_checkpointing"]:
        for encoder in (text, image):
            if encoder is not None and hasattr(encoder, "gradient_checkpointing_enable"):
                encoder.gradient_checkpointing_enable()
    return tokenizer, text, stats, image


def selection_metric(y, scores, weights) -> float:
    """Mean of the per-ad and per-text AUC, so repeated texts do not decide alone."""
    return (roc_auc_score(y, scores) + roc_auc_score(y, scores, sample_weight=weights)) / 2


@torch.no_grad()
def predict(model, data, rows, config, device, pad_id):
    model.eval()
    loader = DataLoader(View(data, rows, False), config["eval_batch_size"], num_workers=config["num_workers"],
                        collate_fn=lambda items: collate(items, pad_id))
    scores, weights = [], []
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with _autocast(device):
            out = model(batch)
        scores.append(out["logit"].float().cpu())
        if "weights" in out:
            weights.append(out["weights"].float().cpu())
    return torch.cat(scores).numpy(), torch.cat(weights).numpy() if weights else None


def _autocast(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def train_and_score(df, rows, config, seed, device, creatives=None, encoders=None, log=print):
    """Train on ``rows[0]``, choose the epoch on ``rows[1]``, score ``rows[1]`` and ``rows[2]``."""
    train, val, test = rows
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tokenizer, text, stats, image = encoders or load_encoders(config)
    pad_id = tokenizer.pad_token_id if tokenizer is not None else 0
    meta = metadata_matrix(df, train)
    data = AdData(df, config, meta, tokenizer, stats, creatives)
    y, keys = data.label, df["text_key"].to_numpy()

    pages, n_pages = np.unique(df["page_id"].to_numpy()[train], return_inverse=True)[1], 0
    if config["adversary"] == "page":
        data.page[train], n_pages = pages, int(pages.max()) + 1

    prior = float(y[train].mean())
    model = AdModel(config, meta.shape[1], prior, n_pages, copy.deepcopy(text), copy.deepcopy(image)).to(device)
    pos_weight = torch.tensor((1 - prior) / prior, device=device)
    encoder_params = [p for p in model.encoders.parameters() if p.requires_grad]
    encoder_ids = {id(p) for p in model.encoders.parameters()}
    head_params = [p for p in model.parameters() if id(p) not in encoder_ids]
    groups = [{"params": head_params, "lr": config["head_lr"]}]
    if encoder_params:
        groups.append({"params": encoder_params, "lr": config["encoder_lr"]})
    optimizer = torch.optim.AdamW(groups, weight_decay=config["weight_decay"])
    size = config["batch_size"]
    steps = config["epochs"] * math.ceil(len(epoch_rows(train, keys, config["max_copies"], rng)) / size)
    warm = max(1, int(config["warmup"] * steps))
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / warm, max(0.0, (steps - s) / max(1, steps - warm))))

    val_weights = text_weights(keys[val])
    best, history, step = {"metric": -1.0}, [], 0
    for epoch in range(config["epochs"]):
        model.train()
        chosen = epoch_rows(train, keys, config["max_copies"], rng)
        loader = DataLoader(View(data, chosen, True), size, num_workers=config["num_workers"],
                            collate_fn=lambda items: collate(items, pad_id), drop_last=len(chosen) > size)
        total = 0.0
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            progress = step / max(1, steps)
            strength = config["adversary_weight"] * (2 / (1 + math.exp(-10 * progress)) - 1)
            with _autocast(device):
                out = model(batch, strength)
                loss = compute_loss(config, out, batch, pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Loss became {loss.item()} in epoch {epoch}")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total, step = total + loss.item(), step + 1
        scores, _ = predict(model, data, val, config, device, pad_id)
        metric = selection_metric(y[val], scores, val_weights)
        history.append({"epoch": epoch + 1, "train_loss": total / len(loader), "val_metric": metric})
        log(f"    epoch {epoch + 1}: loss {total / len(loader):.4f}, val {metric:.4f}")
        if metric > best["metric"]:
            best = {"metric": metric, "epoch": epoch + 1, "val": scores,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch + 1 - best["epoch"] >= config["patience"]:
            break
    model.load_state_dict(best["state"])
    p_test, weights = predict(model, data, test, config, device, pad_id)
    info = {"best_epoch": best["epoch"], "val_metric": best["metric"], "history": history}
    if weights is not None:
        info["mean_expert_weight"] = dict(zip(config["inputs"], weights.mean(0).round(4).tolist()))
    return best["val"], p_test, info
