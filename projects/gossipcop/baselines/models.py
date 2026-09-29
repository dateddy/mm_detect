"""Baselines ported from fake_news_clean to the mmd_core Trainer interface.

Architectures follow the earlier ports (TextOnly, MDVT, CB-Fake inspired); what
changes is the plumbing, so all baselines are trained exactly like the main
model (same loss, two-phase schedule, early stopping and threshold tuning):

- forward(batch) -> {"logits": (B, 1), "is_multimodal": False}; one logit with
  BCE instead of two classes with CrossEntropy, so CombinedLoss applies.
- pretrained encoders live in ``text_encoder`` / ``image_encoder``, start
  frozen and expose ``unfreeze_encoders(k)`` for Phase 2 (see
  mmd_core/training/optim.py and Trainer._transition_to_phase2).
- trainable heads use the optimizer's name prefixes: ``metadata_encoder``,
  ``text_proj`` / ``image_proj`` / ``meta_proj``, ``classifier``.
- the final bias is initialized to the train prior like the main model.
"""

import logging

import torch
import torch.nn as nn
import torchvision.models as tv_models

from mmd_core.models.classification_head import initialize_classifier_prior_bias
from mmd_core.models.text_encoder import TextEncoder, resolve_text_model_name

logger = logging.getLogger(__name__)


class MetadataMLP(nn.Module):
    """ReLU MLP over scaled metadata (default widths 32-64-128 as in the original baselines)."""

    def __init__(self, input_dim: int, hidden_dims=(32, 64, 128)):
        super().__init__()
        layers, prev = [], input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU()]
            prev = h
        self.mlp = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class ResNetEncoder(nn.Module):
    """ResNet-50 global-average-pooled features (2048-d), frozen at init."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = tv_models.ResNet50_Weights.DEFAULT if pretrained else None
        resnet = tv_models.resnet50(weights=weights)
        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool)
        self.stages = nn.ModuleList([resnet.layer1, resnet.layer2, resnet.layer3, resnet.layer4])
        self.pool = resnet.avgpool
        self.out_dim = 2048
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_top_k(self, k: int) -> None:
        """Unfreeze the last k bottleneck blocks (16 in total), analogous to top-k ViT blocks."""
        blocks = [b for stage in self.stages for b in stage]
        for block in blocks[-k:]:
            for p in block.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.pool(x).flatten(1)


class PrimaryCaps(nn.Module):
    def __init__(self, in_channels=512, num_capsules=32, capsule_dim=8, kernel_size=9, stride=2):
        super().__init__()
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.conv = nn.Conv2d(in_channels, num_capsules * capsule_dim, kernel_size, stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        b, _, h, w = out.shape
        out = out.view(b, self.num_capsules, self.capsule_dim, h * w).permute(0, 1, 3, 2)
        out = out.reshape(b, -1, self.capsule_dim)
        sq = (out ** 2).sum(dim=-1, keepdim=True)
        return (sq / (1 + sq)) * out / torch.sqrt(sq + 1e-8)


class CapsuleEncoder(nn.Module):
    """CNN -> primary capsules -> capsule norms -> linear; trained from scratch."""

    def __init__(self, output_dim: int = 256, num_capsules: int = 32):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 256, kernel_size=9, stride=1),
            nn.ReLU(),
            nn.Conv2d(256, 512, kernel_size=9, stride=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(16),
        )
        self.caps = PrimaryCaps(512, num_capsules, 8, 9, 2)
        self.proj = nn.Linear(num_capsules * 4 * 4, output_dim)
        self.out_dim = output_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.caps(self.backbone(x)).norm(dim=-1))


class _Baseline(nn.Module):
    """Shared Trainer-facing plumbing."""

    def __init__(self, config: dict):
        super().__init__()
        # Instance (not class) defaults: a class attribute would shadow the
        # submodules nn.Module registers in _modules.
        self.text_encoder = None
        self.image_encoder = None
        self.metadata_encoder = None
        self.ablation_mode = config["ablation_mode"]
        self.bcfg = config["model"].get("baseline", {})
        self.n_meta = len(config.get("metadata_features", []))

    def _finish(self, config: dict) -> None:
        initialize_classifier_prior_bias(self.classifier, config)
        logger.info(
            f"{type(self).__name__}: {sum(p.numel() for p in self.parameters()):,} params, "
            f"{sum(p.numel() for p in self.parameters() if p.requires_grad):,} trainable at init"
        )

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Used by mmd_core.models.full_model.model_summary."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    def unfreeze_encoders(self, top_k: int) -> None:
        for enc in (self.text_encoder, self.image_encoder):
            if enc is not None:
                enc.unfreeze_top_k(top_k)

    def _text(self, batch):
        return self.text_encoder(batch["input_ids"], batch["attention_mask"])

    def _output(self, logits):
        return {"logits": logits, "is_multimodal": False}


class TextOnlyBaseline(_Baseline):
    """Text [CLS] + metadata MLP -> concat -> MLP (ablation_mode: text_metadata)."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.text_encoder = TextEncoder(resolve_text_model_name(config), freeze=True)
        self.metadata_encoder = MetadataMLP(self.n_meta, self.bcfg.get("metadata_hidden_dims", (32, 64, 128)))
        dim = self.text_encoder.output_dim + self.metadata_encoder.out_dim
        self.classifier = nn.Sequential(
            nn.Linear(dim, 256), nn.ReLU(), nn.Dropout(self.bcfg.get("dropout", 0.3)), nn.Linear(256, 1)
        )
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        fused = torch.cat([self._text(batch), self.metadata_encoder(batch["metadata"])], dim=1)
        return self._output(self.classifier(fused))


class MDVT(_Baseline):
    """Text + ResNet-50 + metadata, each projected to 512-d, fused by concat/avg/max."""

    FUSION_MODES = ("concat", "avg", "max")

    def __init__(self, config: dict):
        super().__init__(config)
        self.fusion = self.bcfg.get("fusion_method", "concat")
        if self.fusion not in self.FUSION_MODES:
            raise ValueError(f"fusion_method must be one of {self.FUSION_MODES}")
        self.text_encoder = TextEncoder(resolve_text_model_name(config), freeze=True)
        self.image_encoder = ResNetEncoder(pretrained=self.bcfg.get("image_pretrained", True))
        self.metadata_encoder = MetadataMLP(self.n_meta, self.bcfg.get("metadata_hidden_dims", (32, 64, 128)))
        proj = 512
        self.text_proj = nn.Linear(self.text_encoder.output_dim, proj)
        self.image_proj = nn.Linear(self.image_encoder.out_dim, proj)
        self.meta_proj = nn.Linear(self.metadata_encoder.out_dim, proj)
        fused_dim = proj * 3 if self.fusion == "concat" else proj
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512), nn.BatchNorm1d(512), nn.ReLU(),
            nn.Dropout(self.bcfg.get("dropout", 0.4)), nn.Linear(512, 1),
        )
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        t = self.text_proj(self._text(batch))
        v = self.image_proj(self.image_encoder(batch["pixel_values"]))
        m = self.meta_proj(self.metadata_encoder(batch["metadata"]))
        if self.fusion == "concat":
            fused = torch.cat([t, v, m], dim=1)
        elif self.fusion == "avg":
            fused = (t + v + m) / 3.0
        else:
            fused = torch.maximum(torch.maximum(t, v), m)
        return self._output(self.classifier(fused))


class CBFake(_Baseline):
    """Text + capsule image branch (trained from scratch) + metadata -> MLP."""

    def __init__(self, config: dict):
        super().__init__(config)
        self.text_encoder = TextEncoder(resolve_text_model_name(config), freeze=True)
        # Named image_proj so the optimizer puts it in the trainable fusion group.
        self.image_proj = CapsuleEncoder(output_dim=self.bcfg.get("caps_output_dim", 256))
        self.metadata_encoder = MetadataMLP(self.n_meta, self.bcfg.get("metadata_hidden_dims", (32, 64, 128)))
        fused_dim = self.text_encoder.output_dim + self.image_proj.out_dim + self.metadata_encoder.out_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 512), nn.BatchNorm1d(512), nn.GELU(),
            nn.Dropout(self.bcfg.get("dropout", 0.4)), nn.Linear(512, 1),
        )
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        fused = torch.cat(
            [self._text(batch), self.image_proj(batch["pixel_values"]), self.metadata_encoder(batch["metadata"])],
            dim=1,
        )
        return self._output(self.classifier(fused))


BASELINES = {"TextOnlyBaseline": TextOnlyBaseline, "MDVT": MDVT, "CBFake": CBFake}


def build_baseline(config: dict) -> nn.Module:
    arch = config["model"]["architecture"]
    if arch not in BASELINES:
        raise ValueError(f"Unknown baseline architecture '{arch}'; choose from {sorted(BASELINES)}")
    return BASELINES[arch](config)
