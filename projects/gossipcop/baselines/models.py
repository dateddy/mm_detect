"""Neural baselines on the mmd_core Trainer interface.

TextCNN, MDVT and CB-Fake follow their papers; every choice a paper leaves
open is listed in BRAIN/08_BASELINES_SPEC.md. The training protocol is shared
with the main model (same loss, two-phase schedule, early stopping and
threshold tuning), so rows of the comparison table differ only in the model:

- forward(batch) -> {"logits": (B, 1), "is_multimodal": False}; one logit with
  BCE instead of two classes with CrossEntropy, so CombinedLoss applies.
- pretrained encoders live in ``text_encoder`` / ``image_encoder``, start
  frozen and expose ``unfreeze_encoders(k)`` for Phase 2 (see
  mmd_core/training/optim.py and Trainer._transition_to_phase2).
- trainable parts use the optimizer's name prefixes: ``metadata_encoder``,
  ``text_proj`` / ``image_proj`` / ``meta_proj``, ``classifier``.
- the final bias is initialized to the train prior like the main model.
"""

import logging

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from transformers import AutoConfig, AutoModel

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


class TimmVisionEncoder(nn.Module):
    """Pooled features of a timm backbone (ViT: [CLS], Swin: average pool), frozen at init."""

    def __init__(self, model_name: str, pretrained: bool = True):
        super().__init__()
        self.model = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        self.out_dim = self.model.num_features
        for p in self.parameters():
            p.requires_grad = False

    def _blocks(self) -> list:
        if hasattr(self.model, "blocks"):  # ViT
            return list(self.model.blocks)
        return [b for stage in self.model.layers for b in stage.blocks]  # Swin

    def unfreeze_top_k(self, k: int) -> None:
        for block in self._blocks()[-k:]:
            for p in block.parameters():
                p.requires_grad = True
        if hasattr(self.model, "norm"):
            for p in self.model.norm.parameters():
                p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class VGG19Features(nn.Module):
    """
    Frozen ImageNet VGG-19 read at one of three depths, as the official baselines do:
    ``conv``   -> flattened last conv block, 512x7x7 = 25088 (SpotFake, include_top=False)
    ``fc7``    -> second 4096-d fully connected layer after ReLU (MVAE)
    ``logits`` -> the 1000-d ImageNet output (EANN reads ``vgg19(image)``)
    """

    OUT_DIMS = {"conv": 25088, "fc7": 4096, "logits": 1000}

    def __init__(self, layer: str, pretrained: bool = True):
        super().__init__()
        if layer not in self.OUT_DIMS:
            raise ValueError(f"layer must be one of {sorted(self.OUT_DIMS)}")
        vgg = tv_models.vgg19(weights=tv_models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features, self.avgpool = vgg.features, vgg.avgpool
        # classifier = [fc6, relu, drop, fc7, relu, drop, fc8]
        head = {"conv": 0, "fc7": 5, "logits": 7}[layer]
        self.head = nn.Sequential(*list(vgg.classifier.children())[:head])
        self.out_dim = self.OUT_DIMS[layer]
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_top_k(self, k: int) -> None:
        """All three papers keep VGG-19 frozen."""

    def train(self, mode: bool = True):
        # A fixed feature extractor: VGG's own dropout (between fc6 and fc7) stays off,
        # as with MVAE's precomputed features.
        return super().train(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.avgpool(self.features(x)).flatten(1))


class PooledBert(nn.Module):
    """BERT ``pooled_output`` (tanh dense over [CLS]) as SpotFake's TF-Hub BertLayer returns; frozen."""

    def __init__(self, model_name: str):
        super().__init__()
        self.model = AutoModel.from_pretrained(model_name)  # keeps the pooling layer
        self.output_dim = self.model.config.hidden_size
        for p in self.parameters():
            p.requires_grad = False

    def unfreeze_top_k(self, k: int) -> None:
        """SpotFake's final configuration has bert_trainable=False."""

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=input_ids, attention_mask=attention_mask).pooler_output


def squash(s: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Capsule non-linearity v = |s|^2 / (1 + |s|^2) * s / |s| (Sabour et al., 2017, eq. 1)."""
    sq = (s ** 2).sum(dim=dim, keepdim=True)
    return (sq / (1.0 + sq)) * s / torch.sqrt(sq + 1e-8)


class RoutingCapsules(nn.Module):
    """Fully connected capsule layer with routing-by-agreement (Sabour et al., 2017, Procedure 1)."""

    def __init__(self, in_caps: int, in_dim: int, out_caps: int, out_dim: int, iterations: int = 3):
        super().__init__()
        self.iterations = iterations
        self.W = nn.Parameter(0.01 * torch.randn(1, in_caps, out_caps, out_dim, in_dim))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        # u: (B, in_caps, in_dim) -> u_hat: (B, in_caps, out_caps, out_dim)
        u_hat = (self.W @ u[:, :, None, :, None]).squeeze(-1)
        b = torch.zeros(u_hat.shape[:3], device=u.device, dtype=u_hat.dtype)
        for r in range(self.iterations):
            c = F.softmax(b, dim=2)                       # coupling over output capsules
            v = squash((c.unsqueeze(-1) * u_hat).sum(dim=1))
            if r < self.iterations - 1:
                b = b + (u_hat * v.unsqueeze(1)).sum(dim=-1)
        return v                                          # (B, out_caps, out_dim)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class CapsNet(nn.Module):
    """
    CapsNet of Sabour et al. (2017) with the layer sizes of CB-Fake's Table 9, trained from scratch:
    COL Conv 1->256 @9x9 -> PCL 8 x 32 channels @9x9 stride 2 (32*6*6 = 1152 capsules of 8D on a
    28x28 input) -> CCL ``out_caps`` class capsules of 16D by routing-by-agreement.
    The ImageNet-normalized RGB input is un-normalized, converted to luminance (in_channels=1)
    and resized to ``image_size``. ``forward`` returns the class capsules (B, out_caps, out_dim).
    """

    def __init__(self, image_size: int = 28, in_channels: int = 1, out_caps: int = 2, out_dim: int = 16,
                 iterations: int = 3):
        super().__init__()
        self.image_size = image_size
        self.in_channels = in_channels
        self.conv1 = nn.Conv2d(in_channels, 256, kernel_size=9, stride=1)
        self.primary = nn.Conv2d(256, 32 * 8, kernel_size=9, stride=2)
        grid = ((image_size - 8) - 9) // 2 + 1
        if grid < 1:
            raise ValueError(f"image_size={image_size} is too small for CapsNet (needs >= 25)")
        self.routing = RoutingCapsules(32 * grid * grid, 8, out_caps, out_dim, iterations)
        self.out_dim = out_caps * out_dim
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("luma", torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1), persistent=False)

    def _prepare(self, x: torch.Tensor) -> torch.Tensor:
        if self.in_channels == 1 and x.shape[1] == 3:
            x = ((x * self.std + self.mean) * self.luma).sum(dim=1, keepdim=True)
        if x.shape[-1] != self.image_size or x.shape[-2] != self.image_size:
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(self._prepare(x)))
        p = self.primary(x)                                        # (B, 32*8, g, g)
        b, _, g, _ = p.shape
        p = p.view(b, 32, 8, g * g).permute(0, 1, 3, 2).reshape(b, 32 * g * g, 8)
        return self.routing(squash(p))                             # (B, out_caps, out_dim)


def margin_loss(caps: torch.Tensor, labels: torch.Tensor, m_pos=0.9, m_neg=0.1, lam=0.5) -> torch.Tensor:
    """Sabour et al. margin loss (CB-Fake eq. 8-10): sum over class capsules, mean over the batch."""
    lengths = caps.norm(dim=-1)                                    # (B, K)
    t = F.one_hot(labels.long().view(-1), lengths.shape[1]).float()
    per_class = t * F.relu(m_pos - lengths) ** 2 + lam * (1 - t) * F.relu(lengths - m_neg) ** 2
    return per_class.sum(dim=1).mean()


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


class TextCNN(_Baseline):
    """
    Kim (2014) CNN-rand: randomly initialized 300-d embeddings, filter windows 3/4/5
    with 100 maps each, ReLU, max-over-time pooling, dropout 0.5, one output unit.
    Tokens come from the configured tokenizer (``text_model_name`` is used for its
    vocabulary only); no pretrained weights (ablation_mode: text_only).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        tok_cfg = AutoConfig.from_pretrained(resolve_text_model_name(config))
        emb_dim = self.bcfg.get("embedding_dim", 300)
        windows = self.bcfg.get("filter_windows", (3, 4, 5))
        n_maps = self.bcfg.get("feature_maps", 100)
        # Named text_proj so the optimizer trains it in the fusion group from epoch 1.
        self.text_proj = nn.ModuleDict({
            "embedding": nn.Embedding(tok_cfg.vocab_size, emb_dim, padding_idx=tok_cfg.pad_token_id),
            "convs": nn.ModuleList(nn.Conv1d(emb_dim, n_maps, w) for w in windows),
        })
        # Kim's code draws unknown-word vectors from U[-0.25, 0.25]; padding stays zero.
        with torch.no_grad():
            emb = self.text_proj["embedding"]
            emb.weight.uniform_(-0.25, 0.25)
            if emb.padding_idx is not None:
                emb.weight[emb.padding_idx].zero_()
        self.windows = tuple(windows)
        self.classifier = nn.Sequential(nn.Dropout(self.bcfg.get("dropout", 0.5)), nn.Linear(n_maps * len(windows), 1))
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        x = self.text_proj["embedding"](batch["input_ids"]).transpose(1, 2)   # (B, emb, L)
        if x.shape[-1] < max(self.windows):
            x = F.pad(x, (0, max(self.windows) - x.shape[-1]))
        pooled = [F.relu(conv(x)).max(dim=-1).values for conv in self.text_proj["convs"]]
        return self._output(self.classifier(torch.cat(pooled, dim=1)))


class MDVT(_Baseline):
    """
    MDVT (Wu et al., MLNLP 2023, Sec. 3): text [CLS] -> r_t = W_tf r_TE (linear); image
    pooled features -> r_v = ReLU(W_vf r_IE); fusion by concatenate / maximum / add /
    average; detector = two fully connected layers. MDVT-MS = MacBERT-base + Swin-B +
    average (Sec. 4.5.1, Table 2; the abstract says maximum). MacBERT is Chinese-only, so
    the English run uses bert-base-uncased. No metadata (ablation_mode: text_image).
    """

    FUSION_MODES = ("concat", "max", "add", "avg")

    def __init__(self, config: dict):
        super().__init__(config)
        self.fusion = self.bcfg.get("fusion_method", "avg")
        if self.fusion not in self.FUSION_MODES:
            raise ValueError(f"fusion_method must be one of {self.FUSION_MODES}")
        self.text_encoder = TextEncoder(resolve_text_model_name(config), freeze=True)
        self.image_encoder = TimmVisionEncoder(
            self.bcfg.get("image_backbone", "swin_base_patch4_window7_224"),
            pretrained=self.bcfg.get("image_pretrained", True),
        )
        dim = self.bcfg.get("fusion_dim", 768)                      # p in the paper
        self.text_proj = nn.Linear(self.text_encoder.output_dim, dim)
        self.image_proj = nn.Sequential(nn.Linear(self.image_encoder.out_dim, dim), nn.ReLU())
        fused_dim = dim * 2 if self.fusion == "concat" else dim
        hidden = self.bcfg.get("classifier_hidden", 256)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden), nn.ReLU(), nn.Dropout(self.bcfg.get("dropout", 0.0)), nn.Linear(hidden, 1)
        )
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        t = self.text_proj(self._text(batch))
        v = self.image_proj(self.image_encoder(batch["pixel_values"]))
        if self.fusion == "concat":
            fused = torch.cat([v, t], dim=1)
        elif self.fusion == "max":
            fused = torch.maximum(v, t)
        elif self.fusion == "add":
            fused = v + t
        else:
            fused = (v + t) / 2.0
        return self._output(self.classifier(fused))


class CBFake(_Baseline):
    """
    CB-Fake (Palani et al., MTAP 2022, Sec. 4-5.3):
    text: BERT-base-uncased [CLS] (768) -> Dropout 0.2 -> FC 768 -> FC 32 = F_textual;
    image: CapsNet of Table 9 (grayscale 28x28, 1152 primary capsules, 2 class capsules
    x 16D) -> flattened 32-d F_visual, trained with the margin loss (eq. 8-10);
    fusion: 50-50 element-wise average of the two 32-d vectors (Sec. 4.4);
    classifier: hidden layer -> fake/real. No metadata (ablation_mode: text_image).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        self.text_encoder = TextEncoder(resolve_text_model_name(config), freeze=True)
        feat = self.bcfg.get("feature_dim", 32)
        self.text_proj = nn.Sequential(
            nn.Dropout(self.bcfg.get("text_dropout", 0.2)),
            nn.Linear(self.text_encoder.output_dim, 768), nn.ReLU(),
            nn.Linear(768, feat), nn.ReLU(),
        )
        # Named image_proj so the optimizer trains it in the fusion group from epoch 1.
        self.image_proj = CapsNet(
            image_size=self.bcfg.get("caps_image_size", 28),
            in_channels=self.bcfg.get("caps_in_channels", 1),
            out_caps=self.bcfg.get("caps_out_capsules", 2),
            out_dim=self.bcfg.get("caps_out_dim", 16),
            iterations=self.bcfg.get("routing_iterations", 3),
        )
        if self.image_proj.out_dim != feat:
            raise ValueError(f"CapsNet output {self.image_proj.out_dim} must equal feature_dim {feat} for averaging")
        self.text_weight = self.bcfg.get("text_weight", 0.5)
        self.margin_weight = self.bcfg.get("margin_loss_weight", 1.0)
        hidden = self.bcfg.get("classifier_hidden", 32)
        self.classifier = nn.Sequential(nn.Linear(feat, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        caps = self.image_proj(batch["pixel_values"])                   # (B, 2, 16)
        t = self.text_proj(self._text(batch))
        fused = self.text_weight * t + (1.0 - self.text_weight) * caps.flatten(1)
        out = self._output(self.classifier(fused))
        if self.margin_weight > 0 and "label" in batch:
            out["model_loss"] = self.margin_weight * margin_loss(caps, batch["label"])
        return out


def _mlp(dims, act, dropout: float = 0.0) -> nn.Sequential:
    """Dense stack dims[0] -> ... -> dims[-1], activation (and dropout) after every layer."""
    layers = []
    for a, b in zip(dims[:-1], dims[1:]):
        layers += [nn.Linear(a, b), act()]
        if dropout:
            layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class SpotFake(_Baseline):
    """
    SpotFake (Singhal et al., BigMM 2019), final Twitter configuration of the official
    notebook: frozen BERT-base-uncased pooled output -> Dense 768 relu -> Dropout 0.4 ->
    Dense 32 relu; frozen VGG-19 conv base -> flatten -> Dense 2742 relu -> Dropout 0.4 ->
    Dense 32 relu; concat -> Dropout 0.4 -> Dense 35 relu -> Dropout 0.4 -> 1 output.
    """

    def __init__(self, config: dict):
        super().__init__(config)
        p = self.bcfg.get("dropout", 0.4)
        self.text_encoder = PooledBert(resolve_text_model_name(config))
        self.image_encoder = VGG19Features("conv", pretrained=self.bcfg.get("image_pretrained", True))
        self.text_proj = nn.Sequential(
            _mlp([self.text_encoder.output_dim, self.bcfg.get("text_hidden", 768)], nn.ReLU, p),
            _mlp([self.bcfg.get("text_hidden", 768), self.bcfg.get("repr_size", 32)], nn.ReLU),
        )
        self.image_proj = nn.Sequential(
            _mlp([self.image_encoder.out_dim, self.bcfg.get("vis_hidden", 2742)], nn.ReLU, p),
            _mlp([self.bcfg.get("vis_hidden", 2742), self.bcfg.get("repr_size", 32)], nn.ReLU),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p),
            _mlp([2 * self.bcfg.get("repr_size", 32), self.bcfg.get("final_hidden", 35)], nn.ReLU, p),
            nn.Linear(self.bcfg.get("final_hidden", 35), 1),
        )
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        t = self.text_proj(self._text(batch))
        v = self.image_proj(self.image_encoder(batch["pixel_values"]))
        return self._output(self.classifier(torch.cat([t, v], dim=1)))


class EANN(_Baseline):
    """
    EANN (Wang et al., KDD 2018) as in the official CNN_Fusion: 32-d word embeddings
    (masked) -> Text-CNN windows 1-4 x 20 filters, leaky ReLU, max-pool -> Dense 32
    leaky ReLU; frozen VGG-19 1000-d output -> Dense 32 leaky ReLU; concat -> fake/real.
    The event discriminator needs event labels, which GossipCop does not have, so this
    is the paper's own EANN- variant (no adversarial event branch).
    """

    def __init__(self, config: dict):
        super().__init__(config)
        tok_cfg = AutoConfig.from_pretrained(resolve_text_model_name(config))
        emb_dim = self.bcfg.get("embed_dim", 32)
        hidden = self.bcfg.get("hidden_dim", 32)
        n_filters = self.bcfg.get("filter_num", 20)
        windows = self.bcfg.get("window_sizes", (1, 2, 3, 4))
        self.image_encoder = VGG19Features("logits", pretrained=self.bcfg.get("image_pretrained", True))
        self.text_proj = nn.ModuleDict({
            "embed": nn.Embedding(tok_cfg.vocab_size, emb_dim),
            "convs": nn.ModuleList(nn.Conv2d(1, n_filters, (k, emb_dim)) for k in windows),
            "fc1": nn.Linear(len(windows) * n_filters, hidden),
        })
        self.image_proj = nn.Linear(self.image_encoder.out_dim, hidden)
        self.windows = tuple(windows)
        self.classifier = nn.Linear(2 * hidden, 1)  # official: Linear(64, 2) + softmax
        self._finish(config)

    def forward(self, batch: dict) -> dict:
        v = F.leaky_relu(self.image_proj(self.image_encoder(batch["pixel_values"])))
        x = self.text_proj["embed"](batch["input_ids"]) * batch["attention_mask"].unsqueeze(2).float()
        if x.shape[1] < max(self.windows):
            x = F.pad(x, (0, 0, 0, max(self.windows) - x.shape[1]))
        x = x.unsqueeze(1)                                                  # (B, 1, L, emb)
        t = [F.leaky_relu(conv(x)).squeeze(3).max(dim=2).values for conv in self.text_proj["convs"]]
        t = F.leaky_relu(self.text_proj["fc1"](torch.cat(t, dim=1)))
        return self._output(self.classifier(torch.cat([t, v], dim=1)))


class MVAE(_Baseline):
    """
    MVAE (Khattar et al., WWW 2019) as in the official Keras model: a multimodal VAE whose
    latent code feeds the fake-news detector, trained jointly.
    Encoder: 32-d embeddings -> BiLSTM 32 (seq) -> BiLSTM 32 -> Dense 32 tanh; VGG-19 fc7
    4096 -> Dense 1024 tanh -> Dense 32 tanh; concat -> Dense 64 tanh -> z_mean, z_log_var
    (64); z = mean + exp(logvar / 2) * N(0, 0.01^2).
    Decoder: Dense 32 tanh -> repeat L -> LSTM 32 -> LSTM 32 -> softmax over the vocabulary;
    Dense 32 tanh -> Dense 1024 tanh -> Dense 4096 sigmoid.
    Detector: Dense 64 tanh -> Dense 32 tanh -> 1 output.
    Loss = BCE + text cross-entropy + (image MSE + KL) + L2 (0.05 on encoder/decoder
    kernels, 0.3 on the detector's hidden kernels), all weights 1 as in Keras compile().
    """

    def __init__(self, config: dict):
        super().__init__(config)
        tok_cfg = AutoConfig.from_pretrained(resolve_text_model_name(config))
        self.vocab_size = tok_cfg.vocab_size
        self.latent = self.bcfg.get("latent_dim", 64)
        self.reg_lambda = self.bcfg.get("reg_lambda", 0.05)
        self.fnd_lambda = self.bcfg.get("fnd_lambda", 0.3)
        self.eps_std = self.bcfg.get("sampling_std", 0.01)
        self.image_encoder = VGG19Features("fc7", pretrained=self.bcfg.get("image_pretrained", True))
        self.text_proj = nn.ModuleDict({
            "embed": nn.Embedding(self.vocab_size, 32),
            "lstm1": nn.LSTM(32, 32, batch_first=True, bidirectional=True),
            "lstm2": nn.LSTM(64, 32, batch_first=True, bidirectional=True),
            "fc": nn.Linear(64, 32),
            "dec_fc": nn.Linear(self.latent, 32),
            "dec_lstm1": nn.LSTM(32, 32, batch_first=True),
            "dec_lstm2": nn.LSTM(32, 32, batch_first=True),
            "dec_out": nn.Linear(32, self.vocab_size),
        })
        self.image_proj = nn.ModuleDict({
            "fc1": nn.Linear(4096, 1024),
            "fc2": nn.Linear(1024, 32),
            "dec_fc1": nn.Linear(self.latent, 32),
            "dec_fc2": nn.Linear(32, 1024),
            "dec_out": nn.Linear(1024, 4096),
            # joint encoder layers live here so the optimizer puts them in the fusion group
            "shared": nn.Linear(64, 64),
            "z_mean": nn.Linear(64, self.latent),
            "z_log_var": nn.Linear(64, self.latent),
        })
        self.classifier = nn.Sequential(
            nn.Linear(self.latent, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 1)
        )
        self._finish(config)

    def _l2(self) -> torch.Tensor:
        """Keras kernel_regularizer=l2(lambda) adds lambda * sum(W^2) for each regularized kernel."""
        t, i = self.text_proj, self.image_proj
        enc_dec = [t["fc"].weight, t["dec_fc"].weight, i["fc1"].weight, i["fc2"].weight, i["shared"].weight,
                   i["dec_fc1"].weight, i["dec_fc2"].weight]
        for name in ("lstm1", "lstm2", "dec_lstm1", "dec_lstm2"):  # input kernels only, both directions
            enc_dec += [w for n, w in t[name].named_parameters() if n.startswith("weight_ih")]
        fnd = [self.classifier[0].weight, self.classifier[2].weight]
        return self.reg_lambda * sum((w ** 2).sum() for w in enc_dec) + self.fnd_lambda * sum((w ** 2).sum() for w in fnd)

    def forward(self, batch: dict) -> dict:
        t, i = self.text_proj, self.image_proj
        ids = batch["input_ids"]
        img = self.image_encoder(batch["pixel_values"])                       # (B, 4096)

        h_t, _ = t["lstm1"](t["embed"](ids))
        _, (h_n, _) = t["lstm2"](h_t)
        txt = torch.tanh(t["fc"](torch.cat([h_n[0], h_n[1]], dim=1)))         # last states, fwd + bwd
        vis = torch.tanh(i["fc2"](torch.tanh(i["fc1"](img))))
        h = torch.tanh(i["shared"](torch.cat([txt, vis], dim=1)))
        z_mean, z_log_var = i["z_mean"](h), i["z_log_var"](h)
        z = z_mean + torch.exp(0.5 * z_log_var) * torch.randn_like(z_mean) * self.eps_std if self.training else z_mean

        dec = torch.tanh(t["dec_fc"](z)).unsqueeze(1).expand(-1, ids.shape[1], -1)
        dec, _ = t["dec_lstm2"](t["dec_lstm1"](dec)[0])
        text_ce = F.cross_entropy(t["dec_out"](dec).reshape(-1, self.vocab_size), ids.reshape(-1))
        img_rec = torch.sigmoid(i["dec_out"](torch.tanh(i["dec_fc2"](torch.tanh(i["dec_fc1"](z))))))
        kl = -0.5 * torch.mean(1 + z_log_var - z_mean ** 2 - torch.exp(z_log_var), dim=-1).mean()
        model_loss = text_ce + F.mse_loss(img_rec, img) + kl + self._l2()

        out = self._output(self.classifier(z))
        out["model_loss"] = model_loss
        return out


BASELINES = {"TextOnlyBaseline": TextOnlyBaseline, "TextCNN": TextCNN, "MDVT": MDVT, "CBFake": CBFake,
             "SpotFake": SpotFake, "EANN": EANN, "MVAE": MVAE}


def build_baseline(config: dict) -> nn.Module:
    arch = config["model"]["architecture"]
    if arch not in BASELINES:
        raise ValueError(f"Unknown baseline architecture '{arch}'; choose from {sorted(BASELINES)}")
    return BASELINES[arch](config)
