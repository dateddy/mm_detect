# src/training/trainer.py
"""Training orchestration for the multimodal misinformation detector."""

import argparse
import json
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.cuda.amp import GradScaler
from torch.utils.data import DataLoader

from mmd_core.evaluation.metrics import compute_all_metrics, find_best_threshold, log_metrics_to_file
from mmd_core.losses.combined_loss import CombinedLoss
from mmd_core.training.early_stopping import EarlyStopping
from mmd_core.training.optim import build_optimizer_phase1
from mmd_core.training.scheduler import get_scheduler
from mmd_core.utils.checkpoint import load_checkpoint, save_checkpoint, save_weights
from mmd_core.utils.logger import get_logger
from mmd_core.utils.seed import set_seed

logger = logging.getLogger(__name__)


class Trainer:
    """
    Trainer for the multimodal misinformation detector.

    Supports two-phase training protocol:
    - Phase 1: Frozen encoders, train fusion + classification head
    - Phase 2: Unfrozen top-k encoder blocks, train all with differential learning rates
    """

    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        loss_fn: CombinedLoss,
        config: dict,
        device: torch.device,
        experiment_name: str = "default",
        logger_obj=None,
        run_dir=None,
    ):
        """
        Initialize trainer.

        Args:
            model: Any mmd_core model returning an output dict with 'logits'.
            train_loader: Training data loader.
            val_loader: Validation data loader.
            loss_fn: CombinedLoss instance.
            config: Configuration dictionary.
            device: Device to run on (cpu or cuda).
            experiment_name: Experiment name for checkpoint directories (default: "default").
            logger_obj: Logger instance (optional).
            run_dir: ``mmd_core.tracking.RunDir``. Checkpoints (best.pt, last.pt) and
                history.csv go there; without it checkpoints go to
                ``paths.checkpoint_dir/<experiment_name>/checkpoints`` and no history is kept.
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.loss_fn = loss_fn
        self.criterion = loss_fn  # Alias for backward compatibility
        self.config = config
        self.device = device
        self.experiment_name = experiment_name
        self.logger = logger_obj or logger
        self.run = run_dir
        self.checkpoint_dir = (
            run_dir.checkpoints if run_dir is not None
            else Path(config["paths"]["checkpoint_dir"]) / experiment_name / "checkpoints"
        )
        self.save_last = config["training"].get("save_last_checkpoint", True)
        self.start_epoch = 0
        # Filled by evaluate(): sample ids, labels and probabilities of the last call.
        self.last_predictions = None

        # === NEW: PROMPT 4 â€” Detect model modalities and adapt modality dropout ===
        self._detect_modalities()
        
        # Initialize optimizer with Phase 1 setup (encoders frozen)
        # Note: Encoders are already frozen by model.__init__
        # Using build_optimizer_phase1() to avoid allocating optimizer state
        # for 220M frozen encoder parameters (~1.3 GB on GPU)
        # Also includes learnable temperature parameter from contrastive loss
        self.optimizer, _ = build_optimizer_phase1(self.model, self.loss_fn, config)


        # Gradient accumulation: one optimizer/scheduler step per
        # `accumulation_steps` micro-batches (1 = step every batch).
        self.accumulation_steps = max(1, int(config["training"].get("accumulation_steps", 1)))

        # Initialize scheduler (step-based warmup + cosine decay)
        total_steps = (
            math.ceil(len(train_loader) / self.accumulation_steps)
            * config["training"]["max_epochs"]
        )
        self.scheduler = get_scheduler(
            self.optimizer,
            warmup_steps=config["training"].get("warmup_steps", 500),
            total_steps=total_steps,
            lr_min=config["training"].get("lr_min", 1e-7),
        )

        # Initialize mixed precision scaler if enabled
        self.mixed_precision = config["training"].get(
            "use_amp",
            config["training"].get("mixed_precision", False),
        )
        self.scaler = GradScaler() if self.mixed_precision else None

        # Initialize early stopping with config metric
        early_stop_patience = config["training"].get(
            "early_stopping_patience",
            config["training"].get("patience", 8),
        )
        early_stop_metric = config["training"].get("early_stopping_metric", "f1_macro")
        ema_alpha = config["training"].get("early_stopping_ema_alpha", 0.7)
        
        self.early_stopping = EarlyStopping(
            patience=early_stop_patience,
            metric=early_stop_metric,
            mode="max",
            ema_alpha=ema_alpha,
        )

        # Initialize best checkpoint tracking
        self.best_metric = -float("inf")
        self.best_checkpoint_path = None
        self.best_epoch = None

        # Step counter for scheduler
        self.global_step = 0
        self.phase_2_started = False
        self.phase2_start_step = None
        self.phase2_warmup_steps = None

        self.logger.info("Trainer initialized successfully")

    def _detect_modalities(self) -> None:
        """
        Detect which modalities the model has by inspecting encoder attributes.
        Auto-disable modality dropout if model has < 2 modalities.
        """
        # Check for encoder attributes
        self._has_text = (
            hasattr(self.model, "text_encoder") 
            and self.model.text_encoder is not None
        )
        self._has_image = (
            hasattr(self.model, "image_encoder") 
            and self.model.image_encoder is not None
        )
        self._has_metadata = (
            hasattr(self.model, "metadata_encoder") 
            and self.model.metadata_encoder is not None
        )
        
        n_modalities = self._count_modalities()
        
        # Get configured modality dropout
        configured_dropout = self.config["training"].get("modality_dropout", 0.0)
        
        ablation_mode = self.config.get("ablation_mode", getattr(self.model, "ablation_mode", "full"))

        if ablation_mode == "full_no_modality_dropout":
            self.modality_dropout = 0.0
            self.logger.info(
                f"[Trainer] mode='full_no_modality_dropout': "
                f"modality dropout DISABLED (was {configured_dropout})"
            )
        elif n_modalities < 2 and configured_dropout > 0:
            self.logger.warning(
                f"[Trainer] Model has only {n_modalities} modality (text={self._has_text}, "
                f"image={self._has_image}, meta={self._has_metadata}). "
                f"Modality dropout requires 2+ modalities. "
                f"Forcing modality_dropout=0 (was {configured_dropout})"
            )
            self.modality_dropout = 0.0
        else:
            self.modality_dropout = configured_dropout
        
        self.logger.info(
            f"[Trainer] Modalities detected: text={self._has_text}, image={self._has_image}, "
            f"meta={self._has_metadata} ({n_modalities} total) | modality_dropout={self.modality_dropout}"
        )

    def _count_modalities(self) -> int:
        """Count active modalities in the model."""
        return sum([self._has_text, self._has_image, self._has_metadata])

    def _log_attention_diagnostics(self, epoch: int) -> None:
        """Log cross-attention gate statistics if applicable."""
        dual_cross_attn = getattr(self.model, "dual_cross_attn", None)
        if dual_cross_attn is None and hasattr(self.model, "module"):
            dual_cross_attn = getattr(self.model.module, "dual_cross_attn", None)

        if dual_cross_attn is None:
            return

        try:
            if hasattr(dual_cross_attn, "get_combined_stats"):
                stats = dual_cross_attn.get_combined_stats()
                self.logger.info(
                    f"[Epoch {epoch + 1}] Selective Attention: "
                    f"sample_gate=[mean={stats['sample_gate_mean']:.3f}, "
                    f"std={stats['sample_gate_std']:.3f}, "
                    f"min={stats['sample_gate_min']:.3f}, "
                    f"max={stats['sample_gate_max']:.3f}] | "
                    f"text_gate=[mean={stats['text_gate_mean']:.3f}, "
                    f"std={stats['text_gate_std']:.3f}] | "
                    f"image_gate=[mean={stats['image_gate_mean']:.3f}, "
                    f"std={stats['image_gate_std']:.3f}]"
                )
            elif hasattr(dual_cross_attn, "get_gate_stats"):
                stats = dual_cross_attn.get_gate_stats()
                self.logger.info(
                    f"[Epoch {epoch + 1}] Attention gates: "
                    f"text=[mean={stats['text_gate_mean']:.3f}, "
                    f"min={stats['text_gate_min']:.3f}, "
                    f"max={stats['text_gate_max']:.3f}, "
                    f"std={stats['text_gate_std']:.3f}] | "
                    f"image=[mean={stats['image_gate_mean']:.3f}, "
                    f"min={stats['image_gate_min']:.3f}, "
                    f"max={stats['image_gate_max']:.3f}, "
                    f"std={stats['image_gate_std']:.3f}]"
                )
        except Exception:
            return

    def analyze_sample_gates(self, val_loader: DataLoader, save_path: str | Path | None = None):
        """Collect per-sample selective attention gates on a validation loader."""
        model_for_attr = self.model.module if hasattr(self.model, "module") else self.model
        dual_cross_attn = getattr(model_for_attr, "dual_cross_attn", None)
        if dual_cross_attn is None or not hasattr(dual_cross_attn, "get_sample_gate_stats"):
            return None

        self.model.eval()
        sample_gates = []
        sample_labels = []
        sample_correct = []

        threshold = getattr(self, "_val_best_threshold", 0.5)
        with torch.no_grad():
            for batch in val_loader:
                batch = self._move_batch_to_device(batch)
                output = self.model(batch)
                gates = getattr(dual_cross_attn, "_last_sample_gates", None)
                if gates is None:
                    continue

                logits = output["logits"].squeeze(-1)
                preds = (torch.sigmoid(logits) >= threshold).long()
                labels = batch["label"].long()

                sample_gates.extend(gates.detach().cpu().tolist())
                sample_labels.extend(labels.detach().cpu().tolist())
                sample_correct.extend((preds == labels).detach().cpu().tolist())

        if not sample_gates:
            return None

        sample_gates_np = np.array(sample_gates)
        sample_labels_np = np.array(sample_labels)
        sample_correct_np = np.array(sample_correct)

        self.logger.info("=" * 50)
        self.logger.info("Sample Gate Analysis")
        self.logger.info("=" * 50)
        self.logger.info(f"Mean sample_gate: {sample_gates_np.mean():.4f}")
        self.logger.info(f"Std sample_gate:  {sample_gates_np.std():.4f}")

        for lo, hi in [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]:
            mask = (sample_gates_np >= lo) & (sample_gates_np < hi)
            n = int(mask.sum())
            if n == 0:
                continue
            acc = sample_correct_np[mask].mean()
            pos_rate = sample_labels_np[mask].mean()
            self.logger.info(
                f"  Gate [{lo:.1f}, {hi:.1f}): n={n} "
                f"({n / len(sample_gates_np) * 100:.1f}%), "
                f"acc={acc:.4f}, pos_rate={pos_rate:.4f}"
            )

        if save_path is not None:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(
                save_path,
                sample_gates=sample_gates_np,
                sample_labels=sample_labels_np,
                sample_correct=sample_correct_np,
            )

        return {
            "sample_gates": sample_gates_np,
            "sample_labels": sample_labels_np,
            "sample_correct": sample_correct_np,
        }

    def apply_modality_dropout(self, batch: dict) -> dict:
        """
        Randomly drop one modality per sample with probability self.modality_dropout.
        Only drops modalities that are actually present in the model.
        Updates batch['valid_mask'] to mark which samples have all modalities intact.
        
        Used to regularize the model to be robust to missing modalities.
        
        Args:
            batch: Batch dictionary from DataLoader
            
        Returns:
            Modified batch with modality dropout applied and 'valid_mask' added
        """
        if self.modality_dropout <= 0:
            # No dropout â€” all samples are valid
            B = batch["label"].shape[0]
            device = batch["label"].device
            batch["valid_mask"] = torch.ones(B, dtype=torch.bool, device=device)
            return batch
        
        B = batch["label"].shape[0]
        device = batch["label"].device
        
        # For each sample, decide if modality dropout happens
        drop_mask = torch.rand(B, device=device) < self.modality_dropout  # [B] bool
        
        # Collect droppable modalities based on available batch keys
        droppable = []
        has_text_keys = "input_ids" in batch and "attention_mask" in batch
        has_image_keys = "pixel_values" in batch
        
        if self._has_text and has_text_keys:
            droppable.append("text")
        if self._has_image and has_image_keys:
            droppable.append("image")
        # metadata is never dropped (it's always small structured features)
        
        if len(droppable) == 0:
            # No modalities to drop (missing keys), mark all as valid
            batch["valid_mask"] = torch.ones(B, dtype=torch.bool, device=device)
            return batch
        
        # For each sample where dropout happens, randomly pick which modality to drop
        choice_idx = torch.randint(0, len(droppable), (B,), device=device)
        
        for i, modality in enumerate(droppable):
            mask_i = drop_mask & (choice_idx == i)  # samples that drop this modality
            if not mask_i.any():
                continue
            
            if modality == "text":
                # Zero out text by setting input_ids to 0 and keeping only [CLS]
                if "input_ids" in batch:
                    batch["input_ids"][mask_i] = 0
                if "attention_mask" in batch:
                    batch["attention_mask"][mask_i] = 0
                    batch["attention_mask"][mask_i, 0] = 1  # keep [CLS] token
                
            elif modality == "image":
                # Zero out image
                if "pixel_values" in batch:
                    batch["pixel_values"][mask_i] = 0.0
        
        # valid_mask: True if NO modality was dropped for this sample
        # Used by contrastive loss to skip samples with dropped modalities
        batch["valid_mask"] = ~drop_mask
        
        return batch

    def _transition_to_phase2(self) -> None:
        """
        Transition from Phase 1 (frozen encoders) to Phase 2 (fine-tuning encoders).
        
        Called exactly once at the start of Phase 2 (epoch freeze_encoder_epochs + 1).
        
        This is the CRITICAL phase where we:
        1. Unfreeze top-k encoder blocks in the model
        2. Inject those newly trainable params into the optimizer's empty encoder groups
        3. Update learning rates and scheduler state
        
        Without this injection, unfrozen params won't be optimized because they were
        never registered in any optimizer param_group.
        
        Actions:
        - Unfreeze top-k encoder blocks in model via model.unfreeze_encoders()
        - Extract the newly trainable text_encoder and image_encoder params
        - Inject into optimizer.param_groups[0] (text_encoder) and [1] (image_encoder)
        - Set their LR to config["training"]["lr_encoders"]
        - Initialize AdamW state (m_t=0, v_t=0) for them on first optimizer.step()
        - Update scheduler's base_lrs if it tracks by param_group index
        - Log statistics about the transition
        """
        cfg_training = self.config["training"]
        k = cfg_training.get("unfreeze_top_k_blocks", 4)
        
        # ===== STEP 1: Unfreeze encoder blocks in the model =====
        self.logger.info(f"Unfreezing top-{k} encoder blocks...")
        if hasattr(self.model, "unfreeze_encoders"):
            self.model.unfreeze_encoders(k)
        elif hasattr(self.model, "transition_to_phase2"):
            self.model.transition_to_phase2(k)
        
        # ===== STEP 2: Collect newly trainable encoder parameters =====
        text_unfrozen_params = []
        text_encoder = getattr(self.model, "text_encoder", None)
        if text_encoder is not None:
            for p in text_encoder.parameters():
                if p.requires_grad:
                    text_unfrozen_params.append(p)
        
        image_unfrozen_params = []
        image_encoder = getattr(self.model, "image_encoder", None)
        if image_encoder is not None:
            for p in image_encoder.parameters():
                if p.requires_grad:
                    image_unfrozen_params.append(p)
        
        n_text = sum(p.numel() for p in text_unfrozen_params)
        n_image = sum(p.numel() for p in image_unfrozen_params)
        
        self.logger.info(
            f"Collected {len(text_unfrozen_params)} text encoder params "
            f"({n_text:,} total) and {len(image_unfrozen_params)} image encoder params "
            f"({n_image:,} total)"
        )
        
        # ===== STEP 3: Inject into optimizer's empty param groups =====
        # Group 0: text_encoder (was empty, now populated)
        assert self.optimizer.param_groups[0]["name"] == "text_encoder", \
            "Expected param_group[0] to be text_encoder"
        self.optimizer.param_groups[0]["params"] = text_unfrozen_params
        self.optimizer.param_groups[0]["lr"] = cfg_training.get("lr_encoders", 1.0e-5)
        self.optimizer.param_groups[0]["initial_lr"] = cfg_training.get("lr_encoders", 1.0e-5)
        
        # Group 1: image_encoder (was empty, now populated)
        assert self.optimizer.param_groups[1]["name"] == "image_encoder", \
            "Expected param_group[1] to be image_encoder"
        self.optimizer.param_groups[1]["params"] = image_unfrozen_params
        self.optimizer.param_groups[1]["lr"] = cfg_training.get("lr_encoders", 1.0e-5)
        self.optimizer.param_groups[1]["initial_lr"] = cfg_training.get("lr_encoders", 1.0e-5)
        
        # ===== STEP 4: Update scheduler's base_lrs if applicable =====
        # Some schedulers (like CosineAnnealingWarmRestarts, StepLR) track base_lrs
        if hasattr(self.scheduler, "base_lrs"):
            # Ensure scheduler knows about the new effective LRs for groups 0 and 1
            if len(self.scheduler.base_lrs) >= 4:
                self.scheduler.base_lrs[0] = cfg_training.get("lr_encoders", 1.0e-5)
                self.scheduler.base_lrs[1] = cfg_training.get("lr_encoders", 1.0e-5)
                self.logger.info(
                    f"Updated scheduler base_lrs: groups[0,1]={self.scheduler.base_lrs[0]:.2e}"
                )
        
        # ===== STEP 5: Critical note on optimizer state initialization =====
        # AdamW maintains state (m_t, v_t) keyed by param id.
        # Newly added params have NO state yet.
        # On the next optimizer.step(), they will be initialized:
        #   m_t = 0 (first moment)
        #   v_t = 0 (second moment)
        # This is the CORRECT standard behavior â€” we do NOT manually initialize their state.
        # DO NOT copy state from other params â€” that would corrupt the optimization.
        
        # ===== STEP 6: Record phase transition metadata =====
        self.phase2_start_step = self.global_step
        self.phase2_warmup_steps = self.config["training"].get("warmup_steps", 800)
        
        self.logger.info("=" * 70)
        self.logger.info(f"Phase 2 Started: Encoder Fine-tuning Initialized")
        self.logger.info(f"  Text encoder params: {len(text_unfrozen_params)} ({n_text:,})")
        self.logger.info(f"  Image encoder params: {len(image_unfrozen_params)} ({n_image:,})")
        self.logger.info(f"  Encoder LR: {cfg_training.get('lr_encoders', 1.0e-5):.2e}")
        self.logger.info(f"  Phase 2 warmup steps: {self.phase2_warmup_steps}")
        self.logger.info(f"  Start step: {self.phase2_start_step}")
        self.logger.info("=" * 70)


    def _scale_for_accumulation(self, loss: torch.Tensor) -> torch.Tensor:
        """Divide the loss by accumulation_steps so accumulated gradients average."""
        if self.accumulation_steps == 1:
            return loss
        return loss / self.accumulation_steps

    def train_epoch(self, epoch: int) -> dict[str, float]:
        """
        Run one training epoch.

        Args:
            epoch: Epoch number (0-indexed).

        Returns:
            Dictionary with mean loss values for the epoch.
        """
        self.model.train()
        
        # Reset diagnostic flag so we check the first batch of this epoch
        if hasattr(self.model, "module"):
            # DataParallel case
            self.model.module._first_batch_checked = False
        else:
            # Single GPU case
            self.model._first_batch_checked = False
        
        total_loss = 0.0
        total_cls_loss = 0.0
        total_con_loss = 0.0
        total_aux_text_loss = 0.0
        total_aux_image_loss = 0.0
        total_aux_meta_loss = 0.0
        total_cosine_sim = 0.0
        total_temperature = 0.0
        total_model_loss = 0.0
        num_batches = 0
        # Logits seen during the epoch (dropout on, weights changing): the usual
        # running estimate of train AUC/F1, cheap because no extra pass is made.
        epoch_logits, epoch_labels = [], []
        contrastive_active = getattr(self.criterion, "_has_contrastive", False)
        n_dropped_total = 0
        n_samples_total = 0

        for batch_idx, batch in enumerate(self.train_loader):
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # === NEW: PROMPT 4 â€” Apply modality dropout ===
            # Trainer-level modality dropout removed (ISSUE-023 Option B).
            # Model-level ModalityDropout is the single active mechanism.
            valid_mask = batch.get("valid_mask")
            if valid_mask is not None:
                n_dropped_total += (~valid_mask).sum().item()
                n_samples_total += valid_mask.shape[0]

            # Forward pass with mixed precision
            if self.mixed_precision:
                with torch.amp.autocast('cuda'):
                    output = self.model(batch)
                    loss_dict = self.criterion(
                        logits=output["logits"],
                        labels=batch["label"].to(self.device),
                        text_emb=output.get("t_proj"),        # Can be None in unimodal modes
                        image_emb=output.get("i_proj"),        # Can be None in unimodal modes
                        valid_mask=(
                            output.get("image_valid")
                            if output.get("image_valid") is not None
                            else batch.get("valid_mask")
                        ),
                        is_multimodal=output.get("is_multimodal", False),  # Flag for ablation mode
                        output_dict=output,
                    )
                    loss = loss_dict["loss"]

                # Backward pass
                self.scaler.scale(self._scale_for_accumulation(loss)).backward()
            else:
                output = self.model(batch)
                loss_dict = self.criterion(
                    logits=output["logits"],
                    labels=batch["label"].to(self.device),
                    text_emb=output.get("t_proj"),        # Can be None in unimodal modes
                    image_emb=output.get("i_proj"),        # Can be None in unimodal modes
                    valid_mask=(
                        output.get("image_valid")
                        if output.get("image_valid") is not None
                        else batch.get("valid_mask")
                    ),
                    is_multimodal=output.get("is_multimodal", False),  # Flag for ablation mode
                    output_dict=output,
                )
                loss = loss_dict["loss"]
                self._scale_for_accumulation(loss).backward()

            # Diagnostic logging: embedding norm and similarity (only for multimodal mode)
            output_is_multimodal = output.get("is_multimodal", False)

            if output_is_multimodal and (epoch <= 5 or epoch % 5 == 0):
                with torch.no_grad():
                    t = output["t_proj"].float()
                    i = output["i_proj"].float()
                    t_n = torch.nn.functional.normalize(t, dim=-1, eps=1e-8)
                    i_n = torch.nn.functional.normalize(i, dim=-1, eps=1e-8)
                    cos_sim = (t_n * i_n).sum(dim=-1)
                    diag_msg = (
                        f"[Diag] t_proj norm: {t.norm(dim=-1).mean():.4f} | "
                        f"i_proj norm: {i.norm(dim=-1).mean():.4f} | "
                        f"cos_sim: mean={cos_sim.mean():.4f} std={cos_sim.std():.4f} | "
                        f"t_proj std: {t.std():.6f} | i_proj std: {i.std():.6f}"
                    )
                    if contrastive_active and loss_dict.get("temperature") is not None:
                        diag_msg += f" | tau={loss_dict['temperature'].item():.4f}"
                    self.logger.info(diag_msg)

            is_update_step = (
                (batch_idx + 1) % self.accumulation_steps == 0
                or (batch_idx + 1) == len(self.train_loader)
            )
            if is_update_step:
                if self.mixed_precision:
                    self.scaler.unscale_(self.optimizer)

                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config["training"].get("gradient_clip", 1.0),
                )

                # Optimizer step
                if self.mixed_precision:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()

                self.optimizer.zero_grad()
                self.scheduler.step()
                self.global_step += 1

            # Accumulate losses
            total_loss += loss.item()
            total_cls_loss += loss_dict["cls_loss"].item()
            if contrastive_active and output_is_multimodal and loss_dict["con_loss"] is not None:
                total_con_loss += loss_dict["con_loss"].item()
            total_aux_text_loss += loss_dict.get("aux_text", torch.tensor(0.0)).item()
            total_aux_image_loss += loss_dict.get("aux_image", torch.tensor(0.0)).item()
            total_aux_meta_loss += loss_dict.get("aux_meta", torch.tensor(0.0)).item()
            if contrastive_active and output_is_multimodal and loss_dict.get("temperature") is not None:
                total_temperature += loss_dict.get("temperature", torch.tensor(0.0)).item()
            if loss_dict.get("model_loss") is not None:
                total_model_loss += loss_dict["model_loss"].item()
            epoch_logits.append(output["logits"].detach().float().view(-1).cpu())
            epoch_labels.append(batch["label"].detach().float().view(-1).cpu())
            num_batches += 1

            if (batch_idx + 1) % max(1, len(self.train_loader) // 5) == 0:
                log_msg = f"[Epoch {epoch+1}] Batch {batch_idx+1}/{len(self.train_loader)} | Loss: {total_loss/num_batches:.6f}"
                if contrastive_active and output_is_multimodal and num_batches > 0:
                    avg_temp = total_temperature / num_batches
                    log_msg += f" | tau={avg_temp:.4f}"
                if getattr(self.loss_fn, "aux_lambda", 0.0) > 0:
                    aux_parts = []
                    aux_t = loss_dict.get("aux_text", torch.tensor(0.0)).item()
                    aux_i = loss_dict.get("aux_image", torch.tensor(0.0)).item()
                    aux_m = loss_dict.get("aux_meta", torch.tensor(0.0)).item()
                    if aux_t > 0:
                        aux_parts.append(f"T={aux_t:.3f}")
                    if aux_i > 0:
                        aux_parts.append(f"I={aux_i:.3f}")
                    if aux_m > 0:
                        aux_parts.append(f"M={aux_m:.3f}")
                    if aux_parts:
                        log_msg += f" | aux=[{', '.join(aux_parts)}]"
                self.logger.info(log_msg)

        mean_loss = total_loss / num_batches
        mean_cls_loss = total_cls_loss / num_batches
        mean_con_loss = total_con_loss / num_batches if num_batches > 0 else 0.0
        mean_aux_text_loss = total_aux_text_loss / num_batches if num_batches > 0 else 0.0
        mean_aux_image_loss = total_aux_image_loss / num_batches if num_batches > 0 else 0.0
        mean_aux_meta_loss = total_aux_meta_loss / num_batches if num_batches > 0 else 0.0
        mean_cosine_sim = total_cosine_sim / num_batches
        mean_temperature = total_temperature / num_batches if num_batches > 0 else 0.0

        if n_samples_total > 0:
            actual_drop_rate = n_dropped_total / n_samples_total
            self.logger.info(
                f"[Epoch {epoch+1}] Modality dropout: configured={self.modality_dropout:.2f}, "
                f"actual={actual_drop_rate:.3f} "
                f"({n_dropped_total}/{n_samples_total} samples)"
            )

        # Conditional logging: only log multimodal metrics if in multimodal mode
        # Determine mode from first batch's output (all batches use same mode)
        is_multimodal_mode = self.model.ablation_mode in {
            "full", "full_no_contrastive", "full_no_modality_dropout",
            "full_no_dropout", "full_no_metadata_in_fusion",
            "full_no_attention", "full_no_gating",
        }
        
        if is_multimodal_mode and contrastive_active:
            log_msg = (
                f"[Epoch {epoch+1}] Train Loss: {mean_loss:.6f} "
                f"(cls={mean_cls_loss:.6f}, con={mean_con_loss:.6f}) | "
                f"Mean intra-batch cosine sim: {mean_cosine_sim:.4f} | "
                f"final tau={mean_temperature:.4f}"
            )
            if getattr(self.loss_fn, "aux_lambda", 0.0) > 0:
                log_msg += (
                    f" | aux=[T={mean_aux_text_loss:.3f}, "
                    f"I={mean_aux_image_loss:.3f}, M={mean_aux_meta_loss:.3f}]"
                )
            self.logger.info(log_msg)
        elif is_multimodal_mode:
            log_msg = (
                f"[Epoch {epoch+1}] Train Loss: {mean_loss:.6f} "
                f"(cls={mean_cls_loss:.6f}) | "
                f"Mean intra-batch cosine sim: {mean_cosine_sim:.4f}"
            )
            if getattr(self.loss_fn, "aux_lambda", 0.0) > 0:
                log_msg += (
                    f" | aux=[T={mean_aux_text_loss:.3f}, "
                    f"I={mean_aux_image_loss:.3f}, M={mean_aux_meta_loss:.3f}]"
                )
            self.logger.info(log_msg)
        else:
            self.logger.info(
                f"[Epoch {epoch+1}] Train Loss (Unimodal): {mean_loss:.6f} "
                f"(cls={mean_cls_loss:.6f})"
        )

        train_metrics = {
            "loss": mean_loss,
            "cls_loss": mean_cls_loss,
            "con_loss": mean_con_loss,
            "aux_text": mean_aux_text_loss,
            "aux_image": mean_aux_image_loss,
            "aux_meta": mean_aux_meta_loss,
            "model_loss": total_model_loss / num_batches if num_batches > 0 else 0.0,
            "temperature": mean_temperature,
        }
        labels_np = torch.cat(epoch_labels).numpy()
        proba_np = torch.sigmoid(torch.cat(epoch_logits)).numpy()
        if len(np.unique(labels_np)) == 2:
            at_05 = compute_all_metrics(labels_np, proba_np, threshold=0.5)
            train_metrics.update(auc_roc=at_05["auc_roc"], f1_macro_at_05=at_05["f1_macro"],
                                 accuracy_at_05=at_05["accuracy"])
        return train_metrics

    def evaluate(self, loader: DataLoader, split: str = "val") -> dict[str, float]:
        """
        Run inference on a dataset and compute metrics.

        Args:
            loader: DataLoader for evaluation.
            split: Split name ("val" or "test") for logging.

        Returns:
            Dictionary with all metrics from compute_all_metrics, plus per-class metrics.
        """
        self.model.eval()
        all_logits = []
        all_labels = []
        all_ids = []
        total_loss, n_seen = 0.0, 0

        with torch.no_grad():
            for batch in loader:
                # Move batch to device
                batch = self._move_batch_to_device(batch)

                outputs = self.model(batch)
                logits = outputs["logits"].squeeze(-1)  # (B, 1) -> (B,)
                labels = batch["label"]
                # Same objective as training (sample-weighted mean over the split).
                loss = self.criterion(
                    logits=outputs["logits"],
                    labels=labels,
                    text_emb=outputs.get("t_proj"),
                    image_emb=outputs.get("i_proj"),
                    valid_mask=(
                        outputs.get("image_valid")
                        if outputs.get("image_valid") is not None
                        else batch.get("valid_mask")
                    ),
                    is_multimodal=outputs.get("is_multimodal", False),
                    output_dict=outputs,
                )["loss"]
                total_loss += loss.item() * labels.shape[0]
                n_seen += labels.shape[0]

                all_logits.append(logits.float().cpu().numpy().reshape(-1))
                all_labels.append(labels.cpu().numpy().reshape(-1))
                all_ids.extend(batch.get("sample_id") or [None] * labels.shape[0])

        # Concatenate all batches
        logits_np = np.concatenate(all_logits, axis=0)
        labels_np = np.concatenate(all_labels, axis=0)

        # Convert logits to probabilities via sigmoid
        proba_np = 1.0 / (1.0 + np.exp(-logits_np))
        proba_stats = {
            "proba_min": float(proba_np.min()),
            "proba_mean": float(proba_np.mean()),
            "proba_max": float(proba_np.max()),
            "proba_std": float(proba_np.std()),
            "logit_mean": float(logits_np.mean()),
            "logit_std": float(logits_np.std()),
        }

        # Compute threshold-independent and threshold-tuned metrics.
        metrics_at_05 = compute_all_metrics(labels_np, proba_np, threshold=0.5)
        if split == "test" and hasattr(self, "_val_best_threshold"):
            best_threshold = self._val_best_threshold
            self.logger.info(
                f"[TEST] Using validation-tuned threshold: {best_threshold:.3f}"
            )
        elif split == "test":
            best_threshold = 0.5
            self.logger.warning(
                "[TEST] No validation-tuned threshold recorded; using 0.500 "
                "to avoid tuning on test data."
            )
        else:
            best_threshold = find_best_threshold(labels_np, proba_np, metric="f1_macro")
            if split == "val":
                self._val_best_threshold = best_threshold

        metrics = compute_all_metrics(labels_np, proba_np, threshold=best_threshold)
        metrics["f1_macro_at_05"] = metrics_at_05["f1_macro"]
        metrics["accuracy_at_05"] = metrics_at_05["accuracy"]
        metrics["best_threshold"] = best_threshold
        
        # Add per-class metrics at the tuned threshold.
        per_class_metrics = self._compute_per_class_metrics(
            labels_np, proba_np, threshold=best_threshold
        )
        metrics.update(per_class_metrics)
        metrics["pos_rate"] = float((proba_np >= best_threshold).mean())
        metrics["pos_rate_at_05"] = float((proba_np >= 0.5).mean())
        metrics["loss"] = total_loss / max(n_seen, 1)
        metrics.update(proba_stats)
        self.last_predictions = {"split": split, "sample_id": all_ids, "label": labels_np, "proba": proba_np}

        self.logger.info(
            f"[{split.upper()}] Accuracy: {metrics['accuracy']:.4f} | "
            f"F1-Macro: {metrics['f1_macro']:.4f} (tuned threshold={best_threshold:.2f}) | "
            f"F1@0.5: {metrics['f1_macro_at_05']:.4f} | "
            f"ROC-AUC: {metrics['auc_roc']:.4f} | "
            f"Recall_Pos: {metrics.get('recall_pos', 0):.4f} | "
            f"Recall_Neg: {metrics.get('recall_neg', 0):.4f} | "
            f"Miss_Rate: {metrics.get('miss_rate', 0):.4f} | "
            f"Proba: min/mean/max/std="
            f"{proba_stats['proba_min']:.4f}/"
            f"{proba_stats['proba_mean']:.4f}/"
            f"{proba_stats['proba_max']:.4f}/"
            f"{proba_stats['proba_std']:.4f} | "
            f"PosRate@0.5={metrics['pos_rate_at_05']:.3f}"
        )

        return metrics

    def _compute_per_class_metrics(
        self,
        labels: np.ndarray,
        proba: np.ndarray,
        threshold: float = 0.5,
    ) -> dict[str, float]:
        """
        Compute per-class metrics: precision, recall, F1, miss_rate, false_alarm_rate.

        For binary classification:
        - Class 0 (Negative/TrueNegative): authentic/non-misinformation
        - Class 1 (Positive/Misinformation): the target of interest

        Metrics:
        - precision_pos: TP / (TP + FP) â€” how many predicted positives are correct
        - recall_pos: TP / (TP + FN) â€” how many true positives we catch
        - f1_pos: Harmonic mean of precision and recall for positive class
        - precision_neg: TN / (TN + FN) â€” how many predicted negatives are correct
        - recall_neg: TN / (TN + FP) â€” how many true negatives we correctly identify
        - f1_neg: Harmonic mean for negative class
        - miss_rate: FN / (TP + FN) â€” rate of missed positives (operationally critical)
        - false_alarm_rate: FP / (TN + FP) â€” rate of false positives
        - confusion_matrix: [TN, FP; FN, TP]

        Args:
            labels: Binary labels [0, 1], shape (N,)
            proba: Predicted probabilities in [0, 1], shape (N,)
            threshold: Classification threshold (default: 0.5)

        Returns:
            Dictionary with keys: recall_pos, recall_neg, precision_pos, precision_neg,
            f1_pos, f1_neg, miss_rate, false_alarm_rate, confusion_matrix
        """
        preds = (proba >= threshold).astype(int)
        
        # Compute confusion matrix components
        tp = np.sum((preds == 1) & (labels == 1))
        tn = np.sum((preds == 0) & (labels == 0))
        fp = np.sum((preds == 1) & (labels == 0))
        fn = np.sum((preds == 0) & (labels == 1))
        
        # Per-class metrics
        precision_pos = tp / (tp + fp + 1e-8)
        recall_pos = tp / (tp + fn + 1e-8)
        f1_pos = 2 * (precision_pos * recall_pos) / (precision_pos + recall_pos + 1e-8)
        
        precision_neg = tn / (tn + fn + 1e-8)
        recall_neg = tn / (tn + fp + 1e-8)
        f1_neg = 2 * (precision_neg * recall_neg) / (precision_neg + recall_neg + 1e-8)
        
        # Operational metrics
        miss_rate = fn / (tp + fn + 1e-8)  # Rate of missed positives
        false_alarm_rate = fp / (tn + fp + 1e-8)  # Rate of false positives
        
        return {
            "recall_pos": float(recall_pos),
            "recall_neg": float(recall_neg),
            "precision_pos": float(precision_pos),
            "precision_neg": float(precision_neg),
            "f1_pos": float(f1_pos),
            "f1_neg": float(f1_neg),
            "miss_rate": float(miss_rate),
            "false_alarm_rate": float(false_alarm_rate),
            "confusion_matrix": {
                "tn": int(tn),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
            },
        }

    def train(self) -> None:
        """
        Main training loop with two-phase protocol.

        Phase 1: Encoders frozen, train fusion + classification head
        Phase 2: Unfrozen top-k encoder blocks, train all with differential learning rates
        """
        num_epochs = self.config["training"]["max_epochs"]
        freeze_epochs = self.config["training"]["freeze_encoder_epochs"]
        early_stop_metric_key = self.config["training"].get("early_stopping_metric", "f1_macro")
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best_path = self.checkpoint_dir / "best.pt"
        if self.start_epoch >= num_epochs or self.early_stopping.should_stop:
            self.logger.info("Resumed run had already finished training; skipping to evaluation")

        for epoch in range(self.start_epoch, num_epochs):
            if self.early_stopping.should_stop:
                break
            epoch_start = time.time()
            # === Phase 2 Transition ===
            if epoch == freeze_epochs and not self.phase_2_started:
                self._transition_to_phase2()
                self.phase_2_started = True

            # --- Log Parameter Group Learning Rates ---
            self.logger.info(f"[Epoch {epoch+1}/{num_epochs}] Learning Rates:")
            for i, pg in enumerate(self.optimizer.param_groups):
                pg_name = pg.get("name", f"group_{i}")
                pg_lr = pg["lr"]
                pg_params = sum(p.numel() for p in pg["params"])
                self.logger.info(
                    f"  {pg_name}: lr={pg_lr:.2e} | params={pg_params:,}"
                )

            # --- Train Epoch ---
            self.logger.info(
                f"[Epoch {epoch+1}/{num_epochs}] "
                f"Phase {'2' if epoch >= freeze_epochs else '1'}"
            )
            train_metrics = self.train_epoch(epoch)

            # --- Validate ---
            val_metrics = self.evaluate(self.val_loader, split="val")

            # --- Attention Diagnostics ---
            self._log_attention_diagnostics(epoch)

            # --- Early Stopping Check ---
            current_metric = val_metrics[early_stop_metric_key]
            should_stop = self.early_stopping(current_metric, epoch)

            # --- Best checkpoint: weights only, overwritten on improvement ---
            is_best = current_metric > self.best_metric
            if is_best:
                self.best_metric = current_metric
                self.best_checkpoint_path = best_path
                self.best_epoch = epoch
                save_weights(self.model, epoch, current_metric, best_path)
                self.logger.info(
                    f"New best {early_stop_metric_key}: {self.best_metric:.4f} "
                    f"(epoch {epoch+1}) -> {best_path}"
                )

            # --- History row ---
            self._append_history(epoch, epoch >= freeze_epochs, train_metrics, val_metrics, is_best,
                                 time.time() - epoch_start)

            # --- Last checkpoint: full training state, for resuming ---
            if self.save_last:
                self._save_training_state(epoch)

            # --- Early Stopping ---
            if should_stop:
                self.logger.warning(f"Early stopping triggered at epoch {epoch+1}")
                break

        # === Load Best Checkpoint ===
        self.logger.info("=" * 70)
        self.logger.info("Loading best checkpoint for final evaluation")
        self.logger.info("=" * 70)

        if self.best_checkpoint_path is None:
            raise RuntimeError(
                "No best checkpoint was recorded during training. "
                "Check that early_stopping_metric key matches a key in val_metrics."
            )

        load_checkpoint(self.best_checkpoint_path, self.model)
        self.logger.info(
            f"Loaded best checkpoint {self.best_checkpoint_path} "
            f"(val {early_stop_metric_key}={self.best_metric:.4f}, epoch {self.best_epoch + 1})"
        )
        self.logger.info("Training complete!")
        self.logger.info("=" * 70)

    # ------------------------------------------------------------------
    # History and resumable state
    # ------------------------------------------------------------------
    def _append_history(self, epoch, phase2, train_metrics, val_metrics, is_best, seconds) -> None:
        if self.run is None:
            return
        row = {"epoch": epoch + 1, "phase": 2 if phase2 else 1, "is_best": bool(is_best),
               "seconds": round(seconds, 1)}
        for pg in self.optimizer.param_groups:
            if pg["params"]:
                row[f"lr_{pg.get('name', 'group')}"] = pg["lr"]
        # Loss components only when they are part of the objective (no all-zero columns).
        keys = ["loss", "cls_loss"]
        if getattr(self.criterion, "_has_contrastive", False):
            keys += ["con_loss", "temperature"]
        if getattr(self.loss_fn, "aux_lambda", 0.0) > 0:
            keys += ["aux_text", "aux_image", "aux_meta"]
        if train_metrics.get("model_loss"):
            keys.append("model_loss")
        for k in keys + ["auc_roc", "f1_macro_at_05", "accuracy_at_05"]:
            if k in train_metrics:
                row[f"train_{k}"] = train_metrics[k]
        for k in ("loss", "auc_roc", "auc_pr", "f1_macro", "f1_binary", "accuracy", "precision", "recall",
                  "best_threshold", "f1_macro_at_05", "accuracy_at_05", "pos_rate"):
            if k in val_metrics:
                row[f"val_{k}"] = val_metrics[k]
        self.run.append_history(row)

    def _save_training_state(self, epoch: int) -> None:
        """Everything needed to continue after an interruption (overwritten every epoch)."""
        state = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict() if self.scaler is not None else None,
            "early_stopping": dict(vars(self.early_stopping)),
            "best_metric": self.best_metric,
            "best_epoch": self.best_epoch,
            "has_best": self.best_checkpoint_path is not None,
            "phase_2_started": self.phase_2_started,
            "global_step": self.global_step,
            "phase2_start_step": self.phase2_start_step,
            "phase2_warmup_steps": self.phase2_warmup_steps,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        path = self.checkpoint_dir / "last.pt"
        tmp = path.with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(path)  # never leave a half-written last.pt

    def resume_from(self, path: str | Path) -> None:
        """Restore a state written by ``_save_training_state``; training continues at the next epoch."""
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        if state["phase_2_started"]:
            # Recreate the Phase 2 parameter groups before loading the optimizer state.
            self._transition_to_phase2()
            self.phase_2_started = True
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        if self.scaler is not None and state.get("scaler_state_dict"):
            self.scaler.load_state_dict(state["scaler_state_dict"])
        vars(self.early_stopping).update(state["early_stopping"])
        self.best_metric = state["best_metric"]
        self.best_epoch = state["best_epoch"]
        self.best_checkpoint_path = (self.checkpoint_dir / "best.pt") if state["has_best"] else None
        self.global_step = state["global_step"]
        self.phase2_start_step = state["phase2_start_step"]
        self.phase2_warmup_steps = state["phase2_warmup_steps"]
        rng = state["rng"]
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"].cpu())
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        self.start_epoch = state["epoch"] + 1
        self.logger.info(f"Resumed from {path}: continuing at epoch {self.start_epoch + 1}")

    def _move_batch_to_device(self, batch: dict) -> dict:
        """
        Move batch tensors to device, handling mixed types (tensors, lists, etc.).

        Args:
            batch: Batch dictionary.

        Returns:
            Batch dictionary with all tensors moved to device.
        """
        result = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                result[k] = v.to(self.device)
            elif isinstance(v, list):
                # Handle lists (e.g., missing_image flags, sample_ids)
                result[k] = v
            else:
                result[k] = v
        return result


def train():
    """
    Main entry point for training.

    Parses command-line arguments, loads configuration, initializes all components,
    and runs the training loop.
    """
    parser = argparse.ArgumentParser(
        description="Train multimodal misinformation detector"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to config file (YAML or JSON)",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    with open(config_path) as f:
        if config_path.suffix == ".json":
            config = json.load(f)
        else:
            config = yaml.safe_load(f)

    # Setup logging
    log_dir = Path(config["paths"]["log_dir"])
    log_dir.mkdir(parents=True, exist_ok=True)
    get_logger("root", log_file=str(log_dir / "training.log"))

    # Set seed
    set_seed(config["data"]["seed"])

    logger.info("=" * 70)
    logger.info("Starting Training")
    logger.info("=" * 70)
    logger.info(f"Config: {config_path}")

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")

    # NOTE: User must provide train_loader and val_loader
    # Example:
    # Datasets come from a project adapter; see mmd_core/pipeline.py
    # from mmd_core.data.collate import collate_fn
    # train_dataset, val_dataset, _ = create_datasets(...)
    # train_loader = DataLoader(train_dataset, batch_size=..., collate_fn=collate_fn, ...)
    # val_loader = DataLoader(val_dataset, batch_size=..., collate_fn=collate_fn, ...)
    train_loader = None  # TODO: Populate from config
    val_loader = None  # TODO: Populate from config

    if train_loader is None or val_loader is None:
        raise ValueError(
            "train_loader and val_loader must be provided. "
            "See comments in train() for instructions."
        )

    # Build model
    from mmd_core.models.full_model import MultimodalMisinfoDetector

    model = MultimodalMisinfoDetector(
        text_model_name=config["encoders"]["text_encoder"],
        image_model_name=config["encoders"]["image_encoder"],
        feat_dim=config["model"]["feat_dim"],
        num_heads=config["model"]["num_heads"],
        attn_dropout=config["model"].get("attn_dropout", 0.1),
        modality_dropout=config["model"].get("modality_dropout", 0.15),
        head_dropout=config["model"].get("head_dropout", 0.3),
        device=device,
    )
    logger.info(f"Model built: {model.__class__.__name__}")

    # Log model summary
    from mmd_core.models.full_model import model_summary
    logger.info("Model Summary:")
    model_summary(model)

    # Build loss function
    # NOTE: class_weights should be computed from training data
    # Example: from mmd_core.pipeline import compute_pos_weight
    # class_weights = compute_class_weights(train_df)
    class_weights = torch.tensor([1.0, 1.0], device=device)  # Default equal weights
    loss_fn = CombinedLoss(
        class_weights=class_weights,
        contrastive_lambda=config["loss"]["contrastive_lambda"],
        contrastive_temperature_init=config["loss"].get("contrastive_temperature_init", 0.07),
        label_smoothing=config["loss"].get("label_smoothing", 0.0),
        aux_lambda=config["loss"].get("aux_lambda", 0.1),
    )
    logger.info("Loss function initialized")

    # Initialize trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        loss_fn=loss_fn,
        config=config,
        device=device,
        logger_obj=logger,
    )

    # Start training
    trainer.train()

    logger.info("=" * 70)
    logger.info("All training complete!")
    logger.info("=" * 70)


if __name__ == "__main__":
    train()
