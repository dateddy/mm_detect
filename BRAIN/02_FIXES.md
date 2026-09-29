# 02 Â· FIXES â€” Applied Changes Log

> Chronological record of every change applied during audit recovery.
> Every entry must list risks accepted BEFORE the fix was made.
> This is the audit trail that prevents repeat of "agent fixes without risk control."

---

## Discipline

Before logging a fix here, the corresponding ISSUE must have:
1. Risks identified in OPEN_ISSUES.md
2. Explicit risk acceptance noted below
3. Reproducer command (so the fix can be verified)

---

## Fix Entries (newest at top)

### FIX-SESSION_09 · ISSUE-018 forward-branch bugs: contrastive routing + m_proj double-count · 2026-07-03

- **Resolves**: ISSUE-018 (escalated severity: two runtime bugs found during forward-branch audit)
- **Component**: model / ablation
- **Files changed**:
  - `src/models/full_model.py` (lines ~344-349, ~383-384)

- **Change summary**:
  Two bugs in `MultimodalMisinfoDetector.forward()` affecting ablation-mode correctness.
  Bug A: `full_no_modality_dropout` set all validity masks to `None`, silently routing the
  contrastive loss into the "skip" branch — same behaviour as total image dropout, opposite of intent.
  Bug B: `full_no_gating` simple-sum fusion added `m_proj` in both lines of a two-line expression,
  double-weighting metadata relative to text and image residuals.

- **Diff snippet** (key changes only):
  ```python
  # Bug A — src/models/full_model.py:344-350
  # BEFORE
  if self.ablation_mode == "full_no_modality_dropout":
      t_valid = i_valid = m_valid = None

  # AFTER
  if self.ablation_mode == "full_no_modality_dropout":
      # No dropout -> all samples valid; contrastive loss must still run (ISSUE-018).
      t_valid = torch.ones(t_proj.shape[0], dtype=torch.bool, device=t_proj.device)
      i_valid = torch.ones(t_proj.shape[0], dtype=torch.bool, device=t_proj.device)
      m_valid = torch.ones(t_proj.shape[0], dtype=torch.bool, device=t_proj.device)

  # Bug B — src/models/full_model.py:386-389
  # BEFORE
  if self.ablation_mode == "full_no_gating":
      fused = t_prime + i_prime + m_proj
      fused = self.fusion_layer_norm(fused + t_proj + i_proj + m_proj)  # m_proj x2

  # AFTER
  if self.ablation_mode == "full_no_gating":
      # Each modality once (ISSUE-018: m_proj was double-counted).
      fused = self.fusion_layer_norm(t_prime + i_prime + t_proj + i_proj + m_proj)
  ```

- **Risks accepted**:
  - **ABLATION VALIDITY (accept)**: `full_no_modality_dropout` ablation results will change on
    next run — contrastive loss now active. Previous runs (if any) reflect wrong behaviour; they
    are already invalid per ISSUE-025 archival. No new risk introduced.
  - **ABLATION VALIDITY (accept)**: `full_no_gating` fusion result will change — `m_proj`
    no longer double-counted. Fair comparison against full model now possible.
  - **NO IMPACT on `full` mode**: both bugs are gated on specific ablation modes; main
    training path (`ablation_mode="full"`) is unaffected.

- **Verification**:
  ```bash
  # Static: confirm new lines present, old double-count absent
  rg -n "ISSUE-018|full_no_modality_dropout|full_no_gating" src/models/full_model.py
  # Syntax check
  python -m py_compile src/models/full_model.py
  ```
  Result: compile clean; `t_valid = torch.ones(...)` present ×3 in dropout block;
  single-line `fusion_layer_norm(t_prime + i_prime + t_proj + i_proj + m_proj)` confirmed;
  old two-line `fused = t_prime + i_prime + m_proj` absent.

- **Side effects observed**: None — both fixes are ablation-mode-gated; `full` forward path unchanged.

- **Rollback plan**:
  - Revert the two edits in `src/models/full_model.py` (git revert or manual restore).

---

### FIX-SESSION_08 · Resolve broken merge 5359227 toward HEAD · 2026-07-02

- **Resolves**: ISSUE-027, ISSUE-028, ISSUE-029, ISSUE-030, ISSUE-031
- **Component**: merge conflict resolution (ablation runner + fusion + trainer) + loss config + repo hygiene
- **Root cause**: merge commit `5359227` was committed with unresolved conflict markers
  (`<<<<<<< / ======= / >>>>>>>`) in 3 files; the working tree was a half-finished, broken
  hand-resolution (duplicate `config=`, deleted `evaluate()`, dropped `output_dict`).

- **Files changed**:
  - `scripts/run_ablations.py` — resolved toward HEAD (config= once; `trainer.evaluate(..., split="test")` restored; `pin_memory` kept)
  - `src/models/cross_attention.py` — kept HEAD superset (`text_gate_logits/image_gate_logits`, `text_norm/image_norm`, `_initialize_attention_output`, `get_gate_stats`); ISSUE-020 trio preserved
  - `src/training/trainer.py` — kept HEAD side: `output_dict=output` in BOTH loss calls + `total_aux_*` accumulation
  - `configs/base.yaml` — `aux_lambda: 0.1 -> 0.0` (aux heads OFF by default; `output_dict` still passed for InfoNCE)
  - `outputs/ablations/`, `outputs/ablations_INVALID_prefixed_2026-04-18/` — restored from HEAD (`git checkout`), avoids re-opening ISSUE-025
  - `fix.py` — deleted (stray monkey-patch)
  - `.git/hooks/pre-commit` — new: `git diff --cached --check` blocks staged conflict markers

- **Decision**: resolve ALL conflicts **toward HEAD** (HEAD is a superset of the ISSUE-020
  stabilization trio and carries valid current Trainer/evaluate API). Method: regenerate each
  file from `git show HEAD:<file>` with a deterministic strip-toward-HEAD state machine (keep the
  section between `<<<<<<< HEAD` and `=======`, drop markers + audit side).

- **Known divergence (transparency)**: toward-HEAD reverts the run_ablations Trainer call cosmetics
  documented in FIX-SESSION_07 (`experiment_name=f"ablation_{mode}"` -> `experiment_name=mode`, adds
  `logger_obj=logger`). Both forms match the current `Trainer.__init__` signature (verified
  `trainer.py:37-46`), so ISSUE-026's API correctness is NOT reopened — only checkpoint-dir naming differs.

- **Diff snippet** (key changes only):
  ```python
  # scripts/run_ablations.py — config= now appears ONCE, evaluate restored
  trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader,
                    loss_fn=loss_fn, config=config, device=device,
                    experiment_name=mode, logger_obj=logger)
  trainer.train()
  test_metrics = trainer.evaluate(test_loader, split="test")

  # src/training/trainer.py — both loss calls keep:
  loss_dict = self.criterion(..., is_multimodal=..., output_dict=output)

  # configs/base.yaml
  aux_lambda: 0.0   # was 0.1
  ```

- **Risks accepted**:
  - **REGRESSION (accept)**: toward-HEAD drops audit-side run_ablations cosmetics; verified both API
    forms valid → checkpoint dir named by `mode` not `ablation_{mode}`. Low impact.
  - **VALIDITY (accept)**: `aux_lambda=0` disables auxiliary heads by default; contrastive/InfoNCE
    path preserved via retained `output_dict`. Intended per decision.
  - **REPRODUCIBILITY (mitigate)**: conflict-marker recurrence blocked by new pre-commit hook.
  - **FIX-FORWARD ONLY**: main + audit/fix-session-07 already pushed → no rebase/amend/force-push.

- **Verification** (gate — BOTH required, passed):
  - a) `python -m py_compile` on all 3 files → clean; `grep '^(<<<<<<<|=======|>>>>>>>)'` → none.
  - b) runtime smoke (`smoke_fix_session_08.py`, synthetic 1-batch CPU, offline encoders):
    - forward loss finite (`0.8607`); `t_proj(4,256)` + `i_proj(4,256)` present; `is_multimodal=True`
    - `aux_total == 0.0` at `aux_lambda=0` (path exists, disabled — not None)
    - `Trainer.evaluate(loader, split="test")` returns full metrics dict (`f1_macro`, `accuracy`, `auc_roc`, ...)

- **Commits**:
  - (this session) `fix(FIX_SESSION_08): resolve broken merge 5359227 toward HEAD ...`

- **Rollback plan**:
  - `git revert <FIX_SESSION_08 commit>`  (fix-forward; do NOT rewrite pushed history)

### FIX-SESSION_07 · ISSUE-025 archive + ISSUE-026 API repair · 2026-05-20

- **Resolves**: ISSUE-025, ISSUE-026
- **Component**: ablation artifacts + ablation runner
- **Files changed**:
  - `outputs/ablations_INVALID_prefixed_2026-04-18/` (archived legacy outputs + invalidity README)
  - `outputs/ablations/` (clean post-fix structure + `.gitkeep` + README)
  - `scripts/run_ablations.py` (Trainer/evaluate/config API drift fixes)

- **Change summary**:
  Part A archived all pre-fix modality ablation artifacts (dated 2026-04-18) and rebuilt an empty ablation output tree for post-retrain regeneration.  
  Part B updated `run_ablations.py` to match the current training interfaces (Trainer constructor, evaluate signature, and train-return behavior) plus aligned dataset/config call arguments.

- **Diff snippet** (key changes only):
  ```python
  # scripts/run_ablations.py
  # OLD
  trainer = Trainer(model, config, train_loader, val_loader, device=device)
  test_metrics = trainer.evaluate(test_loader, split="test", load_best=True)
  train_metrics = trainer.train()

  # NEW
  trainer = Trainer(config=config, model=model, train_loader=train_loader, val_loader=val_loader,
                    loss_fn=loss_fn, device=device, experiment_name=f"ablation_{mode}")
  trainer.train()
  test_metrics = trainer.evaluate(test_loader, split="test")
  ```
  ```text
  outputs/ablations/* (2026-04-18 artifacts) -> outputs/ablations_INVALID_prefixed_2026-04-18/
  outputs/ablations/ recreated as clean, empty structure for post-retrain runs.
  ```

- **Risks accepted**:
  - Archived artifact paths changed; any external references to old `outputs/ablations/*` files must be updated.
  - Live ablation training execution still deferred; this session validates API compatibility and structure only.

- **Verification**:
  - Archive checks:
    - `README_INVALID.md` present in archived path
    - clean `outputs/ablations/README.md` present
    - stale result file count in new tree = `0`
  - Runner checks:
    - `python -m py_compile scripts/run_ablations.py` passes
    - AST parse/import trace passes
    - `python scripts/run_ablations.py --help` passes

- **Commits**:
  - `ed8620a` — `audit(ISSUE-025): archive pre-fix ablation outputs, create clean structure`
  - `e457296` — `fix(ISSUE-026): update run_ablations.py API to match current interfaces`

- **Rollback plan**:
  - `git revert e457296`
  - `git revert ed8620a`

### FIX-SESSION_06 · ISSUE-023 Option B + lr_encoders adjustment · 2026-05-20

- **Resolves**: ISSUE-023
- **Defers**: ISSUE-022 (documented only, no scheduler code change)
- **Component**: training + config
- **Files changed**:
  - `src/training/trainer.py` (remove trainer-level dropout call site in `train_epoch`)
  - `configs/base.yaml` (set `lr_encoders: 2.0e-6` + ISSUE-022 documentation note)

- **Change summary**:
  Removed trainer-level modality dropout execution so model-level `ModalityDropout` is the sole active dropout path. This eliminates accidental text dropout in training and removes dropout compounding. Also adjusted Phase 2 encoder LR conservatively to `2.0e-6` and documented missing standalone Phase 2 warmup behavior.

- **Diff snippet** (key changes only):
  ```python
  # src/training/trainer.py (train loop)
  # Removed:
  batch = self.apply_modality_dropout(batch)
  # Kept:
  # model.forward() still applies model-level self.modality_dropout(i_proj, m_proj)
  ```
  ```yaml
  # configs/base.yaml
  lr_encoders: 2.0e-6
  # NOTE (ISSUE-022...): separate Phase 2 warmup not implemented in active LR behavior
  ```

- **Risks accepted**:
  - Trainer-level raw augmentation is removed; regularization now relies on model-level dropout only.
  - Lower `lr_encoders` may slow Phase 2 adaptation, accepted as a stability tradeoff while Phase 2 warmup is deferred.

- **Verification**:
  - `rg -n "apply_modality_dropout\\(" src/training/trainer.py src -g "*.py"` -> definition only, no call sites
  - AST static check confirms zero `self.apply_modality_dropout(...)` call nodes
  - `python -c "import yaml; ..."` confirms `lr_encoders in config: 2e-06` and in safe range
  - `python -c "from src.training import trainer; from src.models.full_model import MultimodalMisinfoDetector"` imports OK

- **Commits**:
  - `d8a6ad4` — `fix(ISSUE-023 B): remove trainer-level apply_modality_dropout call from train loop`
  - `0cea923` — `config(lr_encoders): adjust Phase 2 encoder LR to 2.0e-6`

- **Rollback plan**:
  - `git revert d8a6ad4`
  - `git revert 0cea923`

### FIX-SESSION_05 · ISSUE-021 Options B + D · 2026-05-19

- **Resolves**: ISSUE-021
- **Component**: losses + model/config
- **Files changed**:
  - `src/losses/contrastive.py` (Option B)
  - `src/models/full_model.py` (Option D, Case 2)
  - `configs/base.yaml` (Option D config keys)

- **Change summary**:
  Implemented a two-part mitigation for contrastive-mask leakage:
  1. Added joint norm-based validity masking in `InfoNCELoss.forward()` so zeroed text/image embeddings are excluded even if upstream mask is incomplete.
  2. Disabled text modality dropout specifically while preserving image/metadata dropout via split config keys.

- **Diff snippet** (key changes only):
  ```python
  # Option B: src/losses/contrastive.py
  _norm_mask = (text_emb.norm(dim=-1) > 1e-3) & (image_emb.norm(dim=-1) > 1e-3)
  valid_mask = valid_mask & _norm_mask if valid_mask is not None else _norm_mask

  # Option D: src/models/full_model.py + configs/base.yaml
  text_modality_dropout_p = cfg_training.get("text_modality_dropout_p", 0.0)
  image_modality_dropout_p = cfg_training.get("image_modality_dropout_p", modality_dropout_p)
  self.modality_dropout = ModalityDropout(p=image_modality_dropout_p)
  t_valid = torch.ones(t_proj.shape[0], dtype=torch.bool, device=t_proj.device)  # text dropout off
  (i_proj, m_proj), (i_valid, m_valid) = self.modality_dropout(i_proj, m_proj)
  ```

- **Risks accepted**:
  - Fewer valid contrastive pairs per batch when zeroed embeddings are excluded (intended).
  - Minor reduction in text-path regularization from disabling text dropout (accepted for stability).

- **Verification**:
  - Option B CPU synthetic forward: finite losses with zeroed text embeddings; no NaN.
  - Option D config check: `training.text_modality_dropout_p == 0.0`, `training.image_modality_dropout_p == 0.15`.
  - Combined check: InfoNCE remains finite with partial zeroed text embeddings.

- **Commits**:
  - `c944daa` — `fix(ISSUE-021 B): add norm-based joint valid_mask in InfoNCELoss`
  - `b0f7119` — `fix(ISSUE-021 D): disable text modality dropout`

- **Rollback plan**:
  - `git revert c944daa`
  - `git revert b0f7119`
  
### FIX-SESSION_04 Â· Restore fusion stabilization trio (ISSUE-020) Â· 2026-05-19

- **Resolves**: ISSUE-020
- **Component**: model / fusion
- **Files changed**:
  - `src/models/cross_attention.py`

- **Change summary**:
  Restored the missing fusion stabilization trio in active `DualCrossAttention`: strong per-arm residual with LayerNorm, per-dimension learnable gates initialized to `-2.0`, and output projection weight scaling (`Ã—0.1`) at init.

- **Diff snippet** (key change only):
  ```python
  # Added in __init__
  self.norm_text = nn.LayerNorm(embed_dim)
  self.norm_image = nn.LayerNorm(embed_dim)
  self.gate_text = nn.Parameter(torch.full((embed_dim,), -2.0))
  self.gate_image = nn.Parameter(torch.full((embed_dim,), -2.0))
  self.attn_text_to_image.out_proj.weight.data *= 0.1
  self.attn_image_to_text.out_proj.weight.data *= 0.1

  # Added in forward
  t_prime = self.norm_text(t_proj + torch.sigmoid(self.gate_text) * t_attn)
  i_prime = self.norm_image(i_proj + torch.sigmoid(self.gate_image) * i_attn)
  ```

- **Risks accepted**:
  - Fusion behavior and training dynamics will change on next retrain (intended and required for architecture parity with Drift Log claims).

- **Verification**:
  ```bash
  python verify_issue020.py
  ```
  Result: all 6 checks passed (shape invariance, gate init values, residual behavior, output-proj scaling, LayerNorm presence, import sanity).

- **Side effects observed**:
  - Added verification artifact `verify_issue020.py` in repo root (not part of model runtime path).

- **Rollback plan**:
  `git revert 9c27c8c`

### FIX-SESSION_02 Â· Phase 1 closeout (ISSUE-015 + ISSUE-012) Â· 2026-05-19

- **Resolves**: ISSUE-015, ISSUE-012
- **Component**: data + metadata-dim cascade
- **Files changed**:
  - `src/data/preprocessing.py`
  - `scripts/prepare_data.py`
  - `src/data/feature_engineering.py`
  - `configs/base.yaml`
  - `src/models/metadata_encoder.py`
  - `scripts/test_ablation_mode.py`
  - `scripts/test_metadata_scaling.py`

- **Change summary**:
  Fixed scaling pipeline by making canonical preprocessing writes preserve float precision, applying scaler to train/val/test, and saving scaler with pickle binary mode. Dropped `language_location_mismatch` from active metadata features and cascaded metadata dimensionality from 17 to 16.

- **Risks accepted**:
  - Existing 17-dim checkpoints are incompatible with new 16-dim metadata input.
  - Train/val/test split artifacts regenerated (new canonical outputs).

- **Verification**:
  - `python scripts/prepare_data.py --config configs/base.yaml`
  - Train scaling check: `ads_per_page median=0.000, IQR=1.000`
  - Config check: `metadata_input_dim=16`, `len(metadata_features)=16`
  - Scaler check: `pickle.load(data/processed/metadata_scaler.pkl)` succeeds, `feature_names_in_` length = 16
  - Forward check: `MetadataEncoder()(torch.randn(8,16))` â†’ `(8, 256)`

- **Side effects observed**:
  - Windows console logging shows UnicodeEncodeError for some symbol characters in log messages, but preprocessing run completed successfully.

- **Rollback plan**:
  - `git revert caf7a4b`
  - `git revert 13cb755`

### FIX-SESSION_01 Â· Phase 1 data layer remediation Â· 2026-05-18

- **Resolves**: ISSUE-009, ISSUE-013, ISSUE-014, ISSUE-016
- **Partially addresses**: ISSUE-012 (column fixed; still zero due to location format)
- **Verifies**: ISSUE-011
- **Component**: data
- **Files changed**:
  - `src/data/preprocessing.py`
  - `src/data/feature_engineering.py`

- **Change summary**:
  Enforced `id/page_id` dtype + dedup; added list-like text parsing; precomputed `url_count` before `clean_text`;
  corrected language column reference; added robust parsing for `publisher_platforms` list strings.

- **Diff snippet** (key changes only):
  ```python
  # dtype + dedup
  df_raw = pd.read_csv(raw_csv, dtype={"id": str, "page_id": str})
  df_raw = df_raw.drop_duplicates(subset="id", keep="first").reset_index(drop=True)

  # precompute url_count on raw text
  df_raw["url_count"] = compute_url_count(df_raw)

  # list-like parsing in clean_text
  items = ast.literal_eval(stripped)
  text = " ".join(str(x) for x in items)

  # language column fix
  langs = row["languages"]

  # FB_only_flag parsing
  platforms = ast.literal_eval(s)
  ```

- **Risks accepted**:
  - 6 duplicate ID rows dropped
  - Splits regen may change distribution
  - Text length distribution shifts
  - Pre-fix reported F1 invalidated

- **Verification**:
  Inline terminal assertions (FIX_SESSION_01 verification) â€” all passed.

- **Side effects observed**:
  `language_location_mismatch` still zero (likely target_locations format). Scaling still unscaled after regen (ISSUEâ€‘015 persists).

- **Rollback plan**:
  `git reset --hard 61a50dfb80dbc64c163f1e5fbb16f93cce2d3d62`

<!-- Template:

### FIX-NNN Â· [Short title] Â· YYYY-MM-DD

- **Resolves**: ISSUE-NNN
- **Component**: data / model / training / eval / ablation / repro
- **Files changed**:
  - `path/to/file.py` (lines XXâ€“YY)
  - `path/to/config.yaml`

- **Change summary**:
  1-3 sentences describing what was changed, in plain language.

- **Diff snippet** (key change only, not full diff):
  ```python
  # Before
  old_line_or_block

  # After
  new_line_or_block
  ```

- **Risks accepted**:
  - [List the risks from OPEN_ISSUES.md that were knowingly accepted]
  - [If a risk was mitigated, describe how]

- **Verification**:
  How you confirmed the fix works (test command, metric change, manual inspection).
  ```bash
  # verification command
  ```
  Result: [what was observed]

- **Side effects observed**:
  Anything that changed beyond intent (e.g., metrics dropped, training time changed).
  Leave blank if none.

- **Rollback plan**:
  How to undo if needed (git commit hash, or "revert FIX-NNN").

---
-->

_(empty â€” will be populated as fixes are applied)_

---

## Summary Table (auto-update after each fix)

| Fix # | Date | Component | Severity resolved | Risks accepted |
|---|---|---|---|---|
| FIX-SESSION_09 | 2026-07-03 | model / ablation (full_model forward) | MEDIUM | ablation results change on next run (pre-fix runs already invalid per ISSUE-025) |
| FIX-SESSION_08 | 2026-07-02 | merge conflict + runner + trainer + config | CRITICAL + HIGH | toward-HEAD cosmetic revert, aux_lambda=0 |
| FIX-SESSION_07 | 2026-05-20 | ablation artifacts + runner API | CRITICAL + HIGH | archive path migration, live ablation execution deferred |
| FIX-SESSION_05 | 2026-05-19 | losses + model/config | HIGH | fewer InfoNCE pairs, reduced text-dropout regularization |
| FIX-SESSION_04 | 2026-05-19 | model / fusion | HIGH | intended fusion-dynamics change on retrain |
| FIX-SESSION_02 | 2026-05-19 | data + config/model cascade | CRITICAL + HIGH | checkpoint incompatibility, splits regen |
| FIX-SESSION_01 | 2026-05-18 | data | HIGH | dup drop, split regen, text shift |
