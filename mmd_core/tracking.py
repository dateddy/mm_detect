"""One directory per training run, plus a project-wide index.

Layout (``runs_root`` is ``config["paths"]["runs_dir"]``)::

    runs/
    ├── index.csv                     one row per run (latest last)
    ├── _dry_run/...                  pipeline checks, same layout, never in the index
    └── <experiment>/s<seed>_<YYYYmmdd-HHMMSS>/
        ├── config.yaml               fully resolved config
        ├── meta.json                 git commit, data fingerprint, environment, timing, status
        ├── history.csv               one row per epoch (train + val)
        ├── predictions_val.csv       sample_id, label, proba of the best checkpoint
        ├── predictions_test.csv
        ├── metrics.json              final result (same keys run_experiment returns)
        ├── curves.png                quick look at history.csv
        ├── train.log
        └── checkpoints/best.pt       weights only; last.pt = full state for resuming

Readers for notebooks and comparison scripts: ``load_index``, ``latest_runs``,
``load_history``, ``load_predictions``, ``load_metrics``.
"""

import csv
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd
import yaml

INDEX_COLUMNS = [
    "run_id", "experiment", "seed", "mode", "status", "started_at", "duration_s",
    "best_epoch", "epochs_run",
    "val_auc_roc", "val_f1_macro",
    "test_accuracy", "test_precision", "test_recall", "test_f1_macro", "test_f1_binary",
    "test_auc_roc", "test_auc_pr", "threshold",
    "git_commit", "git_dirty", "path", "note",
]
REPO_ROOT = Path(__file__).resolve().parents[1]


# ============================================================================
# Writing
# ============================================================================

def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_state() -> dict:
    commit = _git("rev-parse", "HEAD")
    dirty = bool(_git("status", "--porcelain", "--untracked-files=no")) if commit else None
    return {"git_commit": commit or None, "git_dirty": dirty}


def file_fingerprint(paths: Iterable[str | Path]) -> dict:
    """md5 + size of each existing file (identifies the data a run saw)."""
    out = {}
    for p in paths:
        p = Path(p)
        if p.is_file():
            h = hashlib.md5()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            out[str(p)] = {"md5": h.hexdigest(), "bytes": p.stat().st_size}
    return out


def _environment(device: Optional[str]) -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "host": platform.node(),
           "device": device}
    try:
        import torch
        env["torch"] = torch.__version__
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    for mod in ("transformers", "timm", "sklearn"):
        try:
            env[mod] = __import__(mod).__version__
        except ImportError:
            pass
    return env


def _jsonable(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return str(obj)


class RunDir:
    """Paths and writers for one run directory."""

    def __init__(self, path: str | Path, runs_root: str | Path, experiment: str, seed: int, dry_run: bool = False):
        self.path = Path(path)
        self.runs_root = Path(runs_root)
        self.experiment = experiment
        self.seed = seed
        self.dry_run = dry_run
        self.checkpoints = self.path / "checkpoints"  # created by the Trainer when it saves
        self.path.mkdir(parents=True, exist_ok=True)

    # ---- construction -------------------------------------------------------
    @classmethod
    def create(cls, runs_root: str | Path, experiment: str, seed: int, dry_run: bool = False) -> "RunDir":
        runs_root = Path(runs_root)
        parent = runs_root / "_dry_run" / experiment if dry_run else runs_root / experiment
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path = parent / f"s{seed}_{stamp}"
        n = 1
        while path.exists():  # two runs started in the same second
            n += 1
            path = parent / f"s{seed}_{stamp}-{n}"
        return cls(path, runs_root, experiment, seed, dry_run)

    @classmethod
    def open(cls, path: str | Path) -> "RunDir":
        """Re-open an existing run (resume). Accepts the run dir or a file inside it."""
        path = Path(path)
        if path.is_file():
            path = path.parent.parent if path.parent.name == "checkpoints" else path.parent
        meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        return cls(path, meta["runs_root"], meta["experiment"], meta["seed"], meta.get("dry_run", False))

    # ---- files ----------------------------------------------------------------
    @property
    def run_id(self) -> str:
        return f"{self.experiment}/{self.path.name}"

    @property
    def best_ckpt(self) -> Path:
        return self.checkpoints / "best.pt"

    @property
    def last_ckpt(self) -> Path:
        return self.checkpoints / "last.pt"

    @property
    def log_file(self) -> Path:
        return self.path / "train.log"

    @property
    def history_file(self) -> Path:
        return self.path / "history.csv"

    def write_config(self, config: dict) -> None:
        with open(self.path / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(json.loads(json.dumps(config, default=_jsonable)), f, sort_keys=False, allow_unicode=True)

    def update_meta(self, **fields) -> dict:
        f = self.path / "meta.json"
        meta = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
        meta.update(fields)
        f.write_text(json.dumps(meta, indent=2, default=_jsonable), encoding="utf-8")
        return meta

    def start(self, config: dict, device: Optional[str] = None, data_files: Iterable = (), **extra) -> None:
        self.write_config(config)
        self.update_meta(
            run_id=self.run_id, experiment=self.experiment, seed=self.seed, dry_run=self.dry_run,
            runs_root=str(self.runs_root), mode=config.get("ablation_mode"), status="running",
            started_at=datetime.now().isoformat(timespec="seconds"), command=" ".join(sys.argv),
            **git_state(), environment=_environment(device), data=file_fingerprint(data_files), **extra,
        )

    def append_history(self, row: dict) -> None:
        """Append one epoch row; new columns are added by rewriting the file."""
        f = self.history_file
        row = {k: _jsonable(v) if isinstance(v, (np.generic, np.ndarray)) else v for k, v in row.items()}
        if f.exists():
            df = pd.read_csv(f)
            df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        else:
            df = pd.DataFrame([row])
        df.to_csv(f, index=False)

    def write_predictions(self, split: str, sample_id, label, proba) -> None:
        pd.DataFrame({"sample_id": list(sample_id), "label": np.asarray(label).astype(int),
                      "proba": np.asarray(proba, dtype=float)}).to_csv(
            self.path / f"predictions_{split}.csv", index=False, float_format="%.6f")

    def write_metrics(self, result: dict) -> None:
        (self.path / "metrics.json").write_text(json.dumps(result, indent=2, default=_jsonable), encoding="utf-8")

    def finish(self, result: Optional[dict], status: str, note: str = "") -> None:
        meta = self.update_meta(status=status, finished_at=datetime.now().isoformat(timespec="seconds"),
                                note=note or None)
        started = datetime.fromisoformat(meta.get("started_at") or meta["finished_at"])
        duration = (datetime.now() - started).total_seconds()  # wall clock, includes pauses of a resume
        self.update_meta(duration_s=round(duration, 1))
        if result is not None:
            self.write_metrics(result)
            try:
                plot_curves(self.path)
            except Exception as e:  # a plot must never fail a run
                print(f"[tracking] could not plot curves: {e}")
        if not self.dry_run:
            append_index(self.runs_root, index_row(self, meta, result, status, note, duration))


# ============================================================================
# Index
# ============================================================================

def index_row(run: Optional[RunDir], meta: dict, result: Optional[dict], status: str, note: str = "",
              duration: Optional[float] = None) -> dict:
    result = result or {}
    val, test = result.get("val_metrics") or {}, result.get("test_metrics") or {}
    history = run.history_file if run is not None else None
    epochs_run = len(pd.read_csv(history)) if history is not None and history.exists() else None
    row = {
        "run_id": run.run_id if run else meta.get("run_id"),
        "experiment": meta.get("experiment"), "seed": meta.get("seed"), "mode": meta.get("mode"),
        "status": status, "started_at": meta.get("started_at"),
        "duration_s": None if duration is None else round(duration, 1),
        "best_epoch": result.get("best_epoch"), "epochs_run": epochs_run,
        "val_auc_roc": val.get("auc_roc"), "val_f1_macro": val.get("f1_macro"),
        "threshold": test.get("threshold", test.get("best_threshold")),
        "git_commit": (meta.get("git_commit") or "")[:10] or None, "git_dirty": meta.get("git_dirty"),
        "path": str(run.path.relative_to(run.runs_root)) if run else None, "note": note or None,
    }
    for k in ("accuracy", "precision", "recall", "f1_macro", "f1_binary", "auc_roc", "auc_pr"):
        row[f"test_{k}"] = test.get(k)
    return row


def append_index(runs_root: str | Path, row: dict) -> None:
    runs_root = Path(runs_root)
    runs_root.mkdir(parents=True, exist_ok=True)
    f = runs_root / "index.csv"
    new = not f.exists()
    with open(f, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=INDEX_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({k: row.get(k) for k in INDEX_COLUMNS})


def record_skipped(runs_root: str | Path, experiment: str, seed: int, mode: str, status: str, note: str) -> None:
    """Index a run that did not train (e.g. blocked by a data check)."""
    git = git_state()
    append_index(runs_root, {
        "run_id": f"{experiment}/s{seed}_{status}", "experiment": experiment, "seed": seed, "mode": mode,
        "status": status, "started_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": (git["git_commit"] or "")[:10] or None, "git_dirty": git["git_dirty"], "note": note,
    })


# ============================================================================
# Reading (scripts and notebooks)
# ============================================================================

def load_index(runs_root: str | Path) -> pd.DataFrame:
    f = Path(runs_root) / "index.csv"
    if not f.exists():
        return pd.DataFrame(columns=INDEX_COLUMNS)
    return pd.read_csv(f)


def latest_runs(runs_root: str | Path, status: Optional[str] = "success") -> pd.DataFrame:
    """Most recent row per (experiment, seed), optionally filtered by status afterwards."""
    df = load_index(runs_root)
    if df.empty:
        return df
    df = df.reset_index().sort_values("index").groupby(["experiment", "seed"], as_index=False, dropna=False).last()
    df = df.drop(columns="index")
    return df[df["status"] == status].reset_index(drop=True) if status else df


def _run_path(runs_root: str | Path, run: str | Path | pd.Series) -> Path:
    if isinstance(run, pd.Series):
        run = run["path"]
    p = Path(run)
    return p if p.is_absolute() else Path(runs_root) / p


def load_history(runs_root: str | Path, run) -> pd.DataFrame:
    return pd.read_csv(_run_path(runs_root, run) / "history.csv")


def load_predictions(runs_root: str | Path, run, split: str = "test") -> pd.DataFrame:
    return pd.read_csv(_run_path(runs_root, run) / f"predictions_{split}.csv", dtype={"sample_id": str})


def load_metrics(runs_root: str | Path, run) -> dict:
    return json.loads((_run_path(runs_root, run) / "metrics.json").read_text(encoding="utf-8"))


# ============================================================================
# Quick-look plot
# ============================================================================

def plot_curves(run_path: str | Path) -> Optional[Path]:
    """Loss, AUC and F1 per epoch from history.csv -> curves.png (sanity check, not a paper figure)."""
    run_path = Path(run_path)
    f = run_path / "history.csv"
    if not f.exists():
        return None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h = pd.read_csv(f)
    if h.empty:
        return None
    x = h["epoch"]
    panels = [
        ("Loss", [("train_loss", "train"), ("val_loss", "val")]),
        ("AUC-ROC", [("train_auc_roc", "train"), ("val_auc_roc", "val")]),
        ("F1-macro", [("train_f1_macro_at_05", "train @0.5"), ("val_f1_macro_at_05", "val @0.5"),
                      ("val_f1_macro", "val @tuned thr")]),
        ("Accuracy", [("train_accuracy_at_05", "train @0.5"), ("val_accuracy_at_05", "val @0.5"),
                      ("val_accuracy", "val @tuned thr")]),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(18, 4))
    best = h.loc[h["is_best"].astype(bool), "epoch"] if "is_best" in h else pd.Series(dtype=float)
    best_epoch = best.iloc[-1] if len(best) else None
    phase2 = h.loc[h["phase"] == 2, "epoch"].min() if "phase" in h and (h["phase"] == 2).any() else None
    for ax, (title, series) in zip(axes, panels):
        for col, label in series:
            if col in h and h[col].notna().any():
                ax.plot(x, h[col], marker="o", ms=3, label=label)
        if best_epoch is not None:
            ax.axvline(best_epoch, color="green", ls="--", lw=1, label=f"best (ep {best_epoch})")
        if phase2 is not None and phase2 > x.min():
            ax.axvline(phase2 - 0.5, color="grey", ls=":", lw=1, label="phase 2")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(run_path.parent.name + " / " + run_path.name, fontsize=10)
    fig.tight_layout()
    out = run_path / "curves.png"
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
