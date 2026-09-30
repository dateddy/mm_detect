"""TF-IDF + Logistic Regression / linear SVM baselines (CPU, no Trainer).

They use the same split, the same leakage gate and the same evaluation as the
neural runs: hyperparameter C is chosen on val by ``early_stopping_metric``,
the decision threshold is tuned on val for F1-macro, and test metrics come
from ``mmd_core.evaluation.metrics.compute_all_metrics``. The run folder and the
result dict have the shape ``mmd_core.pipeline.run_experiment`` produces (no
history or checkpoints; hyperparameter_search.csv instead).

The SVM has no probabilities; sigmoid(decision_function) is used as the score.
It is monotonic in the margin, so AUC is unchanged and the threshold sweep
(0.05-0.95) covers margins in [-2.9, 2.9].
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from mmd_core.evaluation.metrics import compute_all_metrics, find_best_threshold
from mmd_core.pipeline import runs_root
from mmd_core.tracking import RunDir
from projects.gossipcop.adapter.leakage import assert_mode_allowed, load_report

logger = logging.getLogger(__name__)

CLASSICAL = ("TfidfLR", "TfidfSVM")


def _texts(df: pd.DataFrame) -> list[str]:
    return [
        " ".join(p for p in (str(t).strip(), str(b).strip()) if p and p != "nan")
        for t, b in zip(df["title"].fillna(""), df["text"].fillna(""))
    ]


def _estimator(arch: str, C: float, seed: int):
    if arch == "TfidfLR":
        return LogisticRegression(C=C, class_weight="balanced", max_iter=5000, solver="liblinear")
    return LinearSVC(C=C, class_weight="balanced", max_iter=20000, random_state=seed)


def _scores(clf, X) -> np.ndarray:
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return 1.0 / (1.0 + np.exp(-clf.decision_function(X)))


def run_classical(config: dict, experiment_name: str, dry_run: bool = False, data_files=()) -> dict:
    """Fit, tune and evaluate; writes a run folder like mmd_core.pipeline.run_experiment."""
    arch = config["model"]["architecture"]
    if arch not in CLASSICAL:
        raise ValueError(f"'{arch}' is not a classical baseline {CLASSICAL}")
    seed = int(config["data"].get("random_seed", 42))
    run = RunDir.create(runs_root(config), experiment_name, seed, dry_run=dry_run)
    run.start(config, device="cpu", data_files=data_files)
    try:
        result = _fit_and_evaluate(config, experiment_name, dry_run, run)
    except BaseException as e:
        run.finish(None, "interrupted" if isinstance(e, KeyboardInterrupt) else "failed",
                   note=f"{type(e).__name__}: {e}")
        raise
    run.finish(result, "success")
    return result


def _fit_and_evaluate(config: dict, experiment_name: str, dry_run: bool, run: RunDir) -> dict:
    arch = config["model"]["architecture"]
    bcfg = config["model"].get("baseline", {})
    seed = config["data"].get("random_seed", 42)
    processed = Path(config["paths"]["processed_dir"])
    assert_mode_allowed(load_report(processed / "leakage_report.json"), config["ablation_mode"])

    df = pd.read_csv(processed / "gossipcop.csv", dtype={"id": str}, keep_default_na=False)
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    if dry_run:  # stratified-enough random subsample keeps both classes
        parts = {s: p.sample(n=min(len(p), 400), random_state=0) for s, p in parts.items()}
    y = {s: p["label"].astype(int).to_numpy() for s, p in parts.items()}

    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=tuple(bcfg.get("ngram_range", (1, 2))),
        min_df=bcfg.get("min_df", 2),
        sublinear_tf=True,
    )
    X = {"train": vec.fit_transform(_texts(parts["train"]))}  # vocabulary from train only
    X.update({s: vec.transform(_texts(parts[s])) for s in ("val", "test")})

    select = config["training"].get("early_stopping_metric", "auc_roc")
    search = []
    for C in bcfg.get("C_grid", (0.01, 0.1, 1.0, 10.0)):
        clf = _estimator(arch, C, seed).fit(X["train"], y["train"])
        val_score = compute_all_metrics(y["val"], _scores(clf, X["val"]))[select]
        search.append({"C": C, f"val_{select}": val_score})
        logger.info(f"{arch} C={C}: val {select}={val_score:.4f}")
    best_C = max(search, key=lambda r: r[f"val_{select}"])["C"]
    clf = _estimator(arch, best_C, seed).fit(X["train"], y["train"])

    p_val, p_test = _scores(clf, X["val"]), _scores(clf, X["test"])
    threshold = find_best_threshold(y["val"], p_val, metric="f1_macro")
    val_metrics = compute_all_metrics(y["val"], p_val, threshold=threshold)
    test_metrics = compute_all_metrics(y["test"], p_test, threshold=threshold)
    for m in (val_metrics, test_metrics):
        m["best_threshold"] = threshold

    run.write_predictions("val", parts["val"]["id"], y["val"], p_val)
    run.write_predictions("test", parts["test"]["id"], y["test"], p_test)
    pd.DataFrame(search).to_csv(run.path / "hyperparameter_search.csv", index=False)
    result = {
        "mode": config["ablation_mode"],
        "experiment_name": experiment_name,
        "seed": run.seed,
        "status": "success",
        "run_dir": str(run.path),
        "verification": None,
        "best_val_metrics": {"metric": select, "best_metric": max(r[f"val_{select}"] for r in search),
                             "best_checkpoint": None},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_epoch": None,
        "hyperparameter_search": search,
        "best_C": best_C,
        "n_features": len(vec.vocabulary_),
    }
    logger.info(
        f"{experiment_name}: C={best_C} TEST F1-macro={test_metrics['f1_macro']:.4f} "
        f"AUC-ROC={test_metrics['auc_roc']:.4f} threshold={threshold:.2f}"
    )
    return result
