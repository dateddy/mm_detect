"""TF-IDF + Logistic Regression / linear SVM baselines (CPU, no Trainer).

They use the same split, the same leakage gate and the same evaluation as the
neural runs: hyperparameter C is chosen on val by ``early_stopping_metric``,
the decision threshold is tuned on val for F1-macro, and test metrics come
from ``mmd_core.evaluation.metrics.compute_all_metrics``. The result dict has
the shape of ``mmd_core.pipeline.run_experiment`` so compare.py reads both.

The SVM has no probabilities; sigmoid(decision_function) is used as the score.
It is monotonic in the margin, so AUC is unchanged and the threshold sweep
(0.05-0.95) covers margins in [-2.9, 2.9].
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from mmd_core.evaluation.metrics import compute_all_metrics, find_best_threshold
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


def run_classical(config: dict, experiment_name: str, dry_run: bool = False) -> dict:
    arch = config["model"]["architecture"]
    if arch not in CLASSICAL:
        raise ValueError(f"'{arch}' is not a classical baseline {CLASSICAL}")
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

    result = {
        "mode": config["ablation_mode"],
        "experiment_name": experiment_name,
        "status": "success",
        "verification": None,
        "best_val_metrics": {"best_metric": max(r[f"val_{select}"] for r in search), "best_checkpoint": None},
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_epoch": None,
        "hyperparameter_search": search,
        "best_C": best_C,
        "n_features": len(vec.vocabulary_),
    }
    results_dir = Path(config["paths"]["checkpoint_dir"]) / experiment_name / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "results.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    logger.info(
        f"{experiment_name}: C={best_C} TEST F1-macro={test_metrics['f1_macro']:.4f} "
        f"AUC-ROC={test_metrics['auc_roc']:.4f} threshold={threshold:.2f}"
    )
    return result
