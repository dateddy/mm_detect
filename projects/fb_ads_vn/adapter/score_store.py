"""One file per (method, seed, split) with the validation and test scores.

Every experiment, from TF-IDF to a vision-language model, writes this format, so
``summarize_v2.py`` can compare and combine them, and an interrupted queue can
skip what is already done. The files hold ad ids: keep them out of git.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


class ScoreStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def path(self, method: str, seed: int, split: str) -> Path:
        return self.root / method / f"s{seed}" / f"{split}.csv"

    def has(self, method: str, seed: int, split: str) -> bool:
        return self.path(method, seed, split).exists()

    def save(self, method, seed, split, ids, val, test, p_val, p_test) -> None:
        """``ids`` are all ad ids; ``val`` and ``test`` are row positions; scores are logits or probabilities."""
        ids = np.asarray(ids)
        frame = pd.concat([
            pd.DataFrame({"id": ids[rows], "part": part, "score": np.asarray(p, dtype=float)})
            for part, rows, p in (("val", val, p_val), ("test", test, p_test))
        ])
        if not np.isfinite(frame["score"]).all():
            raise ValueError(f"{method} s{seed} {split}: scores hold NaN or infinity")
        path = self.path(method, seed, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".tmp")  # a killed run must not leave half a file behind
        frame.to_csv(partial, index=False)
        partial.replace(path)

    def load(self, method, seed, split, ids, val, test) -> tuple[np.ndarray, np.ndarray]:
        frame = pd.read_csv(self.path(method, seed, split), dtype={"id": str})
        ids, out = np.asarray(ids), []
        for part, rows in (("val", val), ("test", test)):
            scores = frame[frame["part"] == part].set_index("id")["score"].reindex(ids[rows])
            if scores.isna().any() or len(scores) != (frame["part"] == part).sum():
                raise ValueError(f"{self.path(method, seed, split)} was made for other splits; delete it and rerun")
            out.append(scores.to_numpy())
        return out[0], out[1]

    def methods(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if p.is_dir()) if self.root.exists() else []

    def seeds(self, method: str) -> list[int]:
        return sorted(int(p.name[1:]) for p in (self.root / method).glob("s*"))
