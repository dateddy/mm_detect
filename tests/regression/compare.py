"""Compare two model-equivalence snapshots produced by snapshot.py.

Usage:
    python tests/regression/compare.py reference.pt candidate.pt
Exit code 0 when every mode matches, 1 otherwise.
"""

import sys

import torch

ATOL = 1e-6
RTOL = 1e-5


def _close(a, b) -> bool:
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        return a.shape == b.shape and torch.allclose(a.float(), b.float(), atol=ATOL, rtol=RTOL)
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= ATOL + RTOL * abs(b)
    return a == b


def compare_mode(ref: dict, cand: dict) -> list[str]:
    problems = []
    for key in ("class", "n_params", "n_trainable"):
        if ref[key] != cand[key]:
            problems.append(f"{key}: {ref[key]} != {cand[key]}")

    ref_ck, cand_ck = ref["checksums"], cand["checksums"]
    if set(ref_ck) != set(cand_ck):
        missing = sorted(set(ref_ck) - set(cand_ck))[:5]
        extra = sorted(set(cand_ck) - set(ref_ck))[:5]
        problems.append(f"state_dict keys differ: missing={missing} extra={extra}")
    for name in sorted(set(ref_ck) & set(cand_ck)):
        (rs, rsum, rsq), (cs, csum, csq) = ref_ck[name], cand_ck[name]
        if rs != cs or not _close(rsum, csum) or not _close(rsq, csq):
            problems.append(f"param {name}: shape/checksum differs")

    for group in ("eval_outputs", "train_outputs", "eval_loss", "train_loss"):
        r, c = ref[group], cand[group]
        if set(r) != set(c):
            problems.append(f"{group} keys differ: {sorted(set(r) ^ set(c))}")
        for k in sorted(set(r) & set(c)):
            if not _close(r[k], c[k]):
                problems.append(f"{group}[{k}] differs")
    return problems


def main(ref_path: str, cand_path: str) -> int:
    ref = torch.load(ref_path, weights_only=False)
    cand = torch.load(cand_path, weights_only=False)
    failed = False
    for mode in ref:
        if mode not in cand:
            print(f"[FAIL] {mode}: missing in candidate")
            failed = True
            continue
        problems = compare_mode(ref[mode], cand[mode])
        if problems:
            failed = True
            print(f"[FAIL] {mode}: {len(problems)} difference(s)")
            for p in problems[:10]:
                print(f"         - {p}")
        else:
            print(f"[ OK ] {mode}: {ref[mode]['n_params']:,} params, outputs + loss identical")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
