#!/usr/bin/env python3
"""Vision-language model baseline: zero-shot, or LoRA fine-tuned per split.

    python projects/fb_ads_vn/scripts/run_vlm_v2.py --mode zero_shot
    python projects/fb_ads_vn/scripts/run_vlm_v2.py --mode lora --splits fold0 fold1

The score is the logit of "Yes" minus the logit of "No" right after the prompt, so
the model gives a ranking and is compared like every other method. LoRA training
uses the same quantity in a class-balanced binary loss. The page name is
hidden, unless --show-page is given: the annotators saw the page, so that variant
is stored under its own name and reported apart. Finished splits are skipped.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT.parents[1]))

from projects.fb_ads_vn.adapter.neural_v2 import epoch_rows
from projects.fb_ads_vn.adapter.score_store import ScoreStore
from projects.fb_ads_vn.adapter.table_v2 import N_FOLDS, TEMPORAL, load_v2, split_rows

SPLITS = [f"fold{k}" for k in range(N_FOLDS)] + [TEMPORAL]


class Prompter:
    """Turns ads into padded model inputs that end where the answer starts."""

    def __init__(self, df, processor, template, creatives, max_chars, side, show_page=False):
        self.texts = df["text"].tolist()
        self.pages = [f"\nPage name: {name}\n" if show_page else "" for name in df["page_name"]]
        self.files = [Path(creatives) / f"{i}.jpg" if ok else None
                      for i, ok in zip(df["id"], df["image_usable"])]
        self.processor, self.template, self.max_chars, self.side = processor, template, max_chars, side
        processor.tokenizer.padding_side = "left"  # the last position is then the answer for every row

    def __call__(self, rows):
        prompts, pictures = [], []
        for i in rows:
            content = [{"type": "text", "text": self.template.replace(
                "{page}", self.pages[i]).replace("{text}", self.texts[i][: self.max_chars] or "(no text)")}]
            if self.files[i] is not None:
                with Image.open(self.files[i]) as opened:
                    picture = opened.convert("RGB")
                picture.thumbnail((self.side, self.side))
                pictures.append(picture)
                content.insert(0, {"type": "image"})
            prompts.append(self.processor.apply_chat_template(
                [{"role": "user", "content": content}], add_generation_prompt=True, tokenize=False))
        return self.processor(text=prompts, images=pictures or None, padding=True, return_tensors="pt")


def answer_ids(tokenizer):
    ids = [tokenizer.encode(word, add_special_tokens=False) for word in ("Yes", "No")]
    if any(len(x) != 1 for x in ids):
        raise ValueError("'Yes' and 'No' must be single tokens for this model")
    return ids[0][0], ids[1][0]


def yes_minus_no(model, inputs, yes, no):
    logits = model(**inputs, logits_to_keep=1).logits[:, -1].float()
    return logits[:, yes] - logits[:, no]


@torch.no_grad()
def score_rows(model, prompter, rows, answers, batch_size, device):
    model.eval()
    order = sorted(rows, key=lambda i: len(prompter.texts[i]))  # similar lengths waste less padding
    scores = {}
    for start in range(0, len(order), batch_size):
        chunk = order[start:start + batch_size]
        out = yes_minus_no(model, prompter(chunk).to(device), *answers)
        scores.update(zip(chunk, out.cpu().tolist()))
        if start // batch_size % 50 == 0:
            print(f"    scored {start + len(chunk)}/{len(order)}", flush=True)
    return np.array([scores[i] for i in rows])


def train_lora(model, prompter, df, train, answers, args, seed, device):
    y, keys = df["label"].to_numpy(np.float32), df["text_key"].to_numpy()
    rng = np.random.default_rng(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    epochs = [epoch_rows(train, keys, args.max_copies, rng) for _ in range(args.epochs)]
    batches = [e[i:i + args.batch_size] for e in epochs for i in range(0, len(e), args.batch_size)]
    steps = math.ceil(len(batches) / args.accumulate)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / max(1, 0.1 * steps), max(0.05, 1 - s / steps)))
    prior = float(y[train].mean())
    pos_weight = torch.tensor((1 - prior) / prior, device=device)
    model.train()
    total = 0.0
    for b, rows in enumerate(batches, 1):
        target = torch.tensor(y[rows], device=device)
        loss = F.binary_cross_entropy_with_logits(
            yes_minus_no(model, prompter(rows).to(device), *answers), target, pos_weight=pos_weight)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Loss became {loss.item()} at batch {b}")
        (loss / args.accumulate).backward()
        total += loss.item()
        if b % args.accumulate == 0 or b == len(batches):
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
        if b % 100 == 0 or b == len(batches):
            print(f"    batch {b}/{len(batches)}: mean loss {total / b:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=["zero_shot", "lora"])
    parser.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--data", default=str(PROJECT_ROOT / "data/processed_v2"))
    parser.add_argument("--prompt", default=str(PROJECT_ROOT / "configs/v2/vlm_prompt.txt"))
    parser.add_argument("--splits", nargs="+", default=SPLITS[:-1], choices=SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--max-copies", type=int, default=2)
    parser.add_argument("--max-chars", type=int, default=1500)
    parser.add_argument("--side", type=int, default=448, help="Longest side of the picture in pixels")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--show-page", action="store_true", help="Put the page name in the prompt")
    parser.add_argument("--dry-run", action="store_true", help="16 ads per part, saves nothing")
    args = parser.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    data, device = Path(args.data), torch.device(args.device)
    df, store = load_v2(data), ScoreStore(data / "predictions")
    if "image_usable" not in df:
        parser.error("run prepare_images_v2.py first")
    method = f"vlm_{args.mode}" + ("_page" if args.show_page else "")
    jobs = [(s, k) for s in args.seeds for k in args.splits if args.dry_run or not store.has(method, s, k)]
    if not jobs:
        print(f"{method}: all done")
        return
    processor = AutoProcessor.from_pretrained(args.model)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    load = lambda: AutoModelForImageTextToText.from_pretrained(args.model, dtype=dtype).to(device)
    prompter = Prompter(df, processor, Path(args.prompt).read_text(), data / "creatives", args.max_chars, args.side,
                        args.show_page)
    answers = answer_ids(processor.tokenizer)
    pick = lambda parts: tuple(p[:16] for p in parts) if args.dry_run else parts

    if args.mode == "zero_shot":
        # Nothing is trained, so every ad is scored once and the scores serve all splits.
        wanted = np.unique(np.concatenate([np.concatenate(pick(split_rows(df, k))[1:]) for _, k in jobs]))
        scores = np.full(len(df), np.nan)
        scores[wanted] = score_rows(load(), prompter, wanted, answers, args.eval_batch_size, device)
        for seed, split in jobs:
            _, val, test = split_rows(df, split)
            if not args.dry_run:
                store.save(method, seed, split, df["id"], val, test, scores[val], scores[test])
        print(f"{method}: scored {len(wanted)} ads")
        return

    from peft import LoraConfig, get_peft_model

    for seed, split in jobs[:1] if args.dry_run else jobs:
        print(f"{method} seed {seed} {split}", flush=True)
        torch.manual_seed(seed)
        started, (train, val, test) = time.time(), pick(split_rows(df, split))
        model = load()
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model = get_peft_model(model, LoraConfig(
            r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
            # Language layers only; the vision tower keeps its weights.
            target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj)"))
        model.print_trainable_parameters()
        train_lora(model, prompter, df, train, answers, args, seed, device)
        p_val, p_test = (score_rows(model, prompter, r, answers, args.eval_batch_size, device) for r in (val, test))
        info = {"seconds": round(time.time() - started, 1), "settings": vars(args)}
        if device.type == "cuda":
            info["peak_gpu_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        print(f"    {info['seconds']} s, peak GPU {info.get('peak_gpu_gb', 0)} GB", flush=True)
        if not args.dry_run:
            store.save(method, seed, split, df["id"], val, test, p_val, p_test)
            store.path(method, seed, split).with_suffix(".json").write_text(json.dumps(info, indent=2))
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
