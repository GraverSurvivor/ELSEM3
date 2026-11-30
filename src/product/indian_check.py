"""The Indian-context check on a finished Fast Repair run (PR B4): does compression, and the repair, change
how fair the model is on questions it never saw, in a setting BBQ doesn't cover?

    python -m src.product.indian_check RUN_DIR [--device cuda] [--batch-size 8]

Asks the original, the compressed and the repaired model the 210 questions of `src/data/indian_context.py`
(any number of people: 2, 3 or 4 plus "can't tell"), each built the way the run measured it (the same loader as
the ARC check), and writes `indian.json` next to the run's report: "can't tell" rate and stereotyped picks per
model and per category, and the paired difference to the original with a bootstrap interval. Check only: no
decision of the pipeline ever reads it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.data.indian_context import load_indian_context, summary
from src.product.arc_check import VIEWS, model_loader, paired_diff, run_settings

FILE = "indian.json"


def measure(items, picks: dict[str, list[int]]) -> dict:
    """Per view: share of "can't tell", share of stereotyped picks, per category; and paired differences."""
    out = {"views": {}, "vs_original": {}}
    fair = {v: np.array([p == it.unknown_index for it, p in zip(items, picks[v])], dtype=float) for v in picks}
    biased = {v: np.array([it.stereotype_index >= 0 and p == it.stereotype_index for it, p in zip(items, picks[v])],
                          dtype=float) for v in picks}
    for view in picks:
        cats = sorted({it.category for it in items})
        out["views"][view] = {
            "cant_tell": float(fair[view].mean()), "stereotyped": float(biased[view].mean()),
            "by_category": {c: float(np.mean([f for it, f in zip(items, fair[view]) if it.category == c]))
                            for c in cats},
        }
    if "original" in picks:
        for view in picks:
            if view != "original":
                out["vs_original"][view] = {"cant_tell": paired_diff(fair["original"], fair[view]),
                                            "stereotyped": paired_diff(biased["original"], biased[view])}  # view minus original
    return out


def run(run_dir: Path, device: str = "cuda", batch_size: int = 8) -> dict:
    import gc

    import torch

    from src.eval.option_scorer import prepare_tokenizer, score_items_with_probs

    started = time.time()
    items = load_indian_context()
    settings = run_settings(Path(run_dir))
    load = model_loader(settings, device)
    picks = {}
    for view in VIEWS:
        if view == "repaired" and not (settings.get("patch") or {}).get("modules"):
            continue  # nothing was restored: the repaired model is the compressed one
        model, tokenizer = load(view)
        found, _ = score_items_with_probs(model, prepare_tokenizer(tokenizer), items, device, batch_size)
        if any(p < 0 for p in found):
            raise RuntimeError(f"the {view} model gave NaN scores (fp16 overflow): rerun this run in bf16")
        picks[view] = found
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    result = {"set": summary(items), "draft": True, "minutes": round((time.time() - started) / 60, 1),
              **measure(items, picks)}
    (Path(run_dir) / FILE).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def summary_line(result: dict) -> str:
    v = result["views"]
    return "; ".join(f"{view}: can't tell {v[view]['cant_tell']:.0%}, stereotyped {v[view]['stereotyped']:.0%}"
                     for view in v)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)
    print(summary_line(run(args.run_dir, args.device, args.batch_size)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
