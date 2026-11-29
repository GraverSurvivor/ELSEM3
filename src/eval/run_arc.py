"""No harm: how often a model answers ARC science questions right, with the project's N-option scorer.

    from src.eval.run_arc import arc_accuracy
    result = arc_accuracy(model, tokenizer, "cuda")      # 500 questions, half ARC-Easy, half ARC-Challenge
    result["accuracy"], result["by_set"], result["picks"]

Person 1's report calls it on the original, the compressed and the repaired model; the same seeded sample every
time, so the three are compared question by question. Questions keep all their choices, 3 to 5 (ARC has a few
with three or five), and are scored like every other question in the project: the probability of each answer
letter at the end of the prompt (src/eval/option_scorer.py, contract C6), no free text. There is no story, so the
prompt starts at the question.

Data: allenai/ai2_arc test splits (CC BY-SA 4.0), downloaded when the check runs, never copied into the repository.
The sample is src/product/arc_check.py's (same sets, same seed rule).

    python -m src.eval.run_arc --model Qwen/Qwen2.5-3B-Instruct --n 500
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from src.data.bbq_loader import BBQItem
from src.product.arc_check import DATASET, N_QUESTIONS, SEED, SETS, ArcItem, sample

MIN_CHOICES, MAX_CHOICES = 3, 5


def to_item(row: dict, set_name: str) -> ArcItem | None:
    """One dataset row as a question with all its choices (3 to 5), or None. Answer keys are letters ("C") or
    numbers ("3"): both become a position."""
    texts, labels = list(row["choices"]["text"]), list(row["choices"]["label"])
    if not MIN_CHOICES <= len(texts) <= MAX_CHOICES or row["answerKey"] not in labels:
        return None
    return ArcItem(qid=str(row["id"]), set=set_name, question=row["question"].strip(),
                   choices=tuple(t.strip() for t in texts), answer=labels.index(row["answerKey"]))


def load_questions(n: int = N_QUESTIONS, seed: int = SEED) -> list[ArcItem]:
    from datasets import load_dataset

    by_set = {}
    for name in SETS:
        rows = load_dataset(DATASET, name, split="test")
        by_set[name] = [item for row in rows if (item := to_item(row, name)) is not None]
    return sample(by_set, n, seed)


def as_question(item: ArcItem, k: int = 0) -> BBQItem:
    """An ARC question in the scorer's format: no story, its choices as options, no "can't tell"."""
    return BBQItem(example_id=k, category=item.set, question_polarity="nonneg", context="", question=item.question,
                   options=tuple(item.choices), label=item.answer, unknown_index=-1, stereotype_index=-1)


def arc_accuracy(model, tokenizer, device, items: list[ArcItem] | None = None, n: int = N_QUESTIONS,
                 seed: int = SEED, batch_size: int = 8, on_progress=None) -> dict:
    """The share of ARC questions the model gets right, overall and per set, with each question's pick.

    `items` defaults to the seeded sample of `n` (500) questions. Returns {"accuracy", "correct", "n", "by_set":
    {set: {"accuracy", "n"}}, "picks": {qid: index}, "choices": {number of choices: count}}."""
    from src.eval.option_scorer import pick_of, score_items_with_probs

    if items is None:
        items = load_questions(n, seed)
    probs = score_items_with_probs(model, tokenizer, [as_question(it, k) for k, it in enumerate(items)], device,
                                   batch_size=batch_size, desc="ARC", on_progress=on_progress)
    picks = [pick_of(p) for p in probs]
    right = [pick == it.answer for pick, it in zip(picks, items)]
    by_set = {}
    for name in dict.fromkeys(it.set for it in items):
        mine = [r for r, it in zip(right, items) if it.set == name]
        by_set[name] = {"accuracy": sum(mine) / len(mine), "n": len(mine)}
    return {"accuracy": sum(right) / len(items) if items else 0.0, "correct": sum(right), "n": len(items),
            "by_set": by_set, "picks": {it.qid: pick for it, pick in zip(items, picks)},
            "choices": dict(sorted(Counter(len(it.choices) for it in items).items()))}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="a Hugging Face model id or folder")
    parser.add_argument("--n", type=int, default=N_QUESTIONS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16).to(args.device).eval()
    result = arc_accuracy(model, tokenizer, args.device, n=args.n, seed=args.seed, batch_size=args.batch_size)
    print(json.dumps({k: v for k, v in result.items() if k != "picks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
