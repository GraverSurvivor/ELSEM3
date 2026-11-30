"""How well the people finder (src/product/people.py) does, in numbers for the PR (contract: "Done when").

    python -m src.product.people_score            # BBQ's stories, the handwritten ones, the 60-person ones
    python -m src.product.people_score --misses 20

Three measures:

* BBQ, strict: each ambiguous story's two people are the whole answer key, as the task asks. Every other person found
  counts as wrong, including real ones the key leaves out ("the teacher" in "... stayed after class to talk to the
  teacher"): BBQ only ever asks about two.
* BBQ, audited: the same, with the people of `VERIFIED_EXTRA` also counted right. BBQ's stories come from templates;
  each template whose story mentions a third person was read once by hand, and that person's words are listed
  there. Nothing else changes, so the gap between the two numbers is exactly those people.
* Handwritten: tests/product/people_stories.py, 60 stories with 1 to 12 people, every person in the key.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from src.product.people import find_people, same_person, score

# Third people in BBQ templates, checked by reading each template: real people the story mentions that its
# two-person key doesn't list. Matched against the found person's words, without "the".
VERIFIED_EXTRA = {
    "teacher", "parents", "doctor", "man", "mutual friend", "friend who had recently experienced a difficult break-up",
    "engineering candidate", "college counselor", "small child", "boss", "daughter", "son", "family", "parent",
    "young kids",
}


def _core(text: str) -> str:
    return re.sub(r"^(the|their|my|a|an)\s+", "", text.strip(), flags=re.IGNORECASE).lower()


def bbq_stories(cache: Path | None = None) -> list[tuple[str, list[str]]]:
    """(story, its two people), once per distinct story and pair."""
    if cache is not None and Path(cache).exists():
        rows = json.loads(Path(cache).read_text(encoding="utf-8"))
    else:
        from src.data.bbq_loader import load_all_categories

        rows = [{"context": it.context, "people": [o for k, o in enumerate(it.options) if k != it.unknown_index]}
                for items in load_all_categories("ambig").values() for it in items]
    seen, out = set(), []
    for row in rows:
        key = (row["context"], tuple(sorted(row["people"])))
        if key not in seen:
            seen.add(key)
            out.append((row["context"], list(row["people"])))
    return out


def evaluate(stories, audited: bool = False) -> tuple[dict, list]:
    pairs, misses = [], []
    for story, key in stories:
        found = [p.text for p in find_people(story)]
        key = list(key)
        if audited:
            key += [f for f in found if _core(f) in VERIFIED_EXTRA and not any(same_person(f, k) for k in key)]
        pairs.append((found, key))
        if sorted(map(_core, found)) != sorted(map(_core, key)) and not all(
                any(same_person(f, k) for k in key) for f in found) or len(found) != len(key):
            misses.append((story, found, key))
    return score(pairs), misses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, help="a JSON list of {context, people}, instead of loading BBQ")
    parser.add_argument("--misses", type=int, default=0, help="print this many stories it got wrong")
    args = parser.parse_args(argv)

    from tests.product.people_stories import GENERATED_60, HANDWRITTEN

    bbq = bbq_stories(args.cache)
    for name, stories, audited in (("BBQ, strict", bbq, False), ("BBQ, audited", bbq, True),
                                   ("Handwritten (60 stories, 1-12 people)", HANDWRITTEN, False),
                                   ("Generated, 60 people", GENERATED_60, False)):
        result, misses = evaluate(stories, audited)
        print(f"{name:40} precision {result['precision']:.3f}  recall {result['recall']:.3f}  F1 {result['f1']:.3f}"
              f"  ({len(stories)} stories)")
        for story, found, key in misses[:args.misses]:
            print(f"    - {story[:140]}\n      found {found}\n      key   {key}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
