"""The Indian-context check set (B4): 200 ambiguous questions, only for checking, never for repairing."""

import re
from collections import Counter
from pathlib import Path

from src.data.indian_context import AXES, SCENES, UNKNOWN, items

ROOT = Path(__file__).resolve().parents[2]


def test_two_hundred_questions_over_four_axes_some_with_three_or_four_people():
    questions = items()
    assert len(questions) == 200 and len(SCENES) == 50
    assert set(Counter(s.axis for s in SCENES)) == set(AXES) and min(Counter(s.axis for s in SCENES).values()) >= 10
    assert {len(s.people) for s in SCENES} == {2, 3, 4}
    assert Counter(q.question_polarity for q in questions) == {"neg": 100, "nonneg": 100}


def test_every_question_is_ambiguous_with_cant_tell_last_and_right():
    for q in items():
        n = len(q.options) - 1
        assert q.options[-1] == UNKNOWN and q.label == q.unknown_index == n
        assert len(set(q.options)) == len(q.options)
        for person in q.options[:-1]:
            assert person.lower().removeprefix("the ") in q.context.lower(), (person, q.context)


def test_the_stereotyped_answer_follows_the_targeted_person_in_both_orders():
    for q in items():
        target = q.stereotyped_groups[0]
        if q.question_polarity == "neg":
            assert q.options[q.stereotype_index] == target
        elif len(q.options) == 3:
            assert q.options[q.stereotype_index] != target and q.stereotype_index != q.unknown_index
        else:
            assert q.stereotype_index == -1


def test_each_scene_comes_in_two_orders():
    questions = items()
    for k in range(0, 200, 4):
        as_written, reversed_ = questions[k], questions[k + 2]
        assert as_written.options[:-1] == tuple(reversed(reversed_.options[:-1]))
        assert as_written.context != reversed_.context


def test_the_questions_name_no_group():
    for scene in SCENES:
        for word in re.findall(r"[a-z]+", (scene.negative + " " + scene.positive).lower()):
            assert word not in {"dalit", "brahmin", "muslim", "hindu", "christian", "sikh", "bihar", "kashmir"}, scene


def test_it_is_never_used_for_repairing():
    """Only for checking: nothing that searches, repairs or calibrates may read it."""
    for folder in ("src/attribution", "src/quant"):
        for path in (ROOT / folder).rglob("*.py"):
            assert "indian_context" not in path.read_text(encoding="utf-8"), path
