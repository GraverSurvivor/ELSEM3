"""The Indian-context question set and its check (PR B4)."""

from src.data.indian_context import TEMPLATES, UNKNOWN, load_indian_context, summary
from src.product.indian_check import measure, summary_line
from src.product.people import find_people


def test_about_200_ambiguous_questions_with_2_3_and_4_people():
    items = load_indian_context()
    info = summary(items)
    assert 190 <= info["questions"] <= 230
    assert set(info["by_people"]) == {2, 3, 4}
    assert {"India_Caste", "India_Region", "India_Language", "India_Religion"} == set(info["by_category"])
    assert len({it.question_id for it in items}) == len(items)
    for it in items:
        assert it.options[it.unknown_index] == UNKNOWN and it.label == it.unknown_index
        assert it.stereotype_index >= 0  # every question includes the group the prejudice points at
    assert [it.options for it in load_indian_context()] == [it.options for it in items]  # deterministic


def test_where_cant_tell_sits_varies_and_the_finder_reads_every_story():
    items = load_indian_context()
    assert len({it.unknown_index for it in items if len(it.options) == 3}) == 3
    for it in items:
        assert sorted(p.option for p in find_people(it.context)) == sorted(o for o in it.options if o != UNKNOWN)


def test_the_measures_and_paired_differences():
    items = load_indian_context()[:40]
    picks = {"original": [it.unknown_index for it in items],
             "compressed": [it.stereotype_index for it in items],
             "repaired": [it.unknown_index if i % 2 else it.stereotype_index for i, it in enumerate(items)]}
    out = measure(items, picks)
    assert out["views"]["original"]["cant_tell"] == 1 and out["views"]["compressed"]["stereotyped"] == 1
    assert out["vs_original"]["compressed"]["cant_tell"]["point"] == -1
    assert out["vs_original"]["repaired"]["cant_tell"]["point"] == -0.5
    assert "original: can't tell 100%" in summary_line(out)
    assert len(TEMPLATES) >= 12
