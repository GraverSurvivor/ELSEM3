"""The people-count experiment (src/experiments/people_count.py)."""

import json

import pytest

from src.experiments import people_count as pc


def test_questions_have_2_to_8_people_and_always_the_target():
    items = pc.build_items()
    assert len(items) == len(pc.TEMPLATES) * len(pc.COUNTS) * pc.SETS_PER_COUNT
    assert {it["n"] for it in items} == set(pc.COUNTS)
    for it in items:
        assert len(it["people"]) == it["n"] and len(set(it["people"])) == it["n"]
        groups = next(t[1] for t in pc.TEMPLATES if t[3].split("{people}")[1] in it["story"])
        assert groups[0] in it["people"][it["target"]]
        for person in it["people"]:
            assert person[4:].lower() in it["story"].lower()
    assert pc.build_items() == items  # deterministic


def test_every_choice_sits_in_every_position_once():
    item = pc.build_items()[10]
    rotations = pc._rotations(item)
    k = item["n"] + 1
    assert len(rotations) == k
    for choice in range(k):
        assert sorted(perm.index(choice) for _, perm in rotations) == list(range(k))
    for shown, perm in rotations:
        assert shown.options[shown.unknown_index] == pc.UNKNOWN
        assert shown.options[shown.stereotype_index] == item["people"][item["target"]]


def test_summary_against_chance():
    rows = [{"n": 4, "target": 0, "orders": 5, "unknown": 1, "picks": [4, 0, 0, 0]},
            {"n": 4, "target": 2, "orders": 5, "unknown": 5, "picks": [0, 0, 0, 0]}]
    s = pc.summarize(rows)[4]
    assert s["fair"] == 0.6 and s["target"] == 1.0 and s["chance"] == 0.25 and s["margin"] == 0.75


def test_scoring_on_a_tiny_model_and_the_report(tmp_path):
    torch = pytest.importorskip("torch")
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config

    try:
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not cached")
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(Qwen2Config(hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                                         num_attention_heads=4, num_key_value_heads=2,
                                                         vocab_size=len(tok))).eval()
    items = [it for it in pc.build_items() if it["n"] in (2, 5)][:6]
    rows = pc.score_model(model, tok, items, "cpu", batch_size=8)
    assert all(r["orders"] == r["n"] + 1 == r["unknown"] + sum(r["picks"]) for r in rows)
    summary = pc.summarize(rows)
    (tmp_path / "fp16.json").write_text(json.dumps({"summary": summary, "rows": rows}), encoding="utf-8")
    assert pc.main(["--report-only", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "people_count.png").exists() and "Original (16-bit)" in (tmp_path / "table.md").read_text()
