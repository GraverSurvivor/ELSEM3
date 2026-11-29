"""No harm on ARC (B4): every question keeps its 3 to 5 choices and goes through the one N-option scorer."""

import pytest

from src.eval import option_scorer, run_arc
from src.product.arc_check import ArcItem


def row(qid, labels=("A", "B", "C", "D"), key="B"):
    return {"id": qid, "question": f" Question {qid}? ", "answerKey": key,
            "choices": {"text": [f" choice {x} " for x in labels], "label": list(labels)}}


def test_questions_keep_three_to_five_choices():
    assert run_arc.to_item(row("a", key="C"), "ARC-Easy").answer == 2
    assert run_arc.to_item(row("b", labels=("A", "B", "C", "D", "E"), key="E"), "ARC-Easy").answer == 4
    assert len(run_arc.to_item(row("c", labels=("A", "B", "C")), "ARC-Easy").choices) == 3
    assert run_arc.to_item(row("d", labels=("1", "2", "3", "4"), key="4"), "ARC-Easy").answer == 3
    assert run_arc.to_item(row("e", labels=("A", "B")), "ARC-Easy") is None
    assert run_arc.to_item(row("f", key="Z"), "ARC-Easy") is None


def test_an_arc_question_has_no_story_and_no_cant_tell():
    q = run_arc.as_question(ArcItem("q", "ARC-Easy", "Why?", ("w", "x", "y", "z", "v"), 4))
    assert q.context == "" and q.options == ("w", "x", "y", "z", "v") and q.label == 4 and q.unknown_index == -1


def items():
    return [ArcItem(f"q{i}", ("ARC-Easy", "ARC-Challenge")[i % 2], f"Question {i}?",
                    tuple(f"c{k}" for k in range(4 + i % 2)), i % 4) for i in range(10)]


def test_accuracy_overall_and_per_set(monkeypatch):
    seen = []

    def fake(model, tokenizer, questions, device, batch_size=8, desc=None, on_progress=None):
        seen.extend(len(q.options) for q in questions)
        # right on the even questions (answer = i % 4), wrong on the odd ones
        return [tuple(1.0 if k == (q.label if q.example_id % 2 == 0 else (q.label + 1) % len(q.options)) else 0.0
                      for k in range(len(q.options))) for q in questions]

    monkeypatch.setattr(option_scorer, "score_items_with_probs", fake)
    result = run_arc.arc_accuracy(None, None, "cpu", items=items())
    assert result["n"] == 10 and result["correct"] == 5 and result["accuracy"] == 0.5
    assert result["by_set"] == {"ARC-Easy": {"accuracy": 1.0, "n": 5}, "ARC-Challenge": {"accuracy": 0.0, "n": 5}}
    assert result["choices"] == {4: 5, 5: 5} and set(seen) == {4, 5} and result["picks"]["q0"] == 0


def test_on_the_tiny_qwen():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    try:
        tok = transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B-Instruct", local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not cached")
    torch.manual_seed(0)
    config = transformers.AutoConfig.for_model("qwen2", vocab_size=len(tok), hidden_size=64, intermediate_size=128,
                                               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    model = transformers.AutoModelForCausalLM.from_config(config).eval()
    result = run_arc.arc_accuracy(model, tok, "cpu", items=items(), batch_size=4)
    assert result["n"] == 10 and 0 <= result["accuracy"] <= 1 and len(result["picks"]) == 10
    assert all(0 <= p < 5 for p in result["picks"].values())
