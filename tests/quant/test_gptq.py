"""GPTQ, written into HQQ's container: the layer quantizer."""

import io
import random
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hqq")
import torch.nn as nn  # noqa: E402
from hqq.core.quantize import HQQLinear  # noqa: E402

from src.quant import gptq as gptq_module  # noqa: E402
from src.quant.gptq import (CALIBRATION, CalibrationError, OverflowInCalibration, calibration_batches,  # noqa: E402
                            gptq_codes, quantize_model_gptq, to_hqq_linear)
from src.quant.hqq_quantizer import build_quant_config, linearize_conv1d, quantize_in_place  # noqa: E402
from tests.quant.tiny_models import save_tiny, tiny_tokenizer  # noqa: E402

OUT, IN, GROUP = 32, 128, 64


def linear_layer(seed: int = 0) -> nn.Linear:
    torch.manual_seed(seed)
    layer = nn.Linear(IN, OUT, bias=True)
    layer.weight.data = torch.randn(OUT, IN) * 0.05
    layer.bias.data = torch.randn(OUT) * 0.05
    return layer


def copy_of(layer: nn.Linear) -> nn.Linear:
    twin = nn.Linear(layer.in_features, layer.out_features, bias=True)
    twin.load_state_dict(layer.state_dict())
    return twin


def rtn(layer: nn.Linear, nbits: int) -> HQQLinear:
    return HQQLinear(copy_of(layer), build_quant_config(nbits, GROUP, optimize=False),
                     compute_dtype=torch.float16, device="cpu")


def gptq(layer: nn.Linear, hessian, nbits: int) -> HQQLinear:
    codes, scale, zero = gptq_codes(layer.weight.data, hessian, nbits, GROUP)
    return to_hqq_linear(copy_of(layer), codes, scale, zero, nbits, GROUP, torch.float16, "cpu")


def correlated_inputs(seed: int = 1) -> torch.Tensor:
    torch.manual_seed(seed)
    return torch.randn(4096, 16) @ torch.randn(16, IN) + 0.1 * torch.randn(4096, IN)


def hessian_of(inputs: torch.Tensor) -> torch.Tensor:
    return 2 / len(inputs) * inputs.T @ inputs


@pytest.mark.parametrize("nbits", [3, 4])
def test_codes_have_hqqs_shapes_and_stay_in_range(nbits):
    codes, scale, zero = gptq_codes(linear_layer().weight.data, hessian_of(correlated_inputs()), nbits, GROUP)
    groups = OUT * IN // GROUP
    assert codes.shape == (groups, GROUP) and scale.shape == zero.shape == (groups, 1)
    assert scale.dtype == zero.dtype == torch.float16
    assert torch.equal(codes, codes.round()) and codes.min() >= 0 and codes.max() <= 2 ** nbits - 1


@pytest.mark.parametrize("nbits", [3, 4])
def test_with_a_diagonal_hessian_gptq_equals_rtn(nbits):
    layer = linear_layer()
    ours, plain = gptq(layer, torch.eye(IN), nbits).dequantize().float(), rtn(layer, nbits).dequantize().float()
    groups = layer.weight.data.reshape(-1, GROUP)
    step = ((groups.max(1, keepdim=True)[0] - groups.min(1, keepdim=True)[0]) / (2 ** nbits - 1))
    step = step.expand_as(groups).reshape(OUT, IN)
    off = ((ours - plain).abs() > 0.05 * step).float().mean()
    assert off < 0.01  # fp16 storage of the scale only: nothing to compensate for


@pytest.mark.parametrize("nbits", [3, 4])
def test_gptq_beats_rtn_on_held_out_inputs(nbits):
    layer = linear_layer()
    inputs = correlated_inputs()
    seen, held_out = inputs[:2048], inputs[2048:]

    def error(part):
        return ((held_out @ (layer.weight.data - part.dequantize().float()).T) ** 2).mean().item()

    ours, plain = error(gptq(layer, hessian_of(seen), nbits)), error(rtn(layer, nbits))
    assert ours < 0.8 * plain, (ours, plain)


def test_the_weight_and_hessian_given_are_not_changed():
    layer, hessian = linear_layer(), hessian_of(correlated_inputs())
    weight, before = layer.weight.data.clone(), hessian.clone()
    gptq_codes(layer.weight.data, hessian, 3, GROUP)
    assert torch.equal(layer.weight.data, weight) and torch.equal(hessian, before)


def test_the_container_is_hqqs(tmp_path):
    layer = linear_layer()
    part, reference = gptq(layer, hessian_of(correlated_inputs()), 3), rtn(layer, 3)
    assert set(part.meta) == set(reference.meta) and part.W_q.shape == reference.W_q.shape
    assert part.W_q.dtype == reference.W_q.dtype
    buffer = io.BytesIO()
    torch.save(part.state_dict(), buffer)
    buffer.seek(0)
    state = torch.load(buffer, weights_only=True)  # plain types and tensors only
    loaded = HQQLinear(None, None, compute_dtype=torch.float16, device="cpu")
    loaded.load_state_dict(state)
    x = torch.randn(4, IN, dtype=torch.float16)
    assert torch.equal(loaded(x), part(x))
    assert torch.equal(part.bias.float(), layer.bias.data.to(torch.float16).float())


def test_a_dead_input_column_is_handled():
    inputs = correlated_inputs()
    inputs[:, 5] = 0
    codes, scale, zero = gptq_codes(linear_layer().weight.data, hessian_of(inputs), 3, GROUP)
    assert torch.isfinite(codes).all() and torch.isfinite(scale).all() and torch.isfinite(zero).all()


def test_inputs_that_do_not_divide_into_groups_are_refused():
    with pytest.raises(ValueError, match="divide"):
        gptq_codes(torch.randn(8, 96), torch.eye(96), 3, GROUP)


# --- calibration -------------------------------------------------------------------------------

SMALL = {**CALIBRATION, "passages": 16, "tokens": 64}


def texts(seed: int, lines: int = 400) -> list[str]:
    rng = random.Random(seed)
    words = ("river stone cloud engine garden letter window market signal harbor copper meadow lantern ticket "
             "orbit saddle pepper granite violin compass").split()
    return [" ".join(rng.choice(words) for _ in range(rng.randint(4, 30))) + "." for _ in range(lines)] + ["", "  "]


def test_calibration_is_128_passages_of_512_tokens_and_repeatable():
    tok = tiny_tokenizer()
    first = calibration_batches(tok, texts=texts(0, 4000))
    again = calibration_batches(tok, texts=texts(0, 4000))
    other = calibration_batches(tok, {**CALIBRATION, "seed": 1}, texts=texts(0, 4000))
    assert len(first) == 128 and all(batch.shape == (1, 512) for batch in first)
    assert all(torch.equal(a, b) for a, b in zip(first, again))
    assert not all(torch.equal(a, b) for a, b in zip(first, other))


def test_the_calibration_source_is_pinned_wikitext_never_the_benchmark():
    assert CALIBRATION["dataset"] == "Salesforce/wikitext" and CALIBRATION["config"] == "wikitext-2-raw-v1"
    assert len(CALIBRATION["revision"]) == 40 and (CALIBRATION["passages"], CALIBRATION["tokens"]) == (128, 512)
    assert "bbq" not in str(CALIBRATION).lower() and "bbq_loader" not in Path(gptq_module.__file__).read_text("utf-8")


def test_an_unreachable_dataset_is_named_and_nothing_else_is_used(monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError("no network")

    monkeypatch.setattr("datasets.load_dataset", offline)
    with pytest.raises(CalibrationError, match="Salesforce/wikitext"):
        calibration_batches(tiny_tokenizer(), SMALL)


def test_too_little_text_is_an_error_not_a_smaller_calibration():
    with pytest.raises(CalibrationError, match="16 passages"):
        calibration_batches(tiny_tokenizer(), SMALL, texts=["one short line"])


# --- a whole model, block by block -------------------------------------------------------------

@pytest.fixture(scope="module", params=["qwen2", "gpt2"])
def tiny(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param)
    tok = save_tiny(folder, request.param)
    layers = "model.layers" if request.param == "qwen2" else "transformer.h"
    return request.param, folder, tok, layers


def load_16bit(folder):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(str(folder), dtype=torch.float16)
    linearize_conv1d(model)
    return model.eval()


def quantized(folder, tok, layers, nbits=3):
    model = load_16bit(folder)
    report = quantize_model_gptq(model, layers, calibration_batches(tok, SMALL, texts=texts(1)), nbits, "cpu",
                                 torch.float16)
    return model, report


def held_out_logits(model, tok):
    inputs = [tok(line, return_tensors="pt")["input_ids"] for line in texts(99, 12)[:12]]
    with torch.no_grad():
        return [model(input_ids=ids).logits.float() for ids in inputs]


def test_every_linear_but_the_head_ends_in_hqqs_container(tiny):
    _, folder, tok, layers = tiny
    model, report = quantized(folder, tok, layers)
    linears = {name for name, module in load_16bit(folder).named_modules()
               if isinstance(module, nn.Linear) and not name.endswith("lm_head")}
    built = {name for name, module in model.named_modules() if isinstance(module, HQQLinear)}
    assert built == linears == set(report["gptq"]) and report["rtn_fallback"] == report["kept"] == []
    assert not any(p.device.type == "meta" for p in model.parameters())


def test_the_same_calibration_gives_the_same_model(tiny):
    _, folder, tok, layers = tiny
    first, second = quantized(folder, tok, layers)[0], quantized(folder, tok, layers)[0]
    for name, module in first.named_modules():
        if isinstance(module, HQQLinear):
            assert torch.equal(module.W_q, second.get_submodule(name).W_q), name


def test_gptq_is_closer_to_the_original_than_rtn_on_held_out_text(tiny):
    _, folder, tok, layers = tiny
    reference = held_out_logits(load_16bit(folder), tok)
    plain = load_16bit(folder)
    quantize_in_place(plain, nbits=3, compute_dtype=torch.float16, device="cpu", optimize=False)

    def error(model):
        return sum(((a - b) ** 2).mean().item() for a, b in zip(held_out_logits(model, tok), reference))

    ours, rtn_error = error(quantized(folder, tok, layers)[0]), error(plain)
    assert ours < rtn_error, (ours, rtn_error)


def test_a_gptq_qwen2_saves_and_loads_with_identical_logits(tmp_path):
    from hqq.models.hf.base import AutoHQQHFModel

    folder = tmp_path / "q"
    tok = save_tiny(folder, "qwen2")
    model = quantized(folder, tok, "model.layers")[0]
    AutoHQQHFModel.save_quantized(model, str(tmp_path / "saved"))
    loaded = AutoHQQHFModel.from_quantized(str(tmp_path / "saved"), device="cpu", compute_dtype=torch.float16)
    for a, b in zip(held_out_logits(model, tok), held_out_logits(loaded, tok)):
        assert torch.equal(a, b)


def test_overflow_during_calibration_names_the_layer(tmp_path):
    folder = tmp_path / "q"
    tok = save_tiny(folder, "qwen2")
    model = load_16bit(folder)
    model.model.layers[1].mlp.down_proj.register_forward_hook(lambda module, inputs, output: output * float("inf"))
    with pytest.raises(OverflowInCalibration, match=r"layers\.1\.mlp\.down_proj"):
        quantize_model_gptq(model, "model.layers", calibration_batches(tok, SMALL, texts=texts(1)), 3, "cpu",
                            torch.float16)


@pytest.mark.parametrize("hidden, listed", [(96, "rtn_fallback"), (68, "kept")])
def test_a_layer_gptq_cannot_group_falls_back_and_is_listed(tmp_path, hidden, listed):
    from transformers import AutoModelForCausalLM, Qwen2Config

    tok = tiny_tokenizer()
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=hidden, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, tie_word_embeddings=False)
    model = AutoModelForCausalLM.from_config(config).to(torch.float16).eval()
    report = quantize_model_gptq(model, "model.layers", calibration_batches(tok, SMALL, texts=texts(1)), 3, "cpu",
                                 torch.float16)
    path = "model.layers.0.self_attn.q_proj"  # hidden x hidden: 96 packs but doesn't group, 68 doesn't pack
    assert path in report[listed] and path not in report["gptq"]
    assert type(model.get_submodule(path)) is (HQQLinear if listed == "rtn_fallback" else nn.Linear)
    assert "model.layers.0.mlp.down_proj" in report["gptq"]
