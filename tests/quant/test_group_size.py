"""A layer whose weight count doesn't divide by the group size (64) stays 16-bit, and the run says so.

HQQ can't pack such a weight (it asserts `numel % group_size == 0`), which used to stop the whole run with
a raw AssertionError. The tiny model here has both kinds: its 68 x 68 attention projections don't divide,
its 128 x 68 MLP projections do."""

import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hqq")
import torch.nn as nn  # noqa: E402
from hqq.core.quantize import HQQLinear  # noqa: E402

from src.quant.hqq_quantizer import quantize_in_place, unquantizable  # noqa: E402
from src.quant.methods import get_method  # noqa: E402
from src.quant.module_swap import SwapRegistry, get_module_by_path  # noqa: E402
from src.quant.streaming import load_streaming  # noqa: E402
from src.quant.weight_source import CheckpointWeightSource  # noqa: E402
from tests.quant.tiny_models import tiny_tokenizer  # noqa: E402

KEPT = "model.layers.0.self_attn.q_proj"
PACKED = "model.layers.0.mlp.gate_proj"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    from transformers import AutoModelForCausalLM, Qwen2Config

    path = tmp_path_factory.mktemp("odd")
    tok = tiny_tokenizer()
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tok), hidden_size=68, intermediate_size=128, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=2048,
                         tie_word_embeddings=False, eos_token_id=tok.eos_token_id,
                         pad_token_id=tok.eos_token_id, bos_token_id=tok.eos_token_id)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)
    tok.save_pretrained(path)
    return path


def load_16bit(folder):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(str(folder), dtype=torch.float16)


def compressed(folder):
    model = load_16bit(folder)
    kept = quantize_in_place(model, nbits=3, compute_dtype=torch.float16, device="cpu")
    return model.eval(), kept


def logits(model):
    with torch.no_grad():
        return model(input_ids=torch.arange(1, 9).unsqueeze(0)).logits


def kinds(model):
    return {name: type(module).__name__ for name, module in model.named_modules()
            if isinstance(module, (nn.Linear, HQQLinear))}


def test_the_layers_that_cannot_be_packed_are_named(folder):
    found = unquantizable(load_16bit(folder), 64)
    assert KEPT in found and PACKED not in found and "lm_head" not in found


def test_those_layers_stay_16_bit_and_the_rest_are_compressed(folder):
    model, kept = compressed(folder)
    assert KEPT in kept and PACKED not in kept
    layer = get_module_by_path(model, KEPT)
    assert type(layer) is nn.Linear and layer.weight.dtype == torch.float16
    assert torch.equal(layer.weight, get_module_by_path(load_16bit(folder), KEPT).weight)
    assert isinstance(get_module_by_path(model, PACKED), HQQLinear)
    assert torch.isfinite(logits(model)).all()


def test_layer_by_layer_building_and_the_kit_keep_the_same_layers(folder):
    model, _ = compressed(folder)
    streamed, _ = load_streaming(str(folder), 3, device="cpu")
    assert kinds(streamed) == kinds(model)
    assert torch.equal(logits(streamed), logits(model))
    spec = importlib.util.spec_from_file_location("kit_odd", Path("src/product/kit_files/fairgate.py"))
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    patch = {"model_id": str(folder), "modules": [PACKED, KEPT], "nbits": 8, "base": {"method": "hqq", "nbits": 3}}
    built = kit.load_repaired(patch, "cpu")[0]
    assert kinds(built) == kinds(model)
    patch_file = Path(folder) / "patch.json"
    patch_file.write_text(json.dumps(patch), encoding="utf-8")
    with pytest.raises(SystemExit, match="stayed 16-bit"):
        kit.main(["--patch", str(patch_file), "save", str(Path(folder) / "saved")])


def test_restoring_a_kept_layer_costs_nothing_and_reverts_exactly(folder):
    model, _ = compressed(folder)
    registry = SwapRegistry(model, CheckpointWeightSource(str(folder)), device="cpu")
    before, answer = get_module_by_path(model, KEPT), logits(model)
    registry.commit(KEPT, 8)
    assert type(get_module_by_path(model, KEPT)) is nn.Linear
    assert registry.deployed_overhead_bytes() == 0
    assert torch.equal(logits(model), answer)
    registry.revert(KEPT)
    assert get_module_by_path(model, KEPT) is before


@pytest.mark.parametrize("name", ["hqq", "rtn"])
def test_such_a_model_is_not_publishable_and_says_why(folder, name):
    model, _ = compressed(folder)
    assert "divide" in get_method(name).can_publish(model)


def test_the_backend_says_which_layers_stayed_16_bit(folder):
    from src.product.torch_backend import TorchBackend

    backend = TorchBackend(device="cpu", streaming=False)
    note = backend.load_compressed(str(folder))
    assert note.startswith("HQQ 3-bit, group 64, fp16 compute") and "kept at 16-bit" in note
