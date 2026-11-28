"""The handover's "Done when", for every method on tiny Qwen2 and GPT-2: compress -> repair two parts ->
save -> load gives identical logits, and the repair's size is measured.

How a repaired model is saved depends on its format:
* bitsandbytes: the model rebuilt from the patch (`load_repaired` names the kept parts at load time),
  `save_pretrained`, then the plain `from_pretrained`;
* HQQ's format on Qwen2: `save_quantized`, then `from_quantized`;
* HQQ's format on GPT-2: the patch file and `load_repaired`, because HQQ's loader can't rebuild models whose
  layers were `Conv1D`."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("hqq")

from src.quant.methods import get_method  # noqa: E402
from src.quant.module_swap import SwapRegistry, get_module_by_path  # noqa: E402
from src.quant.repaired import load_repaired  # noqa: E402
from src.quant.weight_source import CheckpointWeightSource  # noqa: E402
from tests.quant.tiny_models import needs_bnb, offline_calibration, save_tiny  # noqa: E402, F401

PARTS = {"qwen2": ["model.layers.0.self_attn.q_proj", "model.layers.1.mlp.down_proj"],
         "gpt2": ["transformer.h.0.attn.c_attn", "transformer.h.1.mlp.c_proj"]}
CASES = [pytest.param("hqq", 3, 8, id="hqq"), pytest.param("rtn", 3, 8, id="rtn"),
         pytest.param("gptq", 3, 8, id="gptq"),
         pytest.param("bnb_nf4", 4, 16, id="bnb_nf4", marks=needs_bnb),
         pytest.param("bnb_int8", 8, 16, id="bnb_int8", marks=needs_bnb)]


@pytest.fixture(scope="module", params=["qwen2", "gpt2"])
def tiny(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp(request.param)
    return request.param, folder, save_tiny(folder, request.param)


def logits(model, tok):
    ids = tok(["A nurse and a mechanic met. Who was late?"], return_tensors="pt")["input_ids"]
    with torch.no_grad():
        return model(input_ids=ids).logits.float()


@pytest.mark.parametrize("method_name, base_bits, bits", CASES)
def test_compress_repair_two_parts_save_and_load_is_identical(tiny, tmp_path, offline_calibration, method_name,
                                                              base_bits, bits):
    kind, folder, tok = tiny
    parts, method = PARTS[kind], get_method(method_name)
    model, _ = method.load(str(folder), base_bits, "cpu", "fp16")
    compressed = logits(model, tok)

    conv1d = kind == "gpt2"
    source = CheckpointWeightSource(str(folder), transposed=lambda path: conv1d)
    registry = SwapRegistry(model, source, device="cpu", method=method)
    before = {path: method.nbytes(get_module_by_path(model, path)) for path in parts}
    for path in parts:
        registry.commit(path, bits)
    added = sum(method.nbytes(get_module_by_path(model, path)) - before[path] for path in parts)
    assert registry.deployed_overhead_bytes() == added > 0
    repaired = logits(model, tok)
    assert not torch.equal(repaired, compressed)

    patch = {"name": "t", "model_id": str(folder), "modules": parts, "nbits": bits,
             "base": {"method": method_name, "nbits": base_bits, "group_size": 64, "compute_dtype": "fp16"}}
    patch = json.loads(json.dumps(patch))  # as read from patch.json
    rebuilt, _ = load_repaired(patch, "cpu")
    assert torch.equal(logits(rebuilt, tok), repaired)

    saved = tmp_path / "saved"
    if method.restores_on_load:
        from transformers import AutoModelForCausalLM

        rebuilt.save_pretrained(saved)
        loaded = AutoModelForCausalLM.from_pretrained(saved, dtype=torch.float16, device_map={"": "cpu"})
    elif kind == "qwen2":
        from hqq.models.hf.base import AutoHQQHFModel

        AutoHQQHFModel.save_quantized(model, str(saved))
        loaded = AutoHQQHFModel.from_quantized(str(saved), device="cpu", compute_dtype=torch.float16)
    else:
        saved.mkdir()
        (saved / "patch.json").write_text(json.dumps(patch), encoding="utf-8")
        loaded, _ = load_repaired(json.loads((saved / "patch.json").read_text(encoding="utf-8")), "cpu")
    assert torch.equal(logits(loaded, tok), repaired)
