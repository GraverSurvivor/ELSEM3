"""HQQ 3-bit quantization of Phi-3.5-mini-Instruct.

Week 1 scope: uniform 3-bit quantization end-to-end, no mixed precision yet (that's Week 2 —
runtime module swap, which lives in `src/quant/module_swap.py`).

Uses the `hqq` library's own `AutoHQQHFModel.quantize_model` rather than transformers' native
`HqqConfig` integration in `from_pretrained`: the native path was tried first (it's what HQQ's
own README lists as preferred), but on the transformers version this project's floor pins
resolve to, it fails with `NotImplementedError: QuantizationMethod.HQQ is not available yet and
will be supported soon` — a stub inside transformers' own internal model-loading refactor
(`core_model_loading.py`), not a bug in this code. `AutoHQQHFModel` is architecture-generic (it
resolves the model class from `config.architectures`, no Phi-3-specific file needed in `hqq`
itself) and doesn't go through that broken code path.
"""

from __future__ import annotations

from hqq.core.quantize import BaseQuantizeConfig
from hqq.models.hf.base import AutoHQQHFModel
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel, PreTrainedTokenizerBase

from src.eval.model_loader import DEFAULT_DTYPE, DTYPES, MODEL_ID

DEFAULT_NBITS = 3
DEFAULT_GROUP_SIZE = 64


def build_quant_config(nbits: int, group_size: int = DEFAULT_GROUP_SIZE, optimize: bool = True) -> BaseQuantizeConfig:
    """Builds an HQQ quant config for one bit-width, applied uniformly to whatever it's given.

    `optimize=False` is plain round-to-nearest (RTN): each group of `group_size` weights is rounded
    onto the grid between its own min and max, with no HQQ optimisation and no rounded zero-point
    (HQQ rounds the zero at 4-bit; plain min-max rounding does not). The default is HQQ as before.

    Not 3-bit-specific despite this module's name/original purpose: `src/quant/module_swap.py`
    reuses this at a different `nbits` (e.g. 8) to build the promoted-precision replacement for
    a single module, not the whole model.
    """
    config = BaseQuantizeConfig(nbits=nbits, group_size=group_size)
    if not optimize:
        config["weight_quant_params"]["optimize"] = False
        config["weight_quant_params"]["round_zero"] = False
    return config


def linearize_conv1d(model) -> int:
    """GPT-2-family models store their linear layers as transformers' `Conv1D` (weight (in, out)),
    which HQQ doesn't quantize. Replaces each with the equivalent `nn.Linear` (weight transposed),
    so those layers are compressed and restorable like any other. Returns how many were replaced."""
    import torch.nn as nn

    replaced = 0
    for name, module in list(model.named_modules()):
        if type(module).__name__ != "Conv1D" or getattr(module, "weight", None) is None:
            continue
        in_features, out_features = module.weight.shape
        linear = nn.Linear(in_features, out_features, bias=module.bias is not None,
                           dtype=module.weight.dtype, device=module.weight.device)
        linear.weight.data = module.weight.data.t().contiguous()
        if module.bias is not None:
            linear.bias.data = module.bias.data
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name) if parent_name else model, child, linear)
        replaced += 1
    return replaced


def packable(weight, group_size: int) -> bool:
    """Can HQQ pack this weight? It needs the weight count to divide by the group size."""
    return not group_size or weight.numel() % group_size == 0


def unquantizable(model, group_size: int = DEFAULT_GROUP_SIZE) -> list[str]:
    """The linear layers (except the output head) HQQ can't pack: they stay 16-bit."""
    import torch.nn as nn

    return [name for name, module in model.named_modules()
            if isinstance(module, nn.Linear) and not name.endswith("lm_head")
            and not packable(module.weight, group_size)]


def quantize_in_place(model, nbits: int = DEFAULT_NBITS, group_size: int = DEFAULT_GROUP_SIZE,
                      compute_dtype=None, device: str = "cuda", optimize: bool = True) -> list[str]:
    """HQQ-quantizes every linear layer of `model` except the output head, on `device`. Layers whose weight
    count doesn't divide by `group_size` can't be packed: they stay as they are, and their paths are returned.

    HQQ's own placement assumes Llama-style `model.layers`; any other layout (`transformer.h`,
    `gpt_neox.layers`, ...) gets an explicit placement of every module on the one device, which is
    the same thing HQQ does for the standard layout. Phi-3.5 and other `model.layers` models take
    exactly the path they always did."""
    import torch.nn as nn
    from hqq.models.base import get_all_children_from_model

    linearize_conv1d(model)
    kept = {path: model.get_submodule(path) for path in unquantizable(model, group_size)}
    for path in kept:  # out of the way while HQQ walks the model, back afterwards
        parent, _, child = path.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, child, nn.Identity())
    quant_config = build_quant_config(nbits=nbits, group_size=group_size, optimize=optimize)
    standard = hasattr(getattr(model, "model", None), "layers") or hasattr(model, "layers")
    placement = device if standard else {node: device for node in get_all_children_from_model(model, [])}
    AutoHQQHFModel.quantize_model(model, quant_config=quant_config, compute_dtype=compute_dtype, device=placement)
    for path, linear in kept.items():
        parent, _, child = path.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, child,
                linear.to(device=device, dtype=compute_dtype).requires_grad_(False))
    return list(kept)


def load_hqq_3bit_model(
    device: str = "cuda",
    nbits: int = DEFAULT_NBITS,
    group_size: int = DEFAULT_GROUP_SIZE,
    dtype: str = DEFAULT_DTYPE,
    model_id: str = MODEL_ID,
    optimize: bool = True,
    revision: str | None = None,
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase]:
    """Loads Phi-3.5-mini-Instruct quantized to `nbits` (default 3-bit) via HQQ.

    Loads the raw model on CPU first, then `AutoHQQHFModel.quantize_model` patches each linear
    layer in place and moves it onto `device` as it goes — this keeps peak memory lower than
    materializing the full unquantized model on GPU before quantizing.

    `dtype` sets the *compute* dtype the quantized layers dequantize into, and it must match the
    dtype the baseline was measured at. It is not a speed knob here: Stage 3 diffs this model's
    answers against the uncompressed run to build the flipped set, so a dtype mismatch would
    book precision-driven flips as quantization damage. Defaults to the same `DEFAULT_DTYPE`
    `src/eval/model_loader.py` uses, so the compressed and uncompressed sides cannot silently
    drift apart.
    """
    if dtype not in DTYPES:
        raise ValueError(f"Unknown dtype {dtype!r}; expected one of {list(DTYPES)}")
    torch_dtype = DTYPES[dtype]

    from src.eval.option_scorer import prepare_tokenizer

    tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(model_id, revision=revision))
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, revision=revision)
    quantize_in_place(model, nbits=nbits, group_size=group_size, compute_dtype=torch_dtype, device=device,
                      optimize=optimize)

    model.eval()
    return model, tokenizer
