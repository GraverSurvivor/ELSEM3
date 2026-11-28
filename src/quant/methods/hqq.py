"""HQQ behind the `Method` interface: wraps what `hqq_quantizer`, `streaming` and `module_swap`
already do, and changes none of it. HQQ 3-bit must stay byte-identical (tested)."""

from __future__ import annotations

import torch
import torch.nn as nn

from src.eval.model_loader import DTYPES
from src.quant.hqq_quantizer import DEFAULT_GROUP_SIZE


def dtype_name(dtype) -> str:
    """The `DTYPES` key ("fp16") for a name or a torch dtype."""
    if isinstance(dtype, str):
        if dtype not in DTYPES:
            raise ValueError(f"Unknown dtype {dtype!r}; expected one of {list(DTYPES)}")
        return dtype
    for name, value in DTYPES.items():
        if value == dtype:
            return name
    raise ValueError(f"Unsupported dtype {dtype!r}; expected one of {list(DTYPES)}")


def torch_dtype(dtype) -> torch.dtype:
    return DTYPES[dtype_name(dtype)]


class HQQMethod:
    name = "hqq"
    label = "HQQ"
    bits = (2, 3, 4)
    restore_bits = (4, 8)  # HQQ stores 5- and 6-bit as 8-bit, so those are not offered

    optimize = True  # HQQ's own optimiser; RTN (rtn.py) turns it off

    def __init__(self, group_size: int = DEFAULT_GROUP_SIZE) -> None:
        self.group_size = group_size

    restores_on_load = False  # parts are restored afterwards, by SwapRegistry

    def load(self, model_id: str, nbits: int, device: str, dtype, streaming: bool = False,
             revision: str | None = None):
        if nbits not in self.bits:
            raise ValueError(f"{self.label} compresses to {list(self.bits)} bits, not {nbits}.")
        if streaming:
            from src.quant.streaming import load_streaming

            return load_streaming(model_id, nbits, device=device, dtype=torch_dtype(dtype),
                                  group_size=self.group_size, optimize=self.optimize, revision=revision)
        from src.quant.hqq_quantizer import load_hqq_3bit_model

        return load_hqq_3bit_model(device=device, nbits=nbits, group_size=self.group_size,
                                   dtype=dtype_name(dtype), model_id=model_id, optimize=self.optimize,
                                   revision=revision)

    def restore(self, linear: nn.Linear, nbits: int, device: str, dtype: torch.dtype) -> nn.Module:
        if nbits not in self.restore_bits:
            raise ValueError(f"{self.label} restores parts at {list(self.restore_bits)} bits, not {nbits}.")
        from hqq.core.quantize import HQQLinear

        from src.quant.hqq_quantizer import build_quant_config, packable

        if not packable(linear.weight, self.group_size):  # it was never compressed: restoring is 16-bit
            return linear.to(device=device, dtype=dtype).requires_grad_(False)
        quant_config = build_quant_config(nbits=nbits, group_size=self.group_size, optimize=self.optimize)
        return HQQLinear(linear, quant_config=quant_config, compute_dtype=dtype, device=device)

    def nbytes(self, module: nn.Module) -> int:
        from src.quant.module_swap import module_nbytes

        return module_nbytes(module)

    def can_publish(self, model) -> str:
        # HQQ's loader rebuilds the model from its config, so a model with GPT-2 style Conv1D layers (turned
        # into Linear before quantizing) can't be loaded back: refused before anything is uploaded.
        if getattr(model.config, "model_type", "") in ("gpt2", "gpt_bigcode", "imagegpt") or any(
                type(module).__name__ == "Conv1D" for module in model.modules()):
            return ("This model's layers are GPT-2 style, which HQQ's loader can't rebuild, so it can't be "
                    "published as a ready model. Use it now (the API) or download the repair kit instead.")
        if any(type(module) is nn.Linear and not name.endswith("lm_head") for name, module in model.named_modules()):
            return (f"Some of this model's layers stayed 16-bit (their shape doesn't divide by {self.group_size}), and "
                    "HQQ's loader can't rebuild such a model. Use it now (the API) or download the repair kit instead.")
        return ""
