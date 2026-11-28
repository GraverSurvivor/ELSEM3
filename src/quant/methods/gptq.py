"""GPTQ behind the `Method` interface. The algorithm is `src/quant/gptq.py`; its result is HQQ's container,
so everything else (restoring parts at 4 or 8 bits with HQQ, measuring, publishing) is HQQ's.

GPTQ needs the whole 16-bit model in system memory while it calibrates (only one decoder block at a time
goes to the GPU), so it is limited to models a free T4 machine holds."""

from __future__ import annotations

from src.quant.methods.hqq import HQQMethod, dtype_name, torch_dtype

MAX_PARAMS = 4_000_000_000  # "4B" on a T4


def too_big_reason(n_params: int) -> str:
    """"" if GPTQ takes a model of `n_params` weights, else why not, in plain words."""
    if n_params <= MAX_PARAMS:
        return ""
    return (f"GPTQ is limited to models up to about 4B parameters here (this one has {n_params / 1e9:.1f}B): it "
            "calibrates with the whole 16-bit model in memory. Choose HQQ or RTN for a model this size.")


class GPTQMethod(HQQMethod):
    name = "gptq"
    label = "GPTQ"
    bits = (3, 4)

    def load(self, model_id: str, nbits: int, device: str, dtype, streaming: bool = False,
             revision: str | None = None, calibration: dict | None = None):
        """(model, tokenizer). `streaming` changes nothing: GPTQ always builds block by block. `calibration`
        is a patch's record of its calibration text (and where the decoder blocks are)."""
        if nbits not in self.bits:
            raise ValueError(f"{self.label} compresses to {list(self.bits)} bits, not {nbits}.")
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        from src.eval.option_scorer import prepare_tokenizer
        from src.models.adapter import adapter_for_model, meta_model
        from src.quant import gptq
        from src.quant.hqq_quantizer import linearize_conv1d

        shell = meta_model(AutoConfig.from_pretrained(model_id, revision=revision))  # counts without memory
        reason = too_big_reason(sum(p.numel() for p in {id(p): p for p in shell.parameters()}.values()))
        if reason:
            raise ValueError(reason)
        tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(model_id, revision=revision))
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch_dtype(dtype_name(dtype)), revision=revision)
        model.eval()
        spec = {**gptq.CALIBRATION, **(calibration or {})}
        linearize_conv1d(model)
        layers_path = spec.get("layers_path") or adapter_for_model(model).layers_path
        gptq.quantize_model_gptq(model, layers_path, gptq.calibration_batches(tokenizer, spec), nbits, device,
                                 torch_dtype(dtype), group_size=self.group_size)
        return model, tokenizer
