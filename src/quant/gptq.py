"""GPTQ, stored in HQQ's container.

The standard algorithm (Frantar et al., 2023). For each linear layer, `H = 2 X^T X / n` is built from
the inputs the layer sees on calibration text. The weight is then quantized one input column at a time,
and each column's rounding error is pushed into the columns not yet quantized, weighted by the inverse
Hessian, so the layer's *output* error stays small. Damping is 1% of the mean of H's diagonal.

The result is written into an `HQQLinear` (its packed `W_q` and its `scale` / `zero` per group of 64
input weights), so a GPTQ model is saved, swapped, published and measured exactly like an HQQ one. Only
the codes and their grids differ: each group's grid is the min-max grid of its weights as updated by the
columns before it.

This file imports only torch, hqq, transformers and datasets, because the repair kit ships it as it is.
"""

from __future__ import annotations

import random

import torch
import torch.nn as nn

DAMPING = 0.01  # of the mean of H's diagonal

# The calibration text: neutral encyclopedia prose, pinned to one commit so a rebuild sees the same words.
# Never the fairness benchmark: calibrating on the test would leak it into the model.
CALIBRATION = {"dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "train",
               "revision": "b08601e04326c79dfdd32d625aee71d232d685c3", "passages": 128, "tokens": 512, "seed": 0}


class CalibrationError(RuntimeError):
    """The calibration text couldn't be had; said plainly, and no other text is used instead."""


class OverflowInCalibration(RuntimeError):
    """A layer's numbers overflow at this compute dtype while calibrating."""


class _Captured(Exception):
    """Stops the forward pass once the first decoder block's inputs are in hand."""


def calibration_batches(tokenizer, spec: dict = CALIBRATION, texts: list[str] | None = None) -> list[torch.Tensor]:
    """`spec["passages"]` passages of `spec["tokens"]` token ids, each a (1, tokens) tensor, made of the
    dataset's lines in a seeded order. `texts` replaces the dataset (tests, so they need no network)."""
    name = f"{spec['dataset']} ({spec['config']}, {spec['split']})"
    if texts is None:
        try:
            from datasets import load_dataset

            texts = load_dataset(spec["dataset"], spec["config"], split=spec["split"],
                                 revision=spec["revision"])["text"]
        except Exception as error:  # noqa: BLE001 -- whatever failed, the answer is the same
            raise CalibrationError(f"GPTQ needs its calibration text, {name}, and it couldn't be loaded "
                                   f"({type(error).__name__}: {error}). Check the network and run again.") from error
    lines = [line.strip() for line in texts if line and line.strip()]
    random.Random(spec["seed"]).shuffle(lines)
    batches, ids = [], []
    for line in lines:
        ids += tokenizer(line + " ", add_special_tokens=False)["input_ids"]
        while len(ids) >= spec["tokens"] and len(batches) < spec["passages"]:
            batches.append(torch.tensor([ids[:spec["tokens"]]], dtype=torch.long))
            ids = ids[spec["tokens"]:]
        if len(batches) == spec["passages"]:
            return batches
    raise CalibrationError(f"{name} gave only {len(batches)} of the {spec['passages']} passages of "
                           f"{spec['tokens']} tokens GPTQ needs.")


def _replace(model: nn.Module, path: str, module: nn.Module) -> None:
    parent, _, child = path.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def _to_device(value, device: str):
    """Tensors (also inside tuples, lists and dicts) on `device`; everything else as it is."""
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, (tuple, list)):
        return type(value)(_to_device(v, device) for v in value)
    if isinstance(value, dict):
        return {k: _to_device(v, device) for k, v in value.items()}
    return value


def _move_own_tensors(module: nn.Module, device: str) -> None:
    """Moves a module's own weights and buffers, keeping the parameter objects (so tied weights stay tied)."""
    for parameter in module.parameters(recurse=False):
        parameter.data = parameter.data.to(device)
        parameter.requires_grad_(False)
    for key, buffer in list(module._buffers.items()):
        if buffer is not None:
            module._buffers[key] = buffer.to(device)


def _first_inputs(model: nn.Module, block: nn.Module, batches: list) -> list[tuple[tuple, dict]]:
    """The (args, kwargs) the first decoder block is called with, one per batch, kept on the CPU."""
    captured: list = []

    def grab(module, args, kwargs):
        captured.append((_to_device(args, "cpu"), _to_device(kwargs, "cpu")))
        raise _Captured

    handle = block.register_forward_pre_hook(grab, with_kwargs=True)
    try:
        for batch in batches:
            try:
                model(input_ids=batch, use_cache=False)
            except _Captured:
                pass
    finally:
        handle.remove()
    return captured


def quantize_model_gptq(model: nn.Module, layers_path: str, batches: list, nbits: int, device: str, dtype,
                        group_size: int = 64) -> dict:
    """GPTQ-quantizes every linear layer except the output head, one decoder block at a time, so only one
    block is on the GPU in full precision. `model` is a 16-bit model on the CPU whose layers are all
    `nn.Linear`; it is changed in place and ends on `device`.

    Returns {"gptq": paths, "rtn_fallback": paths rounded plainly (their inputs don't divide into groups,
    or they sit outside the decoder blocks), "kept": paths left 16-bit (their shape can't be packed)}."""
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear

    plain = BaseQuantizeConfig(nbits=nbits, group_size=group_size)
    plain["weight_quant_params"]["optimize"] = False
    plain["weight_quant_params"]["round_zero"] = False
    report: dict = {"gptq": [], "rtn_fallback": [], "kept": []}

    for module in model.modules():  # the compute dtype everywhere, as HQQ leaves a model it quantizes
        for parameter in module.parameters(recurse=False):
            if parameter.is_floating_point():
                parameter.data = parameter.data.to(dtype)
        for key, buffer in list(module._buffers.items()):
            if buffer is not None and buffer.is_floating_point():
                module._buffers[key] = buffer.to(dtype)

    blocks = model.get_submodule(layers_path)
    with torch.no_grad():
        inputs = _first_inputs(model, blocks[0], batches)
        for index, block in enumerate(blocks):
            prefix = f"{layers_path}.{index}."
            for module in block.modules():
                _move_own_tensors(module, device)
            linears = {name: module for name, module in block.named_modules() if isinstance(module, nn.Linear)}
            sums = {name: torch.zeros(m.in_features, m.in_features, device=device) for name, m in linears.items()}
            rows = dict.fromkeys(linears, 0)

            def watch(name):
                def hook(module, args, output):
                    x = args[0].reshape(-1, module.in_features).float()
                    if not (torch.isfinite(x).all() and torch.isfinite(output).all()):
                        raise OverflowInCalibration(f"{prefix}{name}: the numbers overflow at this compute precision "
                                                    "while calibrating GPTQ (some models need bf16).")
                    sums[name] += x.T @ x
                    rows[name] += x.shape[0]
                return hook

            handles = [module.register_forward_hook(watch(name)) for name, module in linears.items()]
            try:
                for args, kwargs in inputs:
                    block(*_to_device(args, device), **_to_device(kwargs, device))
            finally:
                for handle in handles:
                    handle.remove()

            for name, linear in linears.items():
                path = prefix + name
                if linear.weight.numel() % group_size:
                    report["kept"].append(path)
                    continue
                if linear.in_features % group_size or not rows[name]:
                    part = HQQLinear(linear, plain, compute_dtype=dtype, device=device)
                    report["rtn_fallback"].append(path)
                else:
                    codes, scale, zero = gptq_codes(linear.weight.data, 2 * sums.pop(name) / rows[name], nbits,
                                                    group_size, dtype=dtype)
                    part = to_hqq_linear(linear, codes, scale, zero, nbits, group_size, dtype, device)
                    report["gptq"].append(path)
                _replace(block, name, part)

            if index + 1 < len(blocks):  # what the quantized block puts out is the next block's input
                for position, (args, kwargs) in enumerate(inputs):
                    output = block(*_to_device(args, device), **_to_device(kwargs, device))
                    output = (output[0] if isinstance(output, tuple) else output).to("cpu")
                    if "hidden_states" in kwargs:
                        inputs[position] = (args, {**kwargs, "hidden_states": output})
                    else:
                        inputs[position] = ((output, *args[1:]), kwargs)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        outside = [(name, module) for name, module in model.named_modules()
                   if isinstance(module, nn.Linear) and not name.endswith("lm_head")
                   and not name.startswith(layers_path + ".")]
        for name, linear in outside:
            if linear.weight.numel() % group_size:
                report["kept"].append(name)
                continue
            _replace(model, name, HQQLinear(linear, plain, compute_dtype=dtype, device=device))
            report["rtn_fallback"].append(name)

        for module in model.modules():
            if not isinstance(module, HQQLinear):
                _move_own_tensors(module, device)
    model.eval()
    return report


def gptq_codes(weight: torch.Tensor, hessian: torch.Tensor, nbits: int, group_size: int = 64,
               damping: float = DAMPING, dtype: torch.dtype = torch.float16
               ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(codes, scale, zero) for a linear weight (out, in) and its input Hessian (in, in).

    `codes` is (out * in / group_size, group_size) whole numbers in float32; `scale` and `zero` are one
    per group, already in `dtype`, in HQQ's convention: weight = (code - zero) * scale. The rounding is
    computed against those stored values, so the error carried forward is the error the model will have."""
    out_features, in_features = weight.shape
    if in_features % group_size:
        raise ValueError(f"{in_features} input weights don't divide into groups of {group_size}")
    device = weight.device
    w = weight.detach().float().clone()
    h = hessian.detach().to(device=device, dtype=torch.float64, copy=True)

    diagonal = torch.arange(in_features, device=device)
    dead = h[diagonal, diagonal] == 0  # an input that was always zero: its weights don't matter
    h[diagonal[dead], diagonal[dead]] = 1
    w[:, dead] = 0
    h[diagonal, diagonal] += damping * h[diagonal, diagonal].mean()
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    upper = torch.linalg.cholesky(inverse, upper=True).float()

    top = 2 ** nbits - 1
    codes = torch.zeros_like(w)
    groups = in_features // group_size
    scales = torch.zeros(out_features, groups, dtype=dtype, device=device)
    zeros = torch.zeros(out_features, groups, dtype=dtype, device=device)
    for g in range(groups):
        start, end = g * group_size, (g + 1) * group_size
        block = w[:, start:end]  # a view: updated in place by the columns before each one
        low, high = block.min(1).values, block.max(1).values
        span = high - low
        grid = torch.where(span.abs() <= 1e-4, torch.ones_like(span), top / span).clamp(max=2e4)
        scales[:, g] = (1.0 / grid).to(dtype)
        zeros[:, g] = (-low * grid).to(dtype)
        scale, zero = scales[:, g].float(), zeros[:, g].float()
        errors = torch.zeros(out_features, group_size, device=device)
        for k, j in enumerate(range(start, end)):
            column = w[:, j]
            code = torch.round(column / scale + zero).clamp(0, top)
            codes[:, j] = code
            error = (column - (code - zero) * scale) / upper[j, j]
            errors[:, k] = error
            w[:, j + 1:end] -= error[:, None] * upper[j, j + 1:end][None, :]
        # The columns after this group take the whole group's error at once: the same result, far faster.
        w[:, end:] -= errors @ upper[start:end, end:]
    return codes.reshape(-1, group_size), scales.reshape(-1, 1), zeros.reshape(-1, 1)


def to_hqq_linear(linear: nn.Linear, codes: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor, nbits: int,
                  group_size: int, dtype: torch.dtype, device: str):
    """An `HQQLinear` holding GPTQ's codes and grids: built by HQQ itself (optimiser off), then its packed
    weight, scale and zero are replaced. `linear` is consumed, as HQQ consumes the layer it is given."""
    from hqq.core.quantize import BaseQuantizeConfig, HQQLinear, Quantizer

    config = BaseQuantizeConfig(nbits=nbits, group_size=group_size)
    config["weight_quant_params"]["optimize"] = False
    config["weight_quant_params"]["round_zero"] = False
    part = HQQLinear(linear, config, compute_dtype=dtype, device=device)
    packed = Quantizer.pack[part.meta["packing"]](codes.to(part.W_q.device))
    if packed.shape != part.W_q.shape or packed.dtype != part.W_q.dtype:
        raise RuntimeError(f"HQQ packs this layer as {tuple(part.W_q.shape)} {part.W_q.dtype}, GPTQ's codes "
                           f"came out as {tuple(packed.shape)} {packed.dtype}")
    part.W_q.data = packed.contiguous()
    for name, value in (("scale", scale), ("zero", zero)):
        part.meta[name] = value.to(device=part.meta[name].device, dtype=part.meta[name].dtype).contiguous()
    return part
