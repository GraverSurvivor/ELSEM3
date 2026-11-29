# Person 4 Compression Methods: Remaining Work Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Finish everything in `Person_4_Methods.pdf` that is not yet true on `main`: three correctness gaps, the "Done when" matrix, GPTQ (PR D2), and the GPU runs.

**Architecture:** The `Method` interface (`src/quant/methods/`) already carries HQQ, RTN and bitsandbytes through repair, kit, publish and compare. Fixes go first on their own branch; GPTQ is a new self-contained quantizer that writes HQQ's container, then registers as one more method.

**Tech Stack:** Python, PyTorch, transformers, hqq 0.2.8.post1, bitsandbytes 0.50.2, datasets, pytest, Gradio.

**Spec:** `Person_4_Methods.pdf` (3 pages, uploaded to the session; not in the repo). Contracts: `docs/CONTRACTS.md` C8, C9. `FairGate_v2_Overview.pdf` and `docs/handover/`, which the spec names, are not in the repo.

## Status on `main` (a1ae40f), checked 2026-11-28

Local suite: 855 passed, 0 skipped (Python 3.14, transformers 5.17; Colab is locked to transformers 5.0.0).

| Spec item | State |
|---|---|
| Day 1 foundation (interface, HQQ behind it, bit-identical test) | Done (#66) |
| D1 RTN, bnb_nf4, bnb_int8, `module_nbytes`, skip tests, Colab cell | Done (#67). Colab check not recorded |
| D2 GPTQ | **Not started** (Tasks 5-7) |
| D3 `load_repaired`, backend, kit, publish, old patches | Done (#68), except GPT-2 in the kit (Task 1) |
| D4 Compare methods, screen, Method choice | Done (#69), except bf16 for overflow (Task 3) |
| Done when: identical logits for every method on Qwen2 and GPT-2 | Partly tested (Task 4) |
| Done when: `test_streaming.py`, `test_hub_publish.py` pass unchanged | Done |
| Done when: `check_reproduction` PASS on Colab | **Not recorded** (Task 9) |
| Trap: shapes must divide by 64 | **Not handled**: raw `AssertionError` (Task 2) |
| GPU runs | **Not recorded** (Task 10). bnb cannot be repaired today (Task 8) |

## Global Constraints

- HQQ stays byte-identical: `python -m src.eval.check_reproduction` says PASS on Colab.
- `tests/quant/test_streaming.py`, `tests/product/test_hub_publish.py`, `tests/product/test_v1_unchanged.py` pass unchanged.
- Old patches (no `method`, no `module_bits`) behave exactly as now.
- Never requantize to revert; put the displaced object back.
- Never offer HQQ 5- or 6-bit.
- All methods in one comparison use one compute dtype: fp16 on a T4; bf16 for every condition when a model overflows.
- GPTQ calibration is 128 neutral passages of 512 tokens. Never BBQ.
- GPTQ: damping 1%, column by column, groups of 64, one decoder block at a time, bits (3, 4), restored (4, 8), models up to 4B.
- `meta` in a published model holds plain types and tensors only (`qmodel.pt` is read with `weights_only=True`).
- Branches: `v2-methods/fixes`, `v2-methods/d2-gptq`, `v2-methods/bnb-repair`; PR into `main`. Open a PR only when asked.
- Before each PR: `python -m pytest -q -rs` (about 11 minutes here) with 0 failures.

## Review Focus

- A GPT-2 style patch in the kit: parts are compressed and restored as in the pipeline, never silently left 16-bit (Task 1).
- A model with a layer shape not divisible by 64: compresses, keeps that layer at 16-bit, says so (Task 2).
- A model that overflows fp16 in a comparison: all conditions rerun in bf16, or a plain refusal on a T4; never a mixed table (Task 3).
- Ship rebuilds with `streaming=True` (`studio.py` `rebuild_repair`): a GPTQ repair must rebuild there (Task 7).
- GPTQ calibration data unavailable (offline, dataset moved): a plain error naming the dataset, never another text source silently (Task 6).

---

## Branch `v2-methods/fixes`

### Task 1: The repair kit rebuilds GPT-2 style models correctly

Reproduced: for a tiny GPT-2 patch, `kit_files/fairgate.py` leaves every `Conv1D` layer uncompressed, ignores the patch's parts without an error, and its logits differ from the pipeline's by about 0.1. `save` also writes an HQQ model that cannot be loaded back.

**Files:** Modify `src/product/kit_files/fairgate.py` (`load_repaired`, the `save` command). Test `tests/product/test_methods_chain.py`.

**Interfaces:** Produces `linearize_conv1d(model) -> int` inside the kit (copy of `src/quant/hqq_quantizer.linearize_conv1d`; the kit imports nothing from `src`). `load_repaired` keeps its signature.

- [ ] **Step 1: Failing tests.** `test_the_kit_compresses_gpt2_conv1d_layers[hqq|rtn]`: parts `transformer.h.0.attn.c_attn` (module_bits 4) and `transformer.h.1.mlp.c_proj` (8); every `HQQLinear` in the pipeline model has an equal `HQQLinear` in the kit model (`torch.equal(a.dequantize(), b.dequantize())`), and the two parts report 4 and 8. `test_the_kit_refuses_to_save_a_gpt2_hqq_model`: `main(["--patch", p, "save", folder])` raises `SystemExit` matching "GPT-2 style", and no `qmodel.pt` exists.
- [ ] **Step 2:** `python -m pytest tests/product/test_methods_chain.py -q -k gpt2`; expect FAIL.
- [ ] **Step 3:** Call `linearize_conv1d` before the HQQ loop (HQQ family only; bitsandbytes handles `Conv1D` itself). Refuse `save` for HQQ family when `model.config.model_type` is in `("gpt2", "gpt_bigcode", "imagegpt")` or a layer was linearized, pointing to `serve` and `chat`.
- [ ] **Step 4:** Rerun; expect PASS, including the existing Qwen2 kit tests.
- [ ] **Step 5:** Commit `fix: the repair kit compresses GPT-2 style layers and refuses an unloadable save`.

### Task 2: Shapes that don't divide by the group size stay 16-bit, and say so

HQQ asserts `weight.numel() % 64 == 0`. Shapes where only `in_features % 64 != 0` already work (groups cross rows) and must not change.

**Files:** Modify `src/quant/hqq_quantizer.py`, `src/quant/streaming.py`, `src/quant/methods/hqq.py`, `src/product/kit_files/fairgate.py`, `src/product/torch_backend.py` (load message). Test `tests/quant/test_group_size.py` (new).

**Interfaces:** Produces `unquantizable(model, group_size: int = 64) -> list[str]` in `hqq_quantizer` (linear layers except `lm_head` with `numel % group_size != 0`). `quantize_in_place(...) -> list[str]` returns the kept paths. `HQQMethod.restore` returns the plain 16-bit linear for such a shape.

- [ ] **Step 1: Failing tests** on a tiny Qwen2 with `hidden_size=68, num_attention_heads=4, intermediate_size=128` (so `q_proj` fails and `gate_proj` passes):
  - `quantize_in_place` returns a list containing `model.layers.0.self_attn.q_proj`; that module is `nn.Linear` at fp16 and `gate_proj` is `HQQLinear`.
  - `load_streaming` and the kit's `load_repaired` give the same module types.
  - `SwapRegistry.commit` then `revert` on the kept path restores the same object; `deployed_overhead_bytes() == 0` while committed.
  - `HQQMethod().can_publish(model)` is non-empty and contains "divide".
  - `TorchBackend(device="cpu", streaming=False).load_compressed(folder)` contains "kept at 16-bit".
- [ ] **Step 2:** Run; expect `AssertionError: group_size should be divisble`.
- [ ] **Step 3:** In `quantize_in_place`, replace the listed modules with `nn.Identity()`, quantize, put the originals back on the device at the compute dtype. Skip them the same way in streaming and the kit.
- [ ] **Step 4:** Run the new file plus `tests/quant/test_methods.py tests/quant/test_streaming.py`; expect PASS.
- [ ] **Step 5:** Commit `fix: layers whose shape doesn't divide by 64 stay 16-bit`.

### Task 3: Compare methods handles fp16 overflow

**Files:** Modify `src/product/compare_methods.py`. Test `tests/product/test_compare_methods.py`.

**Interfaces:** `CompareBackend` gains `dtype: str`, `can_use_bf16() -> bool`, `use_dtype(dtype: str) -> None` (same meaning as on `TorchBackend`, which `TorchCompareBackend` passes to every `TorchBackend` it builds). `comparison.json` gains `"dtype": "fp16" | "bf16"`.

- [ ] **Step 1: Failing tests** with a `StandInBackend` subclass that raises `PrecisionError` for `("rtn", 3)` while `dtype == "fp16"`:
  - `can_use_bf16() is True`: `report["dtype"] == "bf16"`, the original is asked twice, every row is `ok`, and no row's numbers come from the fp16 pass.
  - `can_use_bf16() is False`: that row is `failed` with a reason containing "bf16", others are `ok`, `report["dtype"] == "fp16"`.
  - The same two cases when the original itself overflows (second case: the run fails on `score_original` with that reason).
- [ ] **Step 2:** Run; expect FAIL on the missing `dtype`.
- [ ] **Step 3:** In `run`, on the first `PrecisionError`, if bf16 is allowed, discard all rows and picks, `use_dtype("bf16")`, and start again from the original (once only). Show the dtype in `summary_line` when it is bf16.
- [ ] **Step 4:** `python -m pytest tests/product -q -k compare`; expect PASS.
- [ ] **Step 5:** Add the `dtype` key to C9 in `docs/CONTRACTS.md`, tell Person 3, commit.

### Task 4: The "Done when" matrix as one test

**Files:** Create `tests/quant/test_done_when.py`.

**Interfaces:** Consumes `save_tiny`, `needs_bnb`, `get_method`, `SwapRegistry`, `load_repaired`, and Task 1's kit.

- [ ] **Step 1:** Parametrize `kind in (qwen2, gpt2)` × `(hqq 3/8, rtn 3/8, bnb_nf4 4/16, bnb_int8 8/16)`; bnb cases marked `needs_bnb`. Each case: compress; commit two parts through `SwapRegistry`; assert `deployed_overhead_bytes() > 0` and equal to the sum of `method.nbytes` differences; save; load; assert `torch.equal` logits against the registry's model. Save/load means: bitsandbytes `save_pretrained` + `from_pretrained`; HQQ family on Qwen2 `save_quantized` + `from_quantized`; HQQ family on GPT-2 the patch file + `load_repaired` (HQQ's loader cannot rebuild `Conv1D` models).
- [ ] **Step 2:** `python -m pytest tests/quant/test_done_when.py -q -rs`; expect PASS. A failure is a real bug: debug it before going on.
- [ ] **Step 3:** Add the file to the Colab command in `RUNBOOK.md`, run the whole suite, commit.

---

## Branch `v2-methods/d2-gptq` (after `fixes` is merged; the spec's cut: drop this second if late)

### Task 5: The GPTQ layer quantizer

**Files:** Create `src/quant/gptq.py`, `tests/quant/test_gptq.py`. `gptq.py` imports only torch, hqq, transformers and datasets (it ships in the kit, Task 7).

**Interfaces:** Produces
- `gptq_codes(weight: Tensor, hessian: Tensor, nbits: int, group_size: int = 64, damping: float = 0.01, dtype=torch.float16) -> tuple[Tensor, Tensor, Tensor]`: codes `(out*in/group_size, group_size)`, stored scale `(.., 1)` (HQQ's inverted scale, already in `dtype`), zero `(.., 1)`.
- `to_hqq_linear(linear: nn.Linear, codes, scale, zero, nbits: int, group_size: int, dtype, device: str) -> HQQLinear`.

- [ ] **Step 1: Failing tests.**
  - `test_with_a_diagonal_hessian_gptq_equals_rtn[3|4]`: `H = eye(128)` leaves nothing to compensate, so fewer than 1% of `to_hqq_linear(...).dequantize()` weights differ from the RTN part's by more than 0.05 of a quantization step (fp16 storage of the scale only, as in `test_methods_chain.py`).
  - `test_gptq_beats_rtn_on_held_out_inputs[3|4]`: correlated inputs (`X = randn(4096, 16) @ randn(16, 128) + 0.1*randn(4096, 128)`), Hessian from the first half, `((X2 @ (W - Q).T)**2).mean()` smaller for GPTQ than RTN.
  - `test_the_container_is_hqqs`: `meta` keys equal an RTN `HQQLinear`'s; `state_dict` survives `torch.load(weights_only=True)`; reload gives identical output.
  - `test_a_dead_input_column_is_handled`: a zero column in `X` gives finite codes.
- [ ] **Step 2:** Run; expect import failure.
- [ ] **Step 3:** Implement. The algorithm:

```
H[dead, dead] = 1 and W[:, dead] = 0, where dead = diag(H) == 0
H += damping * mean(diag(H)) * I
U = cholesky(cholesky_inverse(cholesky(H)), upper=True)
for j in range(in_features):
    if j % group_size == 0:      # per row, from the weights as updated so far
        lo, hi = min / max of W[:, j:j+group_size]
        s = (2**nbits - 1) / (hi - lo)   (s = 1 where hi - lo <= 1e-4; s <= 2e4)
        z = -lo * s ; stored = (1 / s).to(dtype) ; z = z.to(dtype)
    q = round(W[:, j] / stored + z).clamp(0, 2**nbits - 1)
    err = (W[:, j] - (q - z) * stored) / U[j, j]
    W[:, j+1:] -= err[:, None] * U[j, j+1:][None, :]
```
  Work in float32 (float64 for the Cholesky). `to_hqq_linear` builds an `HQQLinear` with the optimiser off, then replaces `W_q` (via `Quantizer.pack[meta["packing"]]`) and `meta["scale"]`, `meta["zero"]`.
- [ ] **Step 4:** Run; expect PASS. **Step 5:** Commit.

### Task 6: Calibration and block-by-block quantization

**Files:** Modify `src/quant/gptq.py`, `tests/quant/test_gptq.py`.

**Interfaces:** Produces
- `CALIBRATION = {"dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1", "split": "train", "revision": <commit sha, looked up on the Hub and pinned here>, "passages": 128, "tokens": 512, "seed": 0}`
- `calibration_batches(tokenizer, spec: dict = CALIBRATION, texts: list[str] | None = None) -> list[Tensor]` (`texts` is for tests, so they need no network).
- `quantize_model_gptq(model, layers_path: str, batches, nbits: int, device: str, dtype, group_size: int = 64) -> dict` with keys `"gptq"`, `"rtn_fallback"` (paths).
- `class CalibrationError(RuntimeError)`, `class OverflowInCalibration(RuntimeError)`.

- [ ] **Step 1: Failing tests** on tiny Qwen2 and (after `linearize_conv1d`) GPT-2:
  - 128 batches of 512 ids from the given texts; same seed gives the same batches; no source string in `gptq.py` contains `bbq`.
  - Every linear but `lm_head` ends as `HQQLinear`; two runs give identical `W_q`.
  - Mean squared logit error against the fp16 model on held-out text is lower than RTN's.
  - `save_quantized` then `from_quantized` (Qwen2) gives identical logits.
  - A block patched to output `inf` raises `OverflowInCalibration` naming the layer.
  - An unreachable dataset raises `CalibrationError` naming it.
  - A layer with `in_features % 64 != 0` is listed in `rtn_fallback`; one with `numel % 64 != 0` stays 16-bit (Task 2).
- [ ] **Step 2:** Run; expect FAIL.
- [ ] **Step 3:** Capture the first block's inputs and keyword arguments with a forward pre-hook. For each block: move it to the device, accumulate `H += 2 * X.T @ X / n_rows` per linear with hooks, quantize each with Task 5, rerun the block to get the next block's inputs, keep activations on the CPU. Linears outside the blocks get RTN. Check activations with `torch.isfinite`.
- [ ] **Step 4:** Run; expect PASS. **Step 5:** Commit.

### Task 7: GPTQ as a method, through the whole chain

**Files:** Modify `src/quant/methods/__init__.py` (register, add to `GROUPED`); create `src/quant/methods/gptq.py`; modify `src/quant/repaired.py`, `src/product/{torch_backend,compare_methods,byom,fast_repair,repair_kit,kit_files/fairgate.py}`; tests `test_gptq.py`, `test_methods_chain.py`, `test_done_when.py`, `test_compare_methods.py`, `test_compare_jobs.py`.

**Interfaces:** `GPTQMethod(HQQMethod)`: `name="gptq"`, `label="GPTQ"`, `bits=(3, 4)`, inherited `restore_bits`, `restore`, `can_publish`; `load(..., streaming=False, revision=None, calibration: dict | None = None)` accepts `streaming=True` and takes the same block-by-block path. `MAX_PARAMS = 4_000_000_000`. A GPTQ patch's `base` carries `"calibration": CALIBRATION | {"layers_path": ...}` and `load_repaired` passes it to `load`.

- [ ] **Step 1: Failing tests.**
  - `load_repaired(gptq_patch, "cpu")` equals the registry-repaired model, with `streaming=True` and `False`.
  - The kit zip for a GPTQ patch holds `gptq.py`; the kit rebuilds the same `HQQLinear` weights; its README install line adds `datasets`.
  - `TorchBackend(method="gptq").preflight` raises `TooBigError` mentioning "4B" for a config over the limit, before any download.
  - `parse_methods("gptq:3,gptq:4")` works; `repair_refusal("gptq", 3) == ""`; `byom.check_method("gptq") == "gptq"`.
  - `fast_repair`'s patch for `method="gptq"` records the calibration source.
  - Add `gptq` rows to Task 4's matrix.
  - Replace `"gptq-4"` as the unknown-id example in `test_compare_methods.py:210` and `test_compare_jobs.py:140` with `"awq-4"`.
- [ ] **Step 2:** Run; expect FAIL. **Step 3:** Implement, adding `("gptq", 3), ("gptq", 4)` to `OFFERED`, `REPAIRABLE`, `StandInBackend.DAMAGE` (0.20, 0.06), `byom.METHODS`, and mapping `OverflowInCalibration` to `PrecisionError` so the bf16 rerun applies.
- [ ] **Step 4:** Whole suite; expect 0 failures.
- [ ] **Step 5:** Update C8/C9 in `docs/CONTRACTS.md`, the Person 4 sections of `RUNBOOK.md`, and `CLAUDE.md`; commit.

---

## Branch `v2-methods/bnb-repair` (needs a yes: D4 deliberately made bitsandbytes compare-only)

### Task 8: Repair a bitsandbytes NF4 model (pipeline v2)

**Files:** Modify `src/product/{compare_methods,byom,fast_repair}.py`; tests in `test_pipeline_v2.py`, `test_methods_chain.py`.

**Interfaces:** `REPAIRABLE["bnb_nf4"] = (4,)`, allowed only with `--pipeline v2` (v1 restores to 8-bit; `strategies.py` already reads `backend.restore_bits`). The patch has `nbits=16`. int8 stays compare-only.

- [ ] **Step 1: Failing tests** (`needs_bnb`): a v2 run on tiny Qwen2 with `method="bnb_nf4"` writes a patch with `nbits == 16`, the budget is respected in measured bytes, and `load_repaired(patch)` equals the repaired model. `FastRepairConfig(method="bnb_nf4", pipeline="v1")` raises a plain-words `ValueError`. `rebuild_repair` (streaming=True) works for the patch: `load_repaired` falls back to a whole load for `restores_on_load` methods.
- [ ] **Step 2-4:** Fail, implement, pass. **Step 5:** Update C9 and commit.

---

## GPU runs (you run these on a Colab T4)

### Task 9: Verify on Colab

- [ ] `pip install -q bitsandbytes`, then `python -m pytest tests/quant tests/product/test_methods_chain.py tests/product/test_hub_publish.py -q -rs`: nothing in `test_bnb.py`, `test_repaired.py`, `test_methods_chain.py`, `test_done_when.py` skipped.
- [ ] `python -m src.eval.check_reproduction`: PASS. Stop here on anything else.

### Task 10: Compare and repair

- [ ] `python -m src.product.compare_methods --model Qwen/Qwen2.5-3B-Instruct --out results/compare_qwen3b` (about 1 hour for six methods; two more with GPTQ).
- [ ] One repair per method on Qwen2.5-1.5B: `python -m src.product.fast_repair --model Qwen/Qwen2.5-1.5B-Instruct --method <hqq|rtn|gptq> --out results/repair_1p5b_<method>`; bnb_nf4 with `--pipeline v2` if Task 8 landed.
- [ ] Copy the folders to Drive (`results/` is not committed) and send the numbers to the team.
