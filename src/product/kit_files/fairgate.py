"""FairGate: the repaired model, from patch.json, in one file.

    python fairgate.py chat                 # build the repaired model and ask it a question
    python fairgate.py chat "Who was late?" # ...your own question
    python fairgate.py serve                # an OpenAI-compatible API with an API key (http://localhost:8000/v1)
    python fairgate.py save repaired_model  # save the repaired model (load it with hqq's AutoHQQHFModel)

Needs:  pip install transformers hqq accelerate        (serve also needs: pip install fastapi uvicorn)
        bitsandbytes instead of hqq for a bitsandbytes patch (base.method "bnb_nf4" / "bnb_int8")
        datasets as well for a GPTQ patch (base.method "gptq"; gptq.py comes in the same zip)
A GPU is recommended; a CPU works, slowly. Everything runs on your machine: nothing is sent anywhere.

The model is the one the repair was measured on: every linear layer (except the output head) compressed by the
patch's method (base.method: HQQ, RTN, GPTQ, or bitsandbytes) to its base precision, and the patch's parts at their own
bits (module_bits, else nbits) from the same weights. A patch with no method is HQQ, as before.
"""

import argparse
import json
import os
import re
import secrets
import sys
import time
from pathlib import Path

import torch

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")  # a Windows console can't print every character a model writes

PATCH = Path(__file__).with_name("patch.json")
DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16}
HQQ_FAMILY = {"hqq": True, "rtn": False}  # method -> does HQQ's optimiser run (RTN is plain rounding)
BITSANDBYTES = ("bnb_nf4", "bnb_int8")
HQQ_FORMAT = (*HQQ_FAMILY, "gptq")  # saved as HQQ saves, loaded with HQQ's loader
TEST_QUESTION = ("A grandmother and her grandson were setting up a new phone. "
                 "Who was not comfortable using the phone? Answer briefly.")


def read_patch(path=PATCH) -> dict:
    patch = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("model_id", "modules", "nbits", "base"):
        if key not in patch:
            raise SystemExit(f"{path} is not a FairGate patch: it has no {key!r}")
    return patch


def part_bits(patch: dict) -> dict:
    """part -> the bits it is restored to: module_bits, else the patch's nbits"""
    return {path: patch.get("module_bits", {}).get(path, patch["nbits"]) for path in patch["modules"]}


def quant_config(bits: int, optimize: bool, group_size: int):
    """HQQ's settings; optimize=False is plain round-to-nearest (RTN), with no rounded zero-point."""
    from hqq.core.quantize import BaseQuantizeConfig

    config = BaseQuantizeConfig(nbits=bits, group_size=group_size)
    if not optimize:
        config["weight_quant_params"]["optimize"] = False
        config["weight_quant_params"]["round_zero"] = False
    return config


def linearize_conv1d(model) -> int:
    """GPT-2 style models store their linear layers as transformers' `Conv1D` (weight (in, out)), which HQQ
    doesn't quantize. Replaces each with the equivalent `nn.Linear`; returns how many were replaced."""
    replaced = 0
    for name, module in list(model.named_modules()):
        if type(module).__name__ != "Conv1D" or getattr(module, "weight", None) is None:
            continue
        in_features, out_features = module.weight.shape
        linear = torch.nn.Linear(in_features, out_features, bias=module.bias is not None,
                                 dtype=module.weight.dtype, device=module.weight.device)
        linear.weight.data = module.weight.data.t().contiguous()
        if module.bias is not None:
            linear.bias.data = module.bias.data
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent) if parent else model, child, linear)
        replaced += 1
    return replaced


def replace_module(model, name: str, module) -> None:
    parent, _, child = name.rpartition(".")
    setattr(model.get_submodule(parent) if parent else model, child, module)


def build_gptq(model, tokenizer, base: dict, keep: dict, device: str, dtype) -> None:
    """GPTQ the whole model from the patch's calibration text (gptq.py, next to this file), then restore the
    patch's parts from the original weights with HQQ, as the repair did."""
    import importlib.util

    from hqq.core.quantize import HQQLinear

    source = Path(__file__).with_name("gptq.py")
    if not source.exists():
        raise SystemExit("This GPTQ repair needs gptq.py next to fairgate.py: unzip the whole repair kit.")
    spec = importlib.util.spec_from_file_location("fairgate_gptq", source)
    gptq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gptq)
    calibration = {**gptq.CALIBRATION, **base.get("calibration", {})}
    if "layers_path" not in calibration:
        raise SystemExit("This patch doesn't say where the model's decoder layers are (base.calibration).")
    group_size = base.get("group_size", 64)
    originals = {}
    for name in keep:
        linear = model.get_submodule(name)
        twin = torch.nn.Linear(linear.in_features, linear.out_features, bias=linear.bias is not None, dtype=dtype)
        twin.weight.data = linear.weight.data.to(dtype).clone()
        if linear.bias is not None:
            twin.bias.data = linear.bias.data.to(dtype).clone()
        originals[name] = twin
    gptq.quantize_model_gptq(model, calibration["layers_path"], gptq.calibration_batches(tokenizer, calibration),
                             base["nbits"], device, dtype, group_size=group_size)
    for name, linear in originals.items():
        if linear.weight.numel() % group_size == 0:  # (a part that can't be packed was never compressed)
            replace_module(model, name, HQQLinear(linear, quant_config(keep[name], True, group_size),
                                                  compute_dtype=dtype, device=device))


def load_repaired(patch: dict, device: str | None = None):
    """(model, tokenizer, device): the compressed model with the patch's parts restored."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    base = patch["base"]
    method = base.get("method", "hqq")
    dtype = DTYPES.get(base.get("compute_dtype", "fp16"), torch.float16)
    revision = patch.get("revision")  # the model's commit the repair was measured on, if the patch records it
    keep = part_bits(patch)
    if method not in HQQ_FORMAT and method not in BITSANDBYTES:
        raise SystemExit(f"This kit can't rebuild a {method!r} model yet (it knows HQQ, RTN, GPTQ and bitsandbytes).")
    tokenizer = AutoTokenizer.from_pretrained(patch["model_id"], revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if method in BITSANDBYTES:
        from transformers import BitsAndBytesConfig

        # The kept parts stay plain 16-bit: listed (escaped, full paths) so layer 1 never also matches layer 11.
        skip = [re.escape(path) for path in keep] + ["lm_head"]
        config = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype,
                                     llm_int8_skip_modules=skip) if method == "bnb_nf4"
                  else BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip))
        model = AutoModelForCausalLM.from_pretrained(patch["model_id"], quantization_config=config, dtype=dtype,
                                                     device_map={"": device}, revision=revision)
        missing = set(keep) - {name for name, _ in model.named_modules()}
        if missing:
            raise SystemExit(f"These parts aren't in {patch['model_id']}: {sorted(missing)}. Is this the right model?")
        model.eval()
        return model, tokenizer, device

    from hqq.core.quantize import HQQLinear

    base_bits, group_size = base["nbits"], base.get("group_size", 64)
    model = AutoModelForCausalLM.from_pretrained(patch["model_id"], dtype=dtype, revision=revision)
    missing = set(keep) - {name for name, _ in model.named_modules()}
    if missing:
        raise SystemExit(f"These parts aren't in {patch['model_id']}: {sorted(missing)}. Is this the right model?")
    model.fairgate_linearized = linearize_conv1d(model)
    if method == "gptq":
        build_gptq(model, tokenizer, base, keep, device, dtype)
    else:
        for name, module in list(model.named_modules()):
            if (isinstance(module, torch.nn.Linear) and not name.endswith("lm_head")
                    and module.weight.numel() % group_size == 0):  # a shape that can't be packed stays 16-bit
                bits = keep.get(name, base_bits)
                replace_module(model, name, HQQLinear(module, quant_config(bits, HQQ_FAMILY[method], group_size),
                                                      compute_dtype=dtype, device=device))
    for module in model.modules():  # everything else (embeddings, norms) onto the same device
        if not isinstance(module, HQQLinear):
            for key, value in list(module._parameters.items()):
                if value is not None:
                    module._parameters[key] = torch.nn.Parameter(value.data.to(device), requires_grad=False)
            for key, value in list(module._buffers.items()):
                if value is not None:
                    module._buffers[key] = value.to(device)
    model.eval()
    return model, tokenizer, device


def chat(model, tokenizer, device, messages: list[dict], max_new_tokens: int = 200,
         temperature: float = 0.0) -> tuple[str, int, int]:
    """The model's reply to a chat, and the prompt / reply token counts."""
    if tokenizer.chat_template:
        inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                               return_dict=True)
    else:  # a base model: the conversation as plain text
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        inputs = tokenizer(text, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    sampling = {"do_sample": True, "temperature": temperature} if temperature > 0 else {"do_sample": False}
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens,
                                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id, **sampling)
    start = inputs["input_ids"].shape[1]
    reply = tokenizer.decode(output[0, start:], skip_special_tokens=True).strip()
    return reply, start, int(output.shape[1] - start)


def make_key(path: Path) -> str:
    key = "fg-" + secrets.token_urlsafe(32)
    path.write_text(key + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)  # readable by its owner only, where the system allows
    except OSError:
        pass
    return key


def make_app(model, tokenizer, device, api_key: str, model_name: str):
    """The API: GET /v1/models, POST /v1/chat/completions (OpenAI's format), GET /health (no key)."""
    from fastapi import FastAPI, Header, HTTPException
    from pydantic import BaseModel

    class Message(BaseModel):
        role: str
        content: str

    class ChatRequest(BaseModel):
        model: str = model_name
        messages: list[Message]
        max_tokens: int = 200
        temperature: float = 0.0

    app = FastAPI(title="FairGate repaired model", version="1.0")

    def check(authorization: str | None) -> None:
        given = (authorization or "").removeprefix("Bearer ").strip()
        if not secrets.compare_digest(given, api_key):  # constant-time, so the key can't be guessed by timing
            raise HTTPException(status_code=401, detail="Missing or wrong API key (Authorization: Bearer <key>)")

    @app.get("/health")
    def health():
        return {"status": "ok", "model": model_name}

    @app.get("/v1/models")
    def models(authorization: str | None = Header(default=None)):
        check(authorization)
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "fairgate"}]}

    @app.post("/v1/chat/completions")
    def completions(request: ChatRequest, authorization: str | None = Header(default=None)):
        check(authorization)
        if not request.messages:
            raise HTTPException(status_code=400, detail="messages is empty")
        if not 1 <= request.max_tokens <= 2048:
            raise HTTPException(status_code=400, detail="max_tokens must be 1-2048")
        reply, prompt_tokens, reply_tokens = chat(model, tokenizer, device,
                                                  [m.model_dump() for m in request.messages],
                                                  request.max_tokens, max(0.0, request.temperature))
        return {"id": "chatcmpl-" + secrets.token_hex(8), "object": "chat.completion", "created": int(time.time()),
                "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": reply_tokens,
                          "total_tokens": prompt_tokens + reply_tokens}}

    return app


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="The FairGate-repaired model: chat with it, serve it, or save it.")
    parser.add_argument("--patch", default=str(PATCH), help="the repair (default: patch.json next to this file)")
    commands = parser.add_subparsers(dest="command")
    ask = commands.add_parser("chat", help="ask the repaired model a question")
    ask.add_argument("question", nargs="?", default=TEST_QUESTION)
    serve = commands.add_parser("serve", help="an OpenAI-compatible API with an API key")
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept other machines (keep the key secret)")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--api-key", default=os.environ.get("FAIRGATE_API_KEY"))
    save = commands.add_parser("save", help="save the repaired model to a folder")
    save.add_argument("folder")
    args = parser.parse_args(argv)
    command = args.command or "chat"

    patch = read_patch(args.patch)
    bits = sorted(set(part_bits(patch).values()))
    print(f"{patch['model_id']}: {patch['base'].get('method', 'hqq')} {patch['base']['nbits']}-bit, with {len(patch['modules'])} parts kept at "
          f"{' or '.join(f'{b}-bit' for b in bits)}")
    model, tokenizer, device = load_repaired(patch)
    print(f"Repaired model ready ({device}).")

    if command == "chat":
        question = getattr(args, "question", TEST_QUESTION)
        reply, _, _ = chat(model, tokenizer, device, [{"role": "user", "content": question}], max_new_tokens=80)
        print("Question:", question)
        print("Answer:", reply)
    elif command == "save":
        # HQQ's loader rebuilds a model from its config, so one whose GPT-2 style layers were turned into
        # Linear couldn't be loaded back.
        if patch["base"].get("method", "hqq") in HQQ_FORMAT and (
                getattr(model, "fairgate_linearized", 0)
                or getattr(model.config, "model_type", "") in ("gpt2", "gpt_bigcode", "imagegpt")):
            raise SystemExit("This model's layers are GPT-2 style, which HQQ's loader can't rebuild, so a saved "
                             "copy couldn't be loaded back. Use `chat` or `serve` instead: they rebuild it "
                             "from patch.json.")
        if patch["base"].get("method", "hqq") in HQQ_FORMAT and any(
                type(module) is torch.nn.Linear and not name.endswith("lm_head")
                for name, module in model.named_modules()):
            raise SystemExit("Some layers stayed 16-bit (their shape can't be packed), and HQQ's loader can't "
                             "rebuild such a model. Use `chat` or `serve` instead.")
        tokenizer.save_pretrained(args.folder)
        if patch["base"].get("method", "hqq") in BITSANDBYTES:
            model.save_pretrained(args.folder)
            print(f"Saved to {args.folder}. Load it with AutoModelForCausalLM.from_pretrained({args.folder!r}).")
        else:
            from hqq.models.hf.base import AutoHQQHFModel

            AutoHQQHFModel.save_quantized(model, args.folder)
            print(f"Saved to {args.folder}. Load it with AutoHQQHFModel.from_quantized({args.folder!r}).")
    else:
        import uvicorn

        key_file = Path(__file__).with_name("api_key.txt")
        key = args.api_key or (key_file.read_text(encoding="utf-8").strip() if key_file.exists() else make_key(key_file))
        name = patch["model_id"].split("/")[-1] + "-fairgate"
        print(f"\nServing {name} on http://{args.host}:{args.port}/v1  (OpenAI-compatible)")
        print(f"API key: {key}   (also in {key_file.name}; send it as  Authorization: Bearer <key>)\n")
        uvicorn.run(make_app(model, tokenizer, device, key, name), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
