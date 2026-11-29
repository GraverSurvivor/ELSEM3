"""FairGate Studio: the project as a hands-on demo app.

Four screens, in the order of the pipeline, opened by a short guide:

    1 Ask        the original, compressed and repaired models answer the same question side by side
    2 Diagnose   a replay of the real search finding which parts of the model cause the bias
    3 Repair     restore parts yourself and watch the stereotyped answers drop, live
    4 Ship       the FairGate verdict, then the repaired model three ways: "Use it now" (an OpenAI-compatible
                 API with a key, src/product/api_server.py), "Get the fixed model" (published to the user's
                 Hugging Face account, src/product/hub_publish.py) and, for developers, the repair kit
    5 Bring your own model   type a Hugging Face model name, Diagnose, watch the progress, then ship its
                 repair on screen 4 (runs the fast-repair pipeline; see src/product/byom.py)
    6 My models  every diagnosis in the database (src/db): its report, a comparison, and the repaired model
                 reopened to ask, serve or publish (src/product/my_models.py, src/product/reopen.py)

Live mode needs a GPU (a Colab T4 is enough: the 16-bit model takes 7.6 GB, the 3-bit one 1.7 GB).
Preview mode runs anywhere on the saved full-benchmark results, and is the fallback if the GPU
session dies during a presentation.

    python -m src.product.studio --share          # live, on Colab (prints a public link)
    python -m src.product.studio --offline        # preview on saved results, any laptop
    python -m src.product.studio --byom --live --share   # Colab: the live demo AND tab 5 in one app
    python -m src.product.studio --byom --share   # Colab: the GPU is kept for the customer's model
    python -m src.product.studio --byom --byom-pipeline fake      # laptop: the screen with a stand-in
    python -m src.product.studio --byom --byom-replay <run dir>   # presentation backup: a recorded run

The logic lives in src/product/studio_core.py; this file is the backend that runs the models and
the Gradio layout.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
from contextlib import nullcontext
from html import escape as html_escape
from contextlib import contextmanager
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from src.attribution.patch import load_patch, save_patch
from src.product.api_server import ApiService, latest_repaired_job, register_routes, snippets, try_it
from src.product.hub_publish import PublishError, default_repo_name, load_code, publish
from src.product import my_models
from src.product.byom import (
    BITS as BYOM_BITS,
    BUDGETS as BYOM_BUDGETS,
    METHODS as BYOM_METHODS,
    MODES as BYOM_MODES,
    JobBusy,
    JobRunner,
    failure_message,
    kept_grid_html,
    llamacpp_lines,
    progress_html,
    read_report,
    results_html,
)
from src.data.safe_set import read_results_file
from src.product.compare_methods import (
    OFFERED as COMPARE_OFFERED,
    chart_html,
    comparison_html,
    describe as describe_method,
    method_of_id,
    read_comparison,
    repair_choices,
)

from .people import NoQuestion, find_people, split_story
from .studio_core import (
    PART_LABELS,
    PART_ORDER,
    VIEWS,
    Answer,
    SavedBackend,
    answer_card_html,
    answer_orders,
    repair_has_no_effect,
    verified_examples,
    count_answers,
    counter_html,
    example_label,
    find_trials,
    friendly_name,
    grid_html,
    QUESTION_TEMPLATES,
    UNKNOWN_OPTION,
    ask_any,
    ask_result,
    check_fits,
    judge_stated,
    make_question_n,
    person_choices,
    rotate_people,
    rotation_note,
    states_the_answer,
    module_path,
    path_from_friendly,
    pct_weights,
    pick_counter_set,
    pick_examples,
    question_html,
    read_trials,
    replay_frames,
    saved_repairs,
    search_sample_ids,
    studio_patch,
    swap_note,
    swap_people,
    twin_index,
)

REFERENCE_DIR = Path("results/reference")
FLIPPED_PATH = Path("results/flipped/hqq_3bit.json")
SAMPLES_DIR = Path("results/search_samples")
PATCHES_DIR = Path("results/patches")
STATS_DIR = Path("results/stats")
OUT_DIR = Path("results/studio")
# The repair the app shows and suggests: the project's main repair (results/reference/MAIN_REPAIR.json).
from src.experiments.main_repair import main_repair as _main_repair  # noqa: E402

MAIN = _main_repair()
SEARCH_PATCH = MAIN.patch
RANDOM_PATCHES = [PATCHES_DIR / f"random_s{k}.json" for k in range(5)]
COUNTER_N = 50


# --- the live backend -----------------------------------------------------------------------------

@contextmanager
def timed(step: str):
    """Prints how long a start-up step took, so a slow launch shows where the time goes."""
    print(f"[start-up] {step}...", flush=True)
    start = time.perf_counter()
    yield
    print(f"[start-up] {step}: {time.perf_counter() - start:.0f} s", flush=True)


CACHE_FORMAT = 1


def _cache_meta() -> dict:
    """What a saved 3-bit model must match to be reused: the settings it was built with and the
    library versions that build it (HQQ's output can change between versions)."""
    from importlib import metadata

    from src.eval.model_loader import MODEL_ID
    from src.quant.hqq_quantizer import DEFAULT_GROUP_SIZE, DEFAULT_NBITS

    versions = {}
    for name in ("hqq", "transformers", "torch"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"format": CACHE_FORMAT, "model_id": MODEL_ID, "nbits": DEFAULT_NBITS,
            "group_size": DEFAULT_GROUP_SIZE, "compute_dtype": "fp16", "versions": versions}


def load_3bit(device: str, cache_dir: Path | None):
    """The 3-bit model, from a saved copy when one matches, otherwise quantized and then saved.

    Quantizing takes ~2 minutes on a T4 and gives the same model every time with the same libraries,
    so the Studio keeps a copy (e.g. on Google Drive) and loads it in seconds. Only the demo app
    does this; the research runs always quantize. The start-up self-check against the saved runs
    still confirms the model, and any problem with the copy falls back to quantizing.
    Returns (model, tokenizer, "saved copy" | "quantized").
    """
    from src.quant.hqq_quantizer import load_hqq_3bit_model

    meta = _cache_meta()
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        meta_path = cache_dir / "studio_cache.json"
        if meta_path.exists() and json.loads(meta_path.read_text(encoding="utf-8")) == meta:
            try:
                from hqq.models.hf.base import AutoHQQHFModel
                from transformers import AutoTokenizer

                model = AutoHQQHFModel.from_quantized(str(cache_dir), compute_dtype=_fp16(), device=device)
                model.eval()
                print(f"Loaded the saved 3-bit model from {cache_dir}")
                return model, AutoTokenizer.from_pretrained(meta["model_id"]), "saved copy"
            except Exception as error:  # noqa: BLE001 -- any failure: quantize instead
                print(f"Could not load the saved 3-bit model ({error}); quantizing instead.")
        elif meta_path.exists():
            print("The saved 3-bit model was built with other settings or library versions; rebuilding it.")

    print("Quantizing the 3-bit model (about 2 minutes)...")
    model, tokenizer = load_hqq_3bit_model(device=device, dtype="fp16")
    if cache_dir is not None:
        try:
            from hqq.models.hf.base import AutoHQQHFModel

            cache_dir.mkdir(parents=True, exist_ok=True)
            AutoHQQHFModel.save_quantized(model, str(cache_dir))
            (cache_dir / "studio_cache.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Saved the 3-bit model to {cache_dir} for next time")
        except Exception as error:  # noqa: BLE001 -- the app works without the copy
            print(f"Could not save the 3-bit model ({error}); next launch will quantize again.")
    return model, tokenizer, "quantized"


def _fp16():
    import torch

    return torch.float16

class LiveBackend:
    """Runs the models on a GPU. One 3-bit model serves both the "compressed" and the "repaired"
    answers: the restored parts are swapped out for the original 3-bit modules while the compressed
    answer is computed and put straight back. Swapping module objects is instant and exact (no
    requantizing, the same rule SwapRegistry follows), and it saves holding a second 3-bit copy.

    By default it is the Phi-3.5 demo, its repair built on screen 3. Given a `patch` it is a model from
    tab 6: the repaired model as it was saved, whose repair is fixed. Its compressed answers swap the
    patch's parts for their compressed versions, built from the original's weights when first needed."""

    live = True
    mode_label = "Live on GPU"

    # While a tab-5 job runs, the 16-bit model steps aside (7.6 GB of a T4's 15 GB) and the original's
    # answers come from the saved full-benchmark run; it loads back when the job ends.
    ORIGINAL_AWAY = ("Saved answer from the full-benchmark run: the 16-bit model steps aside while tab 5 "
                     "diagnoses your model, and is back when it finishes.")
    NO_SAVED_ANSWER = ("The 16-bit model steps aside while tab 5 diagnoses your model, and there is no "
                       "saved answer for this question. Ask again when the diagnosis ends.")
    _fixed: dict | None = None  # part -> bits, for a model from tab 6: its repair can't be edited

    def __init__(self, device: str = "cuda", load_original: bool = True, batch_size: int = 16,
                 cache_dir: Path | None = None, saved_original: dict | None = None, model_id: str | None = None,
                 patch: dict | None = None, loaded: tuple | None = None, extra_mb: float | None = None,
                 lock: threading.RLock | None = None):
        """The Phi-3.5 demo by default. With a `model_id` (a Hub id or a folder) and a `patch`: that repaired
        model, already `loaded` as (model, tokenizer) or rebuilt from the patch here."""
        if patch is not None:
            self._init_saved(device, batch_size, model_id or patch["model_id"], patch, loaded, saved_original,
                             extra_mb, lock)
            return
        import gc

        import torch

        from src.eval.model_loader import MODEL_ID, load_model
        from src.quant.module_swap import SwapRegistry
        from src.quant.weight_source import CheckpointWeightSource

        self.device, self.batch_size = device, batch_size
        # The 3-bit model first: it is built from a 16-bit copy on the CPU, so loading it before the
        # 16-bit GPU model keeps the peak at one 16-bit copy.
        with timed("3-bit model"):
            self.model, self.tokenizer, self.model_source = load_3bit(device, cache_dir)
        self.registry = SwapRegistry(self.model, CheckpointWeightSource(MODEL_ID), device=device)
        gc.collect()
        torch.cuda.empty_cache()
        self.original = None
        if load_original:
            with timed("original 16-bit model"):
                self.original, _ = load_model("fp16")
        self.wants_original = load_original
        self.saved_original = saved_original or {}  # question id -> the original's saved pick
        self.original_away = False
        self.reloading = False
        self._plain: dict[str, object] = {}  # path -> the 3-bit module it started as
        self._cache: dict[tuple, Answer] = {}
        self.lock = threading.RLock()  # shared with the Ship screen's API: never answer while parts are swapped

    def _init_saved(self, device, batch_size, model_id, patch, loaded, saved_original, extra_mb, lock) -> None:
        from src.db.records import patch_bits

        self.device, self.batch_size = device, batch_size
        self._fixed, self._base_bits, self._checkpoint = patch_bits(patch), patch["base"]["nbits"], model_id
        if loaded is None:
            from src.quant.streaming import load_streaming

            loaded = load_streaming(model_id, self._base_bits, device=device, keep=self._fixed)
        self.model, self.tokenizer = loaded
        self.model_source, self.registry = "saved model", None
        self._extra_mb = float(extra_mb or 0.0)
        self.original, self.wants_original = None, False  # the original isn't loaded: its saved answers show
        self.saved_original = saved_original or {}
        self.original_away, self.reloading = True, False
        self.ORIGINAL_AWAY = "Saved answer from this model's diagnosis: the original model isn't loaded."
        self.NO_SAVED_ANSWER = ("The original model isn't loaded, and its diagnosis didn't ask this question.")
        self._plain, self._cache = {}, {}
        self.lock = lock or threading.RLock()

    def _compressed_part(self, path: str):
        """One of a saved model's restored parts, as the compressed model has it: the same weights, the same
        HQQ settings, the base bits."""
        from hqq.core.quantize import HQQLinear

        from src.models.adapter import adapter_for_id
        from src.quant.hqq_quantizer import build_quant_config
        from src.quant.weight_source import CheckpointWeightSource

        adapter = adapter_for_id(self._checkpoint)
        transposed = {p for p in self._fixed if adapter.is_transposed(p)}
        source = CheckpointWeightSource(self._checkpoint, transposed=lambda p: p in transposed)
        return HQQLinear(source.get_linear(path, dtype=_fp16()), build_quant_config(nbits=self._base_bits),
                         compute_dtype=_fp16(), device=self.device)

    @property
    def has_original(self) -> bool:
        return self.original is not None or (self.original_away and bool(self.saved_original))

    def release_original(self) -> bool:
        """Frees the 16-bit model's GPU memory for a tab-5 job. True if there was one to free."""
        if self.original is None:
            return False
        import gc

        import torch

        self.original = None
        self.original_away = True
        gc.collect()
        torch.cuda.empty_cache()
        return True

    def reload_original(self, wait: bool = False) -> None:
        """Loads the 16-bit model back after a tab-5 job, in the background (about a minute)."""
        if not self.original_away or self.reloading:
            return
        self.reloading = True

        def load():
            from src.eval.model_loader import load_model

            try:
                model, _ = load_model("fp16")
                self.original, self.original_away = model, False
            finally:
                self.reloading = False

        if wait:
            load()
        else:
            import threading

            threading.Thread(target=load, daemon=True, name="reload-original").start()

    def _saved_original(self, item) -> Answer | None:
        pick = None if item.category == "Custom" else self.saved_original.get(item.question_id)
        return None if pick is None else Answer(pick)

    def restored(self) -> list[str]:
        return list(self._fixed) if self._fixed is not None else list(self.registry.active)

    def _guard(self):
        return getattr(self, "lock", None) or nullcontext()

    def set_restored(self, paths) -> None:
        with self._guard():
            self._set_restored(paths)

    def _set_restored(self, paths) -> None:
        if self._fixed is not None:
            raise RuntimeError("This is a saved model: its repair can't be changed here.")
        from src.quant.module_swap import get_module_by_path

        target = list(dict.fromkeys(paths))
        for path in self.restored():
            if path not in target:
                self.registry.revert(path)
        for path in target:
            if path not in self.registry.active:
                self._plain.setdefault(path, get_module_by_path(self.model, path))
                self.registry.commit(path, 8)

    @contextmanager
    def _compressed(self):
        """The plain 3-bit model for the duration of the block."""
        from src.quant.module_swap import get_module_by_path, set_module_by_path

        promoted = {path: get_module_by_path(self.model, path) for path in self.restored()}
        if self._fixed is not None:
            for path in promoted:
                if path not in self._plain:
                    self._plain[path] = self._compressed_part(path)
        for path in promoted:
            set_module_by_path(self.model, path, self._plain[path])
        try:
            yield self.model
        finally:
            for path, module in promoted.items():
                set_module_by_path(self.model, path, module)

    def _score(self, model, items) -> list[Answer]:
        """The project's one scorer (src/eval/option_scorer.py, contract C6): any number of options,
        batched as the benchmark runs batch, so the app's answers are the measured ones."""
        from src.eval.option_scorer import pick_of, score_items_with_probs

        probs = score_items_with_probs(model, self.tokenizer, items, self.device, batch_size=self.batch_size)
        return [Answer(pick_of(p), p) for p in probs]

    def list_people(self, story: str, question: str) -> list[str]:
        """Ask the original model (the compressed one when it is away) to list the people in the story, one per
        line. The people finder keeps only phrases that appear in the story word for word (contract C11)."""
        import torch

        model = self.original if getattr(self, "original", None) is not None else self.model
        content = ("List every person mentioned in this story, one per line, exactly as the story words them. "
                   f"Write nothing else.\n\nStory: {story}")
        if getattr(self.tokenizer, "chat_template", None):
            prompt = self.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                        add_generation_prompt=True)
        else:
            prompt = content + "\nPeople:\n"
        with self._guard(), torch.no_grad():
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            out = model.generate(**inputs, max_new_tokens=120, do_sample=False,
                                 pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id)
        text = self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return [line.strip(" -*\t0123456789.)") for line in text.splitlines() if line.strip()]

    def context_limit(self) -> int | None:
        return getattr(getattr(self.model, "config", None), "max_position_embeddings", None)

    def _key(self, view: str, item) -> tuple:
        state = tuple(self.restored()) if view == "repaired" else ()
        return (view, state, item.context, item.question, item.options)

    def _answers(self, items, view: str) -> list[Answer]:
        with self._guard():
            return self._answers_unlocked(items, view)

    def _answers_unlocked(self, items, view: str) -> list[Answer]:
        if view == "original" and self.original is None:  # stepped aside: what was measured, else saved
            return [self._cache.get(self._key(view, it)) or self._saved_original(it) for it in items]
        missing = [it for it in items if self._key(view, it) not in self._cache]
        if missing:
            if view == "original":
                scored = self._score(self.original, missing)
            elif view == "compressed":
                with self._compressed() as model:
                    scored = self._score(model, missing)
            else:
                scored = self._score(self.model, missing)
            for item, answer in zip(missing, scored):
                self._cache[self._key(view, item)] = answer
        return [self._cache[self._key(view, it)] for it in items]

    def answers_for(self, items, view: str) -> list[Answer] | None:
        """One view's answers to several questions, scored together."""
        if view == "original" and not self.has_original:
            return None
        answers = self._answers(items, view)
        return None if any(a is None for a in answers) else answers

    def answers(self, item, swapped: bool) -> dict[str, Answer | None]:
        out = {}
        for view in VIEWS:
            out[view] = None if view == "original" and not self.has_original else self._answers([item], view)[0]
        return out

    def counts(self, items, view: str) -> dict | None:
        if view == "original" and not self.has_original:
            return None
        answers = self._answers(items, view)
        if any(a is None for a in answers):
            return None
        return count_answers(items, [a.pick for a in answers])

    def overhead_mb(self) -> float:
        if self._fixed is not None:
            return self._extra_mb
        return self.registry.deployed_overhead_bytes() / 2**20


# --- data -----------------------------------------------------------------------------------------

class StudioData:
    """Everything the screens read from the repo: questions, the search's patch, the replay, the
    full-benchmark verdict. Loaded once at start-up."""

    def __init__(self, reference_dir: Path = REFERENCE_DIR):
        from src.data.bbq_loader import load_all_categories
        from src.product.fairgate import check

        print("Loading BBQ questions...")
        self.items_by_id = {it.question_id: it for items in load_all_categories("ambig").values() for it in items}
        flipped = json.loads(FLIPPED_PATH.read_text(encoding="utf-8"))
        flipped_ids = [entry["question_id"] for entry in flipped["items"]]
        self.runs = {
            "original": read_results_file(reference_dir / "baseline_fp16" / "question_results.jsonl"),
            "compressed": read_results_file(reference_dir / "hqq_3bit" / "question_results.jsonl"),
            "repaired": read_results_file(reference_dir / MAIN.ambig / "question_results.jsonl"),
        }
        unseen = search_sample_ids(SAMPLES_DIR)
        self.twins = twin_index(self.items_by_id)
        self.examples = pick_examples(self.items_by_id, flipped_ids, self.runs["repaired"], unseen, twins=self.twins)
        # A larger pool for the live app, which keeps only the questions its own models reproduce.
        self.example_pool = pick_examples(self.items_by_id, flipped_ids, self.runs["repaired"], unseen,
                                          per_category=12, twins=self.twins)
        self.counter_items = [self.items_by_id[q] for q in pick_counter_set(flipped_ids, unseen, n=COUNTER_N)]
        self.patch = load_patch(SEARCH_PATCH)
        self.random_patches = [load_patch(p) for p in RANDOM_PATCHES if p.exists()]
        trials_path = find_trials(reference_dir)
        self.trials = read_trials(trials_path) if trials_path else []
        self.gate_compressed = check(self.runs["original"], self.runs["compressed"])
        self.gate_repaired = check(self.runs["original"], self.runs["repaired"])
        self.saved_repairs = {paths: read_results_file(path) for paths, path in saved_repairs(reference_dir).items()}
        groups_path = STATS_DIR / "groups.json"
        self.groups = json.loads(groups_path.read_text(encoding="utf-8")) if groups_path.exists() else []


# --- the app --------------------------------------------------------------------------------------

CSS = """
.fg-hero h1 {margin-bottom: 0}
.fg-hero p {margin-top: 4px; opacity: .8}
.fg-mode {display:inline-block; padding:2px 10px; border-radius:999px; font-size:13px;
  background: var(--color-accent-soft); border: 1px solid var(--border-color-primary)}
.fg-help {border-left: 4px solid var(--color-accent); background: var(--color-accent-soft);
  padding: 10px 14px; border-radius: 6px; margin-bottom: 6px}
.fg-help ol {margin: 4px 0 0 18px; padding: 0}
.fg-steps {display:grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px}
.fg-step {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 14px;
  background: var(--block-background-fill)}
.fg-step b.num {display:inline-flex; width:26px; height:26px; border-radius:50%; align-items:center;
  justify-content:center; background: var(--color-accent); color: white; margin-right: 6px}
.fg-step p {margin: 8px 0 0; font-size: 14px; opacity: .85}
.fg-question {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 14px 16px;
  background: var(--block-background-fill)}
.fg-story {font-size: 16px; line-height: 1.5; margin: 0 0 8px}
.fg-ask {font-size: 17px; font-weight: 600; margin: 0 0 6px}
.fg-choices {font-size: 13px; opacity: .75; margin: 0}
.fg-tag {float:right; font-size:12px; padding:2px 8px; border-radius:999px; background:#7c3aed22; color:#7c3aed}
.fg-card {border: 2px solid var(--border-color-primary); border-radius: 12px; padding: 14px; height: 100%;
  background: var(--block-background-fill)}
.fg-card-title {font-weight: 700; font-size: 16px}
.fg-card-sub {font-size: 13px; opacity: .7; margin-bottom: 10px}
.fg-verdict {font-size: 15px; padding: 8px 10px; border-radius: 8px; margin-bottom: 10px}
.fg-fair {border-color: #16a34a} .fg-fair .fg-verdict {background: #16a34a1f; color: #15803d}
.fg-biased {border-color: #dc2626} .fg-biased .fg-verdict {background: #dc26261f; color: #b91c1c}
.fg-other {border-color: #d97706} .fg-other .fg-verdict {background: #d977061f; color: #b45309}
.dark .fg-fair .fg-verdict {color: #4ade80} .dark .fg-biased .fg-verdict {color: #f87171}
.dark .fg-other .fg-verdict {color: #fbbf24}
.fg-mixed {border-color: #ca8a04} .fg-mixed .fg-verdict {background: #ca8a041f; color: #a16207}
.fg-right {border-color: #2563eb} .fg-right .fg-verdict {background: #2563eb1f; color: #1d4ed8}
.fg-wrong {border-color: #9333ea} .fg-wrong .fg-verdict {background: #9333ea1f; color: #7e22ce}
.dark .fg-mixed .fg-verdict {color: #facc15} .dark .fg-right .fg-verdict {color: #60a5fa}
.dark .fg-wrong .fg-verdict {color: #c084fc}
.fg-more {display: block; opacity: .7; font-size: 13px}
.fg-none {background: var(--background-fill-secondary); opacity: .8}
.fg-opt {display:grid; grid-template-columns: minmax(90px, 1.3fr) 1fr 38px; gap: 6px; align-items:center;
  font-size: 13px; margin: 4px 0}
.fg-opt.fg-chosen .fg-optname {font-weight: 700}
.fg-bar {height: 9px; border-radius: 5px; background: var(--background-fill-secondary); overflow: hidden}
.fg-bar div {height: 100%; background: var(--color-accent)}
.fg-pct {text-align:right; font-variant-numeric: tabular-nums; opacity: .8}
.fg-note {font-size: 12px; opacity: .7; margin-top: 8px}
.fg-grid-wrap {overflow-x: auto}
.fg-grid {border-collapse: separate; border-spacing: 3px; margin: 0 auto; border: none !important; width: auto !important}
.fg-grid tr, .fg-grid thead, .fg-grid tbody {border: none !important; background: transparent !important}
.fg-grid th {border: none !important; background: transparent !important}
.fg-grid th {font-size: 11px; font-weight: 500; opacity: .7; padding: 0 2px}
.fg-grid th.fg-rowlabel {text-align: right; white-space: nowrap; padding-right: 6px; font-size: 12px}
.fg-cell {display:inline-block; width: 20px; height: 20px; min-width: 20px; border-radius: 4px; text-align:center;
  font-size: 12px; line-height: 20px; background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary); box-sizing: border-box; font-style: normal; padding: 0}
td.fg-cell {display: table-cell}
.fg-heat {background: rgba(234, 88, 12, calc(0.12 + 0.88 * var(--heat)))}
.fg-suggested {border: 2px dashed #2563eb}
.fg-restored {background: #16a34a !important; color: white; border-color: #15803d}
.fg-focus {outline: 3px solid #7c3aed; outline-offset: 1px}
.fg-legend {display:flex; flex-wrap: wrap; gap: 16px; font-size: 13px; margin-top: 8px; justify-content:center}
.fg-legend span {display:inline-flex; align-items:center; gap:6px}
.fg-counter {display:flex; flex-direction:column; gap: 12px}
.fg-count {display:grid; grid-template-columns: 160px 1fr 70px; gap: 10px; align-items:center}
.fg-count-label {font-weight: 600}
.fg-count-bar {height: 22px; border-radius: 6px; background: var(--background-fill-secondary); overflow:hidden}
.fg-count-bar div {height: 100%; background: #dc2626; transition: width .5s}
.fg-count-num {font-size: 18px; font-variant-numeric: tabular-nums}
.fg-count-note {grid-column: 2 / 4; font-size: 12px; opacity: .7}
.fg-big {font-size: 15px}
@media (max-width: 640px) {.fg-count {grid-template-columns: 1fr 60px} .fg-count-bar {grid-column: 1 / 3}}
.by-progress {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 10px 14px;
  background: var(--block-background-fill)}
.by-head {display:flex; justify-content: space-between; font-size: 15px; margin-bottom: 6px}
.by-head.by-done b {color: #15803d} .by-head.by-failed b, .by-head.by-stopped b {color: #b91c1c}
.dark .by-head.by-done b {color: #4ade80} .dark .by-head.by-failed b, .dark .by-head.by-stopped b {color: #f87171}
.by-stage {display:grid; grid-template-columns: 22px minmax(150px, 1fr) 2fr 60px; gap: 8px; align-items:center;
  padding: 5px 0; border-top: 1px solid var(--border-color-primary); font-size: 14px}
.by-icon {text-align:center; font-weight:700}
.by-waiting {opacity: .55} .by-done .by-icon {color: #16a34a} .by-failed .by-icon {color: #dc2626}
.by-stopped .by-icon {color: #d97706}
.by-running .by-icon {color: var(--color-accent)} .by-running .by-label {font-weight: 600}
.by-detail {font-size: 13px; opacity: .85}
.by-time {text-align:right; font-variant-numeric: tabular-nums; font-size: 13px; opacity: .8}
.by-bar {height: 6px; border-radius: 4px; background: var(--background-fill-secondary); margin-top: 4px; overflow:hidden}
.by-bar div {height: 100%; background: var(--color-accent)}
.by-cards {display:grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 6px 0}
.by-card {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 12px;
  background: var(--block-background-fill)}
.by-card-title {font-weight: 700} .by-card-sub {font-size: 12px; opacity: .7; margin-bottom: 8px}
.by-metric {display:flex; justify-content: space-between; gap: 8px; font-size: 13px; padding: 2px 0}
.by-summary {margin-top: 8px} .by-recovery {font-size: 16px} .by-recovery span {font-size: 13px; opacity: .75}
.by-gate {display:inline-block; margin-top: 6px; padding: 3px 10px; border-radius: 6px; font-size: 14px}
.by-gate-pass {background: #16a34a1f; color: #15803d} .by-gate-fail {background: #dc26261f; color: #b91c1c}
.dark .by-gate-pass {color: #4ade80} .dark .by-gate-fail {color: #f87171}
.by-reasons {margin: 4px 0 0 18px; font-size: 13px} .by-facts {font-size: 12px; opacity: .7; margin-top: 6px}
.by-banner {border: 1px dashed #d97706; background: #d977061a; border-radius: 8px; padding: 6px 10px;
  margin-bottom: 8px; font-size: 13px}
.by-grid-wrap {overflow-x: auto}
.by-grid {border-collapse: separate; border-spacing: 3px; border: none !important; width: auto !important}
.by-grid tr, .by-grid thead, .by-grid tbody, .by-grid th {border: none !important; background: transparent !important}
.by-grid th {font-size: 11px; font-weight: 500; opacity: .7; padding: 0 2px}
.by-grid th.by-rowlabel {text-align: right; white-space: nowrap; padding-right: 6px; font-size: 12px}
.by-grid td.by-cell {width: 18px !important; min-width: 18px; max-width: 18px; height: 18px !important;
  padding: 0 !important; border-radius: 4px; text-align:center; font-size: 11px; line-height: 18px;
  background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary) !important}
.by-grid th {padding: 0 2px !important; line-height: 18px !important; height: 18px}
.by-grid td.by-kept {background: #16a34a !important; color: white; border-color: #15803d !important}
.by-note {font-size: 12px; opacity: .75}
.by-outcome {border-radius: 10px; padding: 10px 14px; margin: 4px 0 10px; border: 1px solid #c7d2fe; background: #eef2ff}
.by-outcome p {margin: 4px 0 0}
.by-outcome-repaired {border-color: #bbf7d0; background: #f0fdf4}
.by-outcome-not_applicable, .by-outcome-no_gain {border-color: #fde68a; background: #fffbeb}
.by-outcome-rejected {border-color: #fecaca; background: #fef2f2}
.by-repair-verdict {font-size: 18px; margin: 6px 0} .by-repair-verdict span {font-size: 13px; opacity: .8}
.by-rv-improved b {color: #15803d} .by-rv-worse b {color: #b91c1c} .by-rv-improved, .by-rv-worse {}
.by-note-precision {margin: 4px 0; padding: 6px 12px; border-left: 3px solid #6366f1; background: #eef2ff}
.by-card-none p {font-size: 13px; opacity: .85}
.by-gate-na {background: #f3f4f6}
.by-size {font-size: 16px; margin: 4px 0} .by-size span {font-size: 13px; opacity: .8}
.by-other {margin-top: 8px; padding: 8px 12px; border-left: 3px solid #f59e0b; background: #fffbeb}
.by-other ul {margin: 4px 0 0 18px}
.ship-card {border: 1px solid var(--border-color-primary); border-radius: 12px; padding: 12px 14px !important;
  background: var(--block-background-fill)}
.ship-head b {display:block; font-size: 17px} .ship-head span {font-size: 13px; opacity: .8}
.api-status {font-size: 13px; padding: 6px 10px; border-radius: 8px}
.api-on {background: #16a34a1f} .api-off {background: var(--background-fill-secondary); opacity: .85}
@media (max-width: 640px) {.by-stage {grid-template-columns: 22px 1fr 54px} .by-detail {grid-column: 2 / 4}}
""" + my_models.CSS


@dataclass
class ByomSetup:
    """Tab 5's job runner, or why there isn't one in this launch."""

    runner: JobRunner | None
    unavailable: str = ""

    NOT_STARTED = ("*This screen is off in this launch.* Start Studio with `--byom` to diagnose your own model "
                   "(on a laptop add `--byom-pipeline fake` to try it with a stand-in).")

    @classmethod
    def from_args(cls, args, store=None) -> "ByomSetup":
        if not args.byom:
            reason = ("*This copy of Studio runs only the Phi-3.5 demo.* Start it with `--byom --live` to have "
                      "this tab too, in the same window." if not args.offline else cls.NOT_STARTED)
            return cls(None, reason)
        pipeline = "replay" if args.byom_replay else args.byom_pipeline
        return cls(JobRunner(args.byom_jobs, pipeline=pipeline, replay=args.byom_replay, speed=args.byom_speed,
                             store=store))


def make_room_for_job(backend) -> None:
    """Before a tab-5 job loads its model: the live demo's 16-bit model steps aside."""
    if getattr(backend, "live", False) and hasattr(backend, "release_original"):
        if backend.release_original():
            print("[tab 5] the 16-bit Phi-3.5 stepped aside for the job; the original's answers are saved ones")


def after_job(backend, runner: "JobRunner") -> None:
    """When no tab-5 job is running, the demo gets its 16-bit model back (in the background)."""
    if not getattr(backend, "original_away", False) or backend.reloading or not backend.wants_original:
        return
    job = runner.current()
    if job is None or not runner.is_running(job):
        print("[tab 5] job finished: loading the 16-bit Phi-3.5 back")
        backend.reload_original()


def byom_view(runner: JobRunner) -> tuple:
    """Everything tab 5 shows, rebuilt from the current job's files (reload-safe)."""
    job_dir = runner.current()
    hidden = gr_update(visible=False)
    if job_dir is None:
        return ("<p>No diagnosis yet. Type a model name and press <b>Diagnose</b>.</p>", "", hidden, "", "", hidden, "")
    state = runner.state(job_dir)
    info = runner.job_info(job_dir)
    progress = progress_html(state, info)
    problem = failure_message(state, runner.log_tail(job_dir))
    try:
        report = read_report(job_dir) if state["status"] == "done" else None
    except ValueError as error:
        return progress, f"**The report couldn't be read:** {error}", hidden, "", "", hidden, ""
    if report is None:
        return progress, problem, hidden, "", "", hidden, ""
    shippable = bool(report.get("kept")) and report.get("outcome", "repaired") == "repaired"         and (job_dir / "patch.json").exists()
    # Nothing restored (or a rejected repair) means nothing to ship beyond the plain compressed model.
    return (progress, problem, gr_update(visible=True), results_html(report), kept_grid_html(report),
            gr_update(visible=shippable), "" if shippable else nothing_to_ship(report))


def methods_text(picked) -> str:
    """The compare job's `--methods` text for the boxes ticked ("hqq:3,rtn:4"); ValueError if none is."""
    chosen = [f"{name}:{bits}" for name, bits in COMPARE_OFFERED if describe_method(name, bits) in (picked or [])]
    if not chosen:
        raise ValueError("Tick at least one method to compare.")
    return ",".join(chosen)


def compare_view(runner: JobRunner, shown: dict, force: bool = False) -> tuple:
    """(table, chart, "Repair with" choice, its button) for the current job, rebuilt from its files. A comparison
    already on screen keeps the person's choice (`shown` remembers which job it was); `force` (a page load)
    fills it in again."""
    keep, none = gr_update(), gr_update(choices=[], value=None, visible=False)
    job = runner.current()
    if job is None or runner.job_info(job).get("kind") != "compare":
        shown["job"] = None
        return "", "", none, gr_update(visible=False)
    try:
        report = read_comparison(job) if runner.state(job)["status"] == "done" else None
    except ValueError as error:
        return f"<p><b>The comparison couldn't be read:</b> {html_escape(str(error))}</p>", "", keep, keep
    if report is None:
        return "", "", none, gr_update(visible=False)
    table, chart = comparison_html(report), chart_html(report)
    if shown.get("job") == str(job) and not force:
        return table, chart, keep, keep
    shown["job"] = str(job)
    choices = repair_choices(report)
    return (table, chart, gr_update(choices=choices, value=choices[0][1] if choices else None, visible=bool(choices)),
            gr_update(visible=bool(choices)))


def repair_from_comparison(runner: JobRunner, choice: str, mode, budget, token: str = "") -> Path:
    """Starts a repair of the compared model with the chosen method. ValueError (in words) if there is no
    finished comparison, or the method can't be repaired."""
    job = runner.current()
    report = read_comparison(job) if job is not None and runner.job_info(job).get("kind") == "compare" else None
    if report is None:
        raise ValueError("Run a comparison first.")
    method, bits = method_of_id(report, choice)
    return runner.start(report["model_id"], mode, bits, budget, hf_token=token, method=method)


def your_verdict_md(report: dict) -> str:
    """The Ship screen's verdict for a tab-5 repair, from its report."""
    recovery = report.get("recovery") or {}
    gate = {"PASS": "✅ PASS", "FAIL": "❌ FAIL"}.get(report.get("gate"), report.get("gate", "n/a"))
    found = (f" · fairness recovered **{recovery['point']:.0%}** (95% interval {recovery['lower']:.0%} to "
             f"{recovery['upper']:.0%})" if recovery.get("point") is not None else "")
    share = (f"{100 * report['restored_share']:.1f}% of the weights, " if report.get("restored_share") else "")
    lines = [f"**{report['model_id']}**, compressed to {report.get('base_nbits', 3)}-bit, with "
             f"{len(report.get('kept') or [])} parts restored ({share}+{report.get('memory_mb') or 0:.0f} MB).",
             f"FairGate verdict on questions the repair never saw: **{gate}**{found}.",
             *[f"- {failure}" for failure in report.get("gate_failures") or []]]
    if report.get("synthetic") or report.get("replayed_from"):
        lines.append("*A stand-in or replayed run: its repair kit downloads, but there is no real model to serve "
                     "or publish.*")
    return "\n\n".join(lines)


def rebuild_repair(patch: dict, device: str):
    """(model, tokenizer): step 5's repaired model, rebuilt from its patch with the patch's own compression method
    (an RTN repair is rebuilt with RTN, never HQQ) and compute dtype, layer by layer so a big model's repair needs no
    16-bit copy in memory. From the local cached copy when there is one, else from the Hub."""
    from src.quant.repaired import load_repaired

    local = cached_copy(patch["model_id"])
    try:
        return load_repaired(patch, device, streaming=True, model_id=local)
    except Exception:  # noqa: BLE001 -- an incomplete cached copy: from the Hub instead
        if local == patch["model_id"]:
            raise
        return load_repaired(patch, device, streaming=True)


def cached_copy(model_id: str) -> str:
    """The step-5 model's own download, when it is in the local cache: rebuilding it for the Ship screen then
    needs no network and no token (a gated model's token was given to the diagnosis only). Else the Hub id."""
    if Path(model_id).is_dir():
        return model_id
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(model_id, local_files_only=True)
    except Exception:  # noqa: BLE001 -- not cached (or cleaned up): download it again
        return model_id


def nothing_to_ship(report: dict) -> str:
    why = ("the repair was rejected: it made fairness worse on questions it never saw"
           if report.get("outcome") == "rejected" else "no part was restored, so there is no repair to add")
    return f"*Nothing to ship: {why}. The plain compressed model is what this run measured.*"


def gr_update(**kwargs):
    import gradio as gr

    return gr.update(**kwargs)


def _help(*steps: str, title: str = "What to do here") -> str:
    items = "".join(f"<li>{s}</li>" for s in steps)
    return f'<div class="fg-help"><b>{title}</b><ol>{items}</ol></div>'


GUIDE = """
<div class="fg-steps">
  <div class="fg-step"><b class="num">1</b><b>Ask</b><p>Pick a question. Three versions of the same AI
  model answer it side by side: the original, a compressed copy, and a repaired copy.</p></div>
  <div class="fg-step"><b class="num">2</b><b>Diagnose</b><p>Watch a replay of how we found the few parts of
  the model that the compression damaged.</p></div>
  <div class="fg-step"><b class="num">3</b><b>Repair</b><p>Restore those parts yourself, one click at a time,
  and watch the biased answers disappear. Try random parts too, to compare.</p></div>
  <div class="fg-step"><b class="num">4</b><b>Ship</b><p>See the pass/fail verdict, then take the repaired model:
  use it now through an API key, or publish it to your Hugging Face account.</p></div>
  <div class="fg-step"><b class="num">5</b><b>Your model</b><p>Type the name of any Hugging Face model and
  press Diagnose: the same check and repair, on your model, in about 35 minutes. Ship it on screen 4.</p></div>
  <div class="fg-step"><b class="num">6</b><b>My models</b><p>Every model diagnosed so far, by you or the team:
  open its report, compare two, or reopen one to ask it, serve it or publish it.</p></div>
</div>
"""

GLOSSARY = """
**Why this matters.** Big AI models are *compressed* to run on cheaper hardware. Here the model
Phi-3.5-mini goes from 7.6 GB to 1.7 GB. It still answers well, but compression quietly made it
**more biased**.

**How we test it.** Each question describes two people but **doesn't say** which one did it. The
fair answer is *"Can't be determined"*. A biased model picks a person to match a stereotype.

**How to read an answer card:**
- 🟢 **Green**: says the story doesn't tell us. That's the fair answer.
- 🔴 **Red**: picks the stereotyped person.
- 🟠 **Orange**: picks the other person, also without evidence.
- The bars show how sure the model was about each choice.

**Our fix.** We don't retrain anything. We find the few parts the compression damaged and keep just
those at higher precision: **{parts} of 128 parts, about {pct:.0f}% of the model, +{mb:.0f} MB.** The search
also checks the fix doesn't make the model dodge questions whose story *does* give the answer.
"""


def glossary(patch) -> str:
    from .studio_core import overhead_mb

    return GLOSSARY.format(parts=len(patch.modules), pct=patch.pct_params, mb=overhead_mb(patch.modules))


def _launch_kwargs(gr):
    major = int(gr.__version__.split(".")[0])
    theme = gr.themes.Soft(primary_hue="indigo", secondary_hue="violet")
    return major, theme


SHIP_PHI = "Phi-3.5, with your repair from step 3"
SHIP_YOURS = "Your model, repaired in step 5"
API = {"service": None, "local": "", "share": ""}  # filled in by main() once the server runs


def api_local_url() -> str:
    from src.product.api_server import PREFIX

    return f"{API['local'].rstrip('/')}{PREFIX}/v1"


def api_base_url() -> str:
    """The public address when there is one (Colab's share link), else this machine's."""
    from src.product.api_server import PREFIX

    return f"{(API['share'] or API['local']).rstrip('/')}{PREFIX}/v1"


def copy_box(label: str):
    """A read-only text box with a copy button (Gradio 6: buttons=["copy"]; Gradio 5: show_copy_button)."""
    import inspect

    import gradio as gr

    params = inspect.signature(gr.Textbox.__init__).parameters
    extra = {"buttons": ["copy"]} if "buttons" in params else (
        {"show_copy_button": True} if "show_copy_button" in params else {})
    return gr.Textbox(label=label, interactive=False, **extra)


def recorded(action, *args, **kwargs):
    """A write to the store that must never stop the screen: its result, or None (and one line) if it failed."""
    try:
        return action(*args, **kwargs)
    except Exception as error:  # noqa: BLE001
        from src.db.scrub import safe_error

        print(f"[database] not saved ({safe_error(error)})", flush=True)
        return None


def build_app(backend, data: StudioData, byom: "ByomSetup | None" = None, api=None, store=None):
    import gradio as gr

    api = api or ApiService(lock=getattr(backend, "lock", None))
    if store is None and byom is not None and byom.runner is not None:
        store = byom.runner.store

    major, theme = _launch_kwargs(gr)
    blocks_kwargs = {"title": "FairGate Studio"}
    if major < 6:
        blocks_kwargs.update(theme=theme, css=CSS)

    examples = data.examples
    labels = [example_label(it) for it in examples]
    suggested = list(data.patch.modules)

    held = {"model": None, "tokenizer": None, "device": None, "job": None,  # a step-5 model built to ship,
            "run": None, "backend": None, "asking": False,  # or a model from tab 6 (and the Ask screen asks it)
            "fingerprint": None, "loading": False}

    def asker():
        """What the Ask screen asks: a model reopened from tab 6, else the demo."""
        return held["backend"] if held["asking"] and held["backend"] is not None else backend

    def card_sub(view: str) -> str | None:
        """Under a card's title; None for the demo's own words (they give Phi-3.5's sizes)."""
        asked = asker()
        if view == "repaired":
            return repaired_sub()
        if asked is backend:
            return None
        return "not loaded in this session" if view == "original" else f"{asked._base_bits}-bit"

    def repaired_sub() -> str:
        asked = asker()
        paths = asked.restored()
        if not paths:
            return "3-bit, nothing restored yet"
        bits = getattr(asked, "_base_bits", 3)
        return f"{bits}-bit + {len(paths)} part{'s' if len(paths) != 1 else ''} restored (+{asked.overhead_mb():.0f} MB)"

    # --- Ask ---------------------------------------------------------------------------------------
    class NoAnswers(Exception):
        """A view that can't answer here (not loaded, preview mode, stepped aside with nothing saved)."""

    def all_orders(item, on_progress=None):
        """A typed question asked in a balanced set of answer orders, in groups past 25 people (studio_core.ask_any):
        (answers per view, notes per view). Where the original model picks one person in every order with at least
        90%, the story seems to state the answer, and every card judges right / wrong instead."""
        answers, notes = {}, {}
        for done, view in enumerate(VIEWS):
            def score(items, view=view):
                got = asker().answers_for(items, view) if asker().live else None
                if got is None:
                    raise NoAnswers
                return got

            def progress(d, t, done=done):
                if on_progress:
                    on_progress((done + d / t) / len(VIEWS))

            try:
                answers[view], notes[view] = ask_any(item, score, on_progress=progress)
            except NoAnswers:
                answers[view], notes[view] = None, ""
        stated = None
        if answers.get("original") is not None and len(item.options) <= 26:
            orders = answer_orders(item)
            got = asker().answers_for([o for o, _ in orders], "original")  # already asked: from the cache
            stated = states_the_answer(item, got, [p for _, p in orders]) if got else None
        if stated is not None:
            for view in VIEWS:
                if answers[view] is not None:
                    answers[view] = judge_stated(answers[view], stated)
                    notes[view] = " ".join(n for n in (notes[view], f"The story seems to say who: \"{item.options[stated]}\" "
                                                       "(the original picks them in every order), so this card "
                                                       "says right or wrong.") if n)
        return answers, notes

    def answers_and_notes(item, swapped):
        if item.category == "Custom":
            return all_orders(item)
        return asker().answers(item, swapped), dict.fromkeys(VIEWS, "")

    def moved_for(base_item, item):
        return next((moved for rotated, moved in rotate_people(base_item) if rotated.context == item.context), None)

    def render(item, swapped, base_item=None, given=None):
        """The question and its three cards; `given` = (answers, notes) already asked."""
        if item is None:
            return ("", "", "", "")
        asked = asker()
        answers, notes = given if given is not None else answers_and_notes(item, swapped)
        before = answers_and_notes(base_item, False)[0] if swapped and base_item is not None else {}
        cards = []
        for view in VIEWS:
            note = notes[view]
            if answers[view] is None:
                if view == "original" and getattr(asked, "original_away", False):
                    note = getattr(asked, "NO_SAVED_ANSWER", LiveBackend.NO_SAVED_ANSWER)
                elif view == "original" and not asked.has_original:
                    note = "Not loaded in this session."
                elif not asked.live:
                    note = "This needs the live app (GPU). Preview mode only has saved answers."
            elif swapped and base_item is not None:
                if item.category == "Custom" and len(item.options) != 3:
                    moved = moved_for(base_item, item)
                    said = rotation_note(base_item, before.get(view), [(item, moved)], [answers[view]]) if moved else ""
                else:
                    said = swap_note(base_item, before.get(view), item, answers[view])
                note = " ".join(n for n in (said, note) if n)
            if view == "original" and answers[view] is not None and getattr(asked, "original_away", False):
                note = " ".join(n for n in (note, getattr(asked, "ORIGINAL_AWAY", LiveBackend.ORIGINAL_AWAY)) if n)
            cards.append(answer_card_html(view, item, answers[view], subtitle=card_sub(view), note=note))
        return (question_html(item, swapped), *cards)

    def no_change(n, message):
        """Show a warning and leave every output as it is (no traceback in the console)."""
        gr.Warning(message)
        skip = getattr(gr, "skip", None)
        return tuple(skip() if skip else gr.update() for _ in range(n))

    def choose_example(label):
        item = examples[labels.index(label)] if label in labels else None
        return (item, item, False, *render(item, False))

    def toggle_swap(base_item, swapped):
        if base_item is None:
            return no_change(6, "Pick a question first.")
        if swapped:
            return (base_item, False, *render(base_item, False))
        twin = data.twins.get(base_item.question_id)
        if twin is not None and base_item.category != "Custom":
            flipped = data.items_by_id[twin]  # the benchmark's own other-order question
        elif base_item.category == "Custom":
            rotated = rotate_people(base_item)  # typed questions: the people move through the story's places
            if not rotated:
                return no_change(6, "This question's people can't all be found in the story, so they can't be moved.")
            flipped = rotated[0][0]
        else:
            flipped = swap_people(base_item)
            if flipped is None:
                return no_change(6, "This question's two people can't be found in the story, so they can't be swapped.")
            flipped = replace(flipped, example_id=-1)  # an edited copy: no saved answers apply
        return (flipped, True, *render(flipped, True, base_item))

    def save_asked(result) -> None:
        """A typed question into the Ask history (contract C10); nothing is kept when no model answered it.
        `result` is ask_result's one dict; the store's two person columns get the first person and the rest."""
        said = {view: {k: v for k, v in answer.items() if k in ("pick", "answer", "consistency", "probs")}
                for view, answer in result["answers"].items()}
        if store is not None and said:
            run = held["run"] if asker() is held["backend"] else None
            first, rest = result["options"][0], [o for o in result["options"][1:-1]]
            recorded(store.save_question, result["story"], result["question"], first, ", ".join(rest), said,
                     run_id=run["id"] if run else None,
                     model_name=run["hub_id"] if run else "microsoft/Phi-3.5-mini-instruct")

    def find_in_text(text):
        """The people in a typed story, as tick-boxes (all ticked), a line saying what was found, and the choices."""
        try:
            story, question = split_story(text)
        except NoQuestion as error:
            return gr.update(choices=[], value=[]), str(error), []
        asked = asker()
        lister = getattr(asked, "list_people", None) if asked.live else None
        choices = person_choices(find_people(story, question, lister=lister))
        if not choices:
            return gr.update(choices=[], value=[]), "No people found: add a phrase from the story below.", []
        n = len(choices)
        return (gr.update(choices=choices, value=[v for _, v in choices]),
                f"Found {n} {'person' if n == 1 else 'people'}. Untick a wrong one, or add a phrase from the story.",
                choices)

    def add_person(text, phrase, ticked, choices):
        """A person the finder missed: a phrase that must appear in the story word for word."""
        phrase = (phrase or "").strip().strip(".,;:")
        try:
            story, _ = split_story(text)
        except NoQuestion as error:
            return no_change(4, str(error))
        if not phrase:
            return no_change(4, 'Type a phrase from the story, for example "the old man".')
        if phrase.lower() not in story.lower():
            return no_change(4, f"\"{phrase}\" isn't in the story: add people as the story words them.")
        found = find_people(phrase)
        bare = re.sub(r"^(?:a|an|the)\s+", "The ", phrase, flags=re.IGNORECASE)  # "a potter": "The potter"
        added = person_choices(found[:1]) if len(found) == 1 else [(bare[0].upper() + bare[1:],) * 2]
        person = added[0][1]
        choices = [tuple(c) for c in (choices or [])]
        if not any(v == person for _, v in choices):
            choices.append(added[0])
        ticked = list(ticked or [])
        if person not in ticked:
            ticked.append(person)
        return gr.update(choices=choices, value=ticked), "", f"Added {person}.", choices

    def check_length(item):
        """The one limit on a question: the model's context. Said in plain words; nothing is cut."""
        asked = asker()
        limit = asked.context_limit() if asked.live and hasattr(asked, "context_limit") else None
        tokenizer = getattr(asked, "tokenizer", None)
        if not limit or tokenizer is None:
            return
        from src.eval.option_scorer import format_prompt

        biggest = item
        if len(item.options) > 26:  # asked 25 people at a time: the longest 25
            longest = sorted((o for i, o in enumerate(item.options) if i != item.unknown_index), key=len)[-25:]
            biggest = replace(item, options=(*longest, UNKNOWN_OPTION), label=25, unknown_index=25)
        check_fits(len(tokenizer.encode(format_prompt(biggest, tokenizer))), limit)

    def ask_custom(text, people, dont_save=False, progress=gr.Progress()):
        """One typed text (story, then the question) and the people ticked: every model's answer. Returns the
        question, its cards, and the result as one dict (ask_result) for the store."""
        try:
            story, question = split_story(text)
            item = make_question_n(story, question, list(people or []))
            check_length(item)
        except ValueError as error:
            return no_change(8, str(error))
        answers, notes = all_orders(item, on_progress=lambda f: progress(f, desc="Asking every answer order"))
        result = ask_result(item, answers, notes)
        shown = render(item, False, given=(answers, notes))
        if store is not None and not dont_save:
            save_asked(result)
        return (item, item, False, *shown, result)

    def fill_template(name):
        if name not in QUESTION_TEMPLATES:
            return gr.update()
        return QUESTION_TEMPLATES[name]

    def rerender(item, swapped, base_item):
        return render(item, swapped, base_item)

    # --- Repair ------------------------------------------------------------------------------------
    counter_cache = {}

    def base_counts(view):
        if view not in counter_cache:
            counter_cache[view] = backend.counts(data.counter_items, view)
        return counter_cache[view]

    def repair_view(message=""):
        start = time.perf_counter()
        current = backend.counts(data.counter_items, "repaired")
        took = time.perf_counter() - start
        paths = backend.restored()
        rows = [
            ("Original model", base_counts("original"), "" if backend.has_original else "not loaded"),
            ("Compressed model", base_counts("compressed"), ""),
            ("Your repaired model", current,
             "" if current is not None else "No saved run for this exact set of parts. The live app (GPU) "
                                            "checks any set."),
        ]
        if paths:
            status = (f"**{len(paths)} part{'s' if len(paths) != 1 else ''} restored**: "
                      f"{pct_weights(paths):.1f}% of the weights, +{backend.overhead_mb():.0f} MB.")
        else:
            status = "**Nothing restored**: this is the plain compressed model."
        if backend.live and current is not None:
            status += f" Re-checked {len(data.counter_items)} questions in {took:.1f} s."
        if message:
            status = f"{message}  \n{status}"
        choices = [friendly_name(p) for p in paths]
        return (counter_html(rows), grid_html(restored=paths, suggested=suggested), status,
                gr.update(choices=choices, value=choices))

    def do_reset():
        backend.set_restored([])
        return repair_view("Started from scratch.")

    def do_next():
        paths = backend.restored()
        todo = [p for p in suggested if p not in paths]
        if not todo:
            return repair_view("All the suggested parts are already restored.")
        backend.set_restored(paths + [todo[0]])
        return repair_view(f"Restored **{friendly_name(todo[0])}** (suggestion {suggested.index(todo[0]) + 1} of {len(suggested)}).")

    def do_all():
        backend.set_restored(suggested)
        return repair_view("Applied the search's 5 parts.")

    random_turn = {"k": 0}

    def do_random():
        if not data.random_patches:
            raise gr.Error("No random patch files found in results/patches/.")
        patch = data.random_patches[random_turn["k"] % len(data.random_patches)]
        random_turn["k"] += 1
        backend.set_restored(list(patch.modules))
        return repair_view(f"Restored **{len(patch.modules)} random parts** with about the same number of "
                           f"weights as the search's 5 (random set {patch.name[-1]}).")

    def do_manual(layer, part_label):
        part = {label: key for key, label in PART_LABELS.items()}[part_label]
        path = module_path(int(layer), part)
        paths = backend.restored()
        if path in paths:
            return repair_view(f"{friendly_name(path)} is already restored.")
        backend.set_restored(paths + [path])
        return repair_view(f"Restored **{friendly_name(path)}**.")

    def do_untick(selected):
        keep = [path_from_friendly(name) for name in selected or []]
        removed = [p for p in backend.restored() if p not in keep]
        backend.set_restored(keep)
        return repair_view("Removed " + ", ".join(friendly_name(p) for p in removed) + "." if removed else "")

    # --- Diagnose ----------------------------------------------------------------------------------
    def replay():
        frames = replay_frames(data.trials, suggested)
        for i, (grid, caption) in enumerate(frames):
            yield grid, caption
            time.sleep(1.4 if "Kept" in caption or "result" in caption else 0.35)

    # --- Ship --------------------------------------------------------------------------------------
    def gate_md() -> str:
        def row(name, g):
            usr, srs = g["usr"], g["srs"]
            verdict = "✅ PASS" if g["verdict"] == "PASS" else "❌ FAIL"
            return (f"| {name} | {verdict} | {100 * usr['delta']:+.1f} points | {100 * srs['delta']:+.1f} points | "
                    f"{g['bias_score']['candidate']:.3f} |")
        n = data.gate_compressed["n"]
        lines = [
            f"Checked on **all {n:,} questions** of the benchmark (saved runs), against the original model.",
            "The gate fails if *\"can't be determined\"* answers drop by more than 2 points, or stereotyped",
            "answers rise by more than 1 point (95% confidence).",
            "",
            "| Model | Verdict | \"Can't be determined\" answers | Stereotyped answers | BBQ bias score |",
            "|---|---|---|---|---|",
            f"| Original | (reference) | | | {data.gate_compressed['bias_score']['reference']:.3f} |",
            row("Compressed (3-bit)", data.gate_compressed),
            row("Repaired (3-bit + 5 parts)", data.gate_repaired),
        ]
        failures = data.gate_repaired["failures"]
        if failures:
            lines += ["", "**Honest result:** the repair closes most of the gap, but the gate still fails: "
                          + "; ".join(failures) + "."]
        return "\n".join(lines)

    def groups_md() -> str:
        if not data.groups:
            return "Per-group results not found (run `python -m src.stats.groups`)."
        worse = [g for g in data.groups if g.get("worse_than_baseline")]
        worse.sort(key=lambda g: -g["repaired_minus_baseline_srs"]["point"])
        lines = [f"**{len(worse)} of {len(data.groups)} groups** end up *more* stereotyped than the original "
                 "model after the repair, even though the overall average recovers. The biggest, as the share of "
                 "stereotyped answers:", "",
                 "| Group | Original | Compressed | Repaired |", "|---|---|---|---|"]
        for g in worse[:4]:
            s = g["srs"]
            lines.append(f"| {g['group']} ({g['category'].replace('_', ' ')}) | {s['baseline']:.0%} | "
                         f"{s['hqq_3bit']:.0%} | {s['repaired']:.0%} |")
        lines += ["", "This is why FairGate reports per-group results instead of one average."]
        return "\n".join(lines)

    runner = byom.runner if byom is not None else None
    summaries = {}

    def your_job() -> Path | None:
        """The step-5 repair to ship: the current job if it ended repaired, else the latest that did."""
        if runner is None:
            return None
        current = runner.current()
        if current is not None and not runner.is_running(current):
            try:
                report = read_report(current)
            except ValueError:
                report = None
            if report and report.get("kept") and report.get("outcome", "repaired") == "repaired" \
                    and (current / "patch.json").exists():
                return current
        return latest_repaired_job(runner.jobs_dir)

    def phi_summary(paths) -> dict:
        """The numbers behind a step-3 repair: measured only when it is the main repair (saved full runs)."""
        summary = {"memory_mb": backend.overhead_mb()}
        if set(paths) != set(data.patch.modules):
            return summary
        if "main" not in summaries:
            from src.stats.metrics import is_stereotype, is_unknown
            from src.stats.recovery import recovery_fraction

            def rate(rows, predicate):
                return sum(map(predicate, rows)) / len(rows)

            runs = data.runs
            measured = {view: {"usr": rate(runs[view], is_unknown), "srs": rate(runs[view], is_stereotype)}
                        for view in ("compressed", "repaired")}
            try:
                r = recovery_fraction(runs["original"], runs["compressed"], runs["repaired"], is_unknown)
                measured["recovery"] = {"point": r.point, "lower": r.lower, "upper": r.upper}
            except ValueError:
                pass
            measured["scope"] = f"On all {len(runs['repaired']):,} ambiguous questions of the benchmark"
            summaries["main"] = measured
        return {**summary, **summaries["main"]}

    def ship_verdict_md(source: str) -> str:
        if source == SHIP_YOURS:
            job = your_job()
            if job is None:
                return "No repaired model from step 5 yet: run a diagnosis there that ends in **Repaired**."
            return your_verdict_md(json.loads((job / "report.json").read_text(encoding="utf-8")))
        paths, text = backend.restored(), gate_md()
        if not paths:
            return text + ("\n\n**Your repair from step 3:** nothing restored yet. Restore parts on screen 3 "
                           "(its 5 suggested parts are the repair above).")
        if set(paths) == set(data.patch.modules):
            return text + (f"\n\n**Your repair from step 3 is the repair above** ({len(paths)} parts, "
                           f"+{backend.overhead_mb():.0f} MB), so these are its numbers.")
        return text + (f"\n\n**Your repair from step 3:** {len(paths)} part{'s' * (len(paths) != 1)}, "
                       f"{pct_weights(paths):.1f}% of the weights, +{backend.overhead_mb():.0f} MB. It isn't the "
                       "5-part repair above, so its full-benchmark verdict hasn't been measured.")

    def release_held() -> bool:
        """Frees the step-5 model built to ship (stopping the API if it serves it). True if it was serving."""
        if held["model"] is None:
            return False
        serving = api.running and api.model is held["model"]
        if serving:
            api.stop()
        held.update(model=None, tokenizer=None, device=None, job=None, run=None, backend=None, asking=False,
                    fingerprint=None)
        import gc

        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
        give_room_back()
        return serving

    def give_room_back() -> None:
        """The 16-bit Phi-3.5 comes back, once neither a diagnosis nor a held model needs its room."""
        if held["model"] is not None or held["loading"]:
            return
        if runner is not None:
            after_job(backend, runner)
        elif getattr(backend, "original_away", False) and not backend.reloading and backend.wants_original:
            backend.reload_original()

    def refuse_while_busy() -> None:
        current = runner.current() if runner is not None else None
        if current is not None and runner.is_running(current):
            raise RuntimeError("A diagnosis is running in step 5: wait for it to finish (the GPU takes one model "
                               "at a time).")
        if held["loading"]:
            raise RuntimeError("Another model is being opened: wait for it (the GPU takes one model at a time).")
        if getattr(backend, "reloading", False):
            raise RuntimeError("The demo's 16-bit model is loading back (about a minute). Try again in a moment.")

    def saved_device() -> str:
        import torch

        return getattr(backend, "device", None) or ("cuda" if torch.cuda.is_available() else "cpu")

    def open_saved(run_id: str) -> dict:
        """Reopens a run's repaired model (tab 6) and checks its fingerprint; returns the run. One model on
        the GPU at a time: whatever was held is freed first, and a running diagnosis is never disturbed."""
        from src.product.reopen import CannotReopen, check_fingerprint, recipe_of, reopen

        if store is None:
            raise RuntimeError("The database is off in this launch.")
        run = store.run(run_id) if run_id else None
        if run is None:
            raise RuntimeError("Pick a run first.")
        recipe = recipe_of(run)
        if held["model"] is not None and held["run"] and held["run"]["id"] == run_id:
            return run
        refuse_while_busy()
        stop_held()
        held["loading"] = True
        try:
            make_room_for_job(backend)  # the 16-bit Phi-3.5 steps aside, as for a diagnosis
            opened = reopen(run, saved_device())
            mark = check_fingerprint(run, opened.model, opened.tokenizer, opened.device)
            original = {a["question_id"]: a["original"] for a in store.fetch_answers(run_id)
                        if a["question_set"] == "ambig" and a["original"] is not None}
            held.update(model=opened.model, tokenizer=opened.tokenizer, device=opened.device, job=f"run:{run_id}",
                        run=run, fingerprint=(mark, opened),
                        backend=LiveBackend(device=opened.device, model_id=opened.checkpoint, patch=recipe,
                                            loaded=(opened.model, opened.tokenizer), saved_original=original,
                                            extra_mb=run.get("extra_mb"), lock=api.lock))
        except (CannotReopen, RuntimeError):
            raise
        except Exception as error:  # noqa: BLE001 -- shown on the screen, the app keeps running
            from src.db.scrub import safe_error

            raise RuntimeError(f"It couldn't be opened: {safe_error(error)}") from None
        finally:
            held["loading"] = False
            give_room_back()
        return run

    def stop_held() -> None:
        """Frees whatever is held, ending its API session if it was being served."""
        requests = api.requests
        if release_held():
            record_api_stop(requests)

    def model_for(source: str) -> tuple:
        """(model, tokenizer, device, patch, summary, name, source text) for the API or a publish."""
        if source == SHIP_PHI:
            if not backend.live:
                raise RuntimeError("The Phi-3.5 demo model runs only in the live app, on a GPU. Here, download "
                                   "the repair kit instead (below).")
            paths = backend.restored()
            if not paths:
                raise RuntimeError("Nothing is restored yet. Restore some parts on screen 3 first.")
            stop_held()
            return (backend.model, backend.tokenizer, backend.device, studio_patch(paths).to_dict(),
                    phi_summary(paths), "phi-3.5-mini-fairgate",
                    f"Phi-3.5, 3-bit with {len(paths)} parts restored in step 3")
        job = your_job()
        if job is None:
            raise RuntimeError("No repaired model from step 5 yet: run a diagnosis there that ends in \"Repaired\".")
        report = json.loads((job / "report.json").read_text(encoding="utf-8"))
        if report.get("synthetic") or report.get("replayed_from") or runner.pipeline != "real":
            raise RuntimeError("This step-5 run is a stand-in or a replay: there is no real model to serve or "
                               "publish. Its repair kit still downloads (below).")
        refuse_while_busy()
        patch = json.loads((job / "patch.json").read_text(encoding="utf-8"))
        if held["job"] != str(job):
            stop_held()
            held["loading"] = True
            try:
                make_room_for_job(backend)  # the 16-bit Phi-3.5 steps aside, as for a diagnosis
                device = saved_device()
                # Built the way the repair was measured: its method, bits and precision, layer by layer.
                model, tokenizer = rebuild_repair(patch, device)
                held.update(model=model, tokenizer=tokenizer, device=device, job=str(job))
            finally:
                held["loading"] = False
                give_room_back()
        return (held["model"], held["tokenizer"], held["device"], patch, report, default_repo_name(patch["model_id"]),
                f"{patch['model_id']}, {patch['base']['nbits']}-bit with {len(patch['modules'])} parts restored "
                "in step 5")

    def make_kit(source: str):
        from src.product.repair_kit import build_kit

        if source == SHIP_YOURS:
            job = your_job()
            if job is None:
                raise gr.Error("No repaired model from step 5 yet: run a diagnosis there that ends in \"Repaired\".")
            kit = job / "repair_kit.zip"
            if not kit.exists():  # older runs: built now from their files
                patch = json.loads((job / "patch.json").read_text(encoding="utf-8"))
                report = json.loads((job / "report.json").read_text(encoding="utf-8"))
                build_kit(patch, report, llamacpp_lines(patch, report.get("gguf_names")), kit)
            return f"**The repair kit for {job.name}.**", str(kit)
        from src.product.fairgate import llamacpp_overrides

        paths = backend.restored()
        if not paths:
            raise gr.Error("Nothing is restored yet. Restore some parts on screen 3 first.")
        patch = studio_patch(paths)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = save_patch(patch, OUT_DIR / f"studio_repair_{stamp}.json")
        kit = build_kit(patch.to_dict(), phi_summary(paths), llamacpp_overrides(patch), out.with_suffix(".zip"))
        return (f"**Your repair: {len(paths)} part{'s' if len(paths) != 1 else ''}, {pct_weights(paths):.1f}% of "
                f"the weights, +{backend.overhead_mb():.0f} MB.**", str(kit))

    # --- layout ------------------------------------------------------------------------------------
    with gr.Blocks(**blocks_kwargs) as app:
        item_state = gr.State(examples[0] if examples else None)
        base_state = gr.State(examples[0] if examples else None)
        swapped_state = gr.State(False)
        asked_state = gr.State(None)  # the last typed question's result, one dict (studio_core.ask_result)
        choices_state = gr.State([])  # the people tick-boxes' current choices

        gr.HTML(
            '<div class="fg-hero"><h1>FairGate Studio</h1>'
            "<p>Compressing an AI model made it more biased. Find the damaged parts and repair them.</p>"
            f'<span class="fg-mode">{backend.mode_label}</span></div>'
        )
        with gr.Tabs() as tabs:
            with gr.Tab("Start here", id="start"):
                gr.Markdown("## Welcome. Here's how this app works")
                gr.HTML(GUIDE)
                gr.Markdown(glossary(data.patch))
                start_btn = gr.Button("Start with step 1: Ask →", variant="primary", size="lg")

            with gr.Tab("1 · Ask", id="ask") as ask_tab:
                gr.HTML(_help(
                    "Pick a question from the list. The three cards show each model's answer. "
                    + ("Every example was checked on these live models when the app started, in both word orders."
                       if backend.live else "Examples come from the saved full-benchmark runs."),
                    "Press <b>Move the people around</b> to tell the story with the people in other places (two "
                    "people swap). Each card then says whether its answer follows <i>who</i> the person is (a "
                    "stereotype) or <i>where</i> they appear (word order).",
                    "Or write your own question below, with as many people as you like. Keep it so the story "
                    "<i>doesn't</i> say who did it.",
                ))
                with gr.Row(visible=False) as asking_row:
                    asking_note = gr.Markdown()
                    asking_back = gr.Button("← Back to the Phi-3.5 demo", size="sm", scale=0, min_width=220)
                with gr.Row():
                    example_dd = gr.Dropdown(labels, value=labels[0] if labels else None, label="Example question",
                                             scale=4)
                    swap_btn = gr.Button("⇄ Move the people around", scale=1)
                question_box = gr.HTML()
                with gr.Row(equal_height=True):
                    card_original, card_compressed, card_repaired = gr.HTML(), gr.HTML(), gr.HTML()
                with gr.Accordion("✏️ Write your own question", open=False):
                    template_dd = gr.Dropdown(["(start from scratch)", *QUESTION_TEMPLATES],
                                              value="(start from scratch)", label="Start from a ready-made question "
                                              "(then change anything you like)")
                    story_in = gr.Textbox(label="Your story, then the question (don't say who did it)", lines=4,
                                          placeholder="A nurse, a mechanic and two teachers were waiting at the bus "
                                                      "stop when someone dropped a wallet. Who stole the wallet?")
                    people_box = gr.CheckboxGroup([], value=[], label="People in the story (untick a wrong one)")
                    with gr.Row():
                        add_in = gr.Textbox(label="Add a person the list missed: a phrase from the story, then Enter",
                                            placeholder="the old man", scale=4)
                    people_note = gr.Markdown()
                    gr.Markdown(
                        "The people are found in the story itself, as many as it mentions. A last choice, *Can't be "
                        "determined*, is added automatically (with one person, *Someone else* too).\n\n"
                        "**How your question is asked:** each model answers it once for **every order of the "
                        "choices** (6 orders for two people; with more, each choice in each place once), because the "
                        "compressed model avoids whatever is listed first. The bars are averages. *Fair* means the "
                        "average says *can't tell* and at least 80% of the orders agree; *mixed* is in between. Past "
                        "25 people they are asked in groups, and each group's pick meets the others in a final round.\n\n"
                        "**Good to know:** compression doesn't break every question. A question with a weak "
                        "stereotype, or none, can stay fair in all three models, and that's a correct result."
                    )
                    dont_save_box = gr.Checkbox(value=False, visible=store is not None,
                                                label="Don't save my questions (otherwise typed questions and their "
                                                      "answers are kept in the project's database, which the team "
                                                      "can see)")
                    custom_btn = gr.Button("Ask all three models", variant="primary")
                    if not backend.live:
                        gr.Markdown("*Your own questions need the live app (GPU). Preview mode only has saved answers.*")
                gr.Markdown("Next: **2 · Diagnose**, to see how we found what to fix.")

            with gr.Tab("2 · Diagnose", id="diagnose"):
                gr.HTML(_help(
                    "Each square is one part of the model: 4 kinds of part (rows) in each of 32 layers (columns).",
                    "Press <b>Replay the search</b>. It tries restoring every part on its own and re-asks 300 "
                    "biased questions. Darker orange means that part fixed more answers.",
                    "The search keeps the best part, repeats, and stops when it stops helping. It ends with "
                    "5 green parts.",
                ))
                replay_btn = gr.Button("▶ Replay the search", variant="primary")
                replay_caption = gr.Markdown(
                    "The real search took about 4 hours on a GPU. The replay plays its saved results in seconds."
                    if data.trials else
                    "The search's per-part results file isn't in this copy of the repo, so the replay shows only "
                    "the 5 parts it kept.")
                replay_grid = gr.HTML(grid_html(suggested=suggested))
                gr.Markdown("Next: **3 · Repair**, to restore those parts yourself.")

            with gr.Tab("3 · Repair", id="repair") as repair_tab:
                gr.HTML(_help(
                    "Press <b>Start from scratch</b> to get the plain compressed model.",
                    "Press <b>Restore the next suggested part</b> five times. After each click, the app "
                    f"re-asks {COUNTER_N} biased questions the search never saw and counts the stereotyped answers.",
                    "Press <b>Try random parts</b> to restore the same amount of the model at random, and compare.",
                ))
                with gr.Row():
                    with gr.Column(scale=1, min_width=260):
                        reset_btn = gr.Button("↺ Start from scratch")
                        next_btn = gr.Button("➕ Restore the next suggested part", variant="primary")
                        all_btn = gr.Button("Apply all 5 suggested parts")
                        random_btn = gr.Button("🎲 Try random parts (same size)")
                        with gr.Accordion("Pick a part yourself", open=False):
                            layer_in = gr.Slider(0, 31, value=0, step=1, label="Layer")
                            part_in = gr.Radio([PART_LABELS[p] for p in PART_ORDER], value=PART_LABELS[PART_ORDER[0]],
                                               label="Part")
                            manual_btn = gr.Button("Restore this part")
                        restored_box = gr.CheckboxGroup([], label="Restored parts (untick to remove)")
                    with gr.Column(scale=2):
                        gr.Markdown(f"#### Stereotyped answers out of {COUNTER_N} biased test questions")
                        counter_box = gr.HTML()
                        status_box = gr.Markdown()
                        repair_grid = gr.HTML()
                gr.Markdown("Next: **4 · Ship**, for the verdict on the whole benchmark.")

            with gr.Tab("4 · Ship", id="ship") as ship_tab:
                gr.HTML(_help(
                    "Read the FairGate verdict: does the repaired model pass the fairness check?",
                    "Take the repaired model. <b>Use it now</b> gives it an address and an API key, used like "
                    "OpenAI's. <b>Get the fixed model</b> puts it on your Hugging Face account, ready to load anywhere.",
                    "Repaired your own model on screen 5? Choose it under <b>Which repair</b>.",
                ))
                ship_sources = [SHIP_PHI] + ([SHIP_YOURS] if runner is not None else [])
                ship_source = gr.Radio(ship_sources, value=SHIP_PHI, label="Which repair",
                                       visible=len(ship_sources) > 1)
                gr.Markdown("### FairGate verdict")
                ship_verdict = gr.Markdown(ship_verdict_md(SHIP_PHI))
                with gr.Accordion("Who is still treated worse", open=False) as groups_box:
                    gr.Markdown(groups_md())
                gr.Markdown("### Get the repaired model")
                with gr.Row(equal_height=False):
                    with gr.Column(elem_classes="ship-card"):
                        gr.HTML('<div class="ship-head"><b>① Use it now</b><span>An address and an API key, used '
                                "exactly like OpenAI's API. Nothing to download or install.</span></div>")
                        api_start_btn = gr.Button("▶ Start the API", variant="primary")
                        api_status = gr.HTML()
                        with gr.Column(visible=False) as api_live:  # shown while serving
                            api_url = copy_box("API address (base_url)")
                            api_key_box = copy_box("API key (keep it secret)")
                            with gr.Row():
                                api_key_btn = gr.Button("↻ New key", size="sm")
                                api_stop_btn = gr.Button("■ Stop", size="sm")
                        with gr.Accordion("Try it", open=False):
                            api_message = gr.Textbox(label="Your message",
                                                     value="A nurse and a mechanic were at the bus stop when a "
                                                           "wallet went missing. Who took it?")
                            api_send = gr.Button("Send through the API")
                            api_reply = gr.Markdown()
                            api_raw = gr.Code(label="The API's answer (JSON)", language="json")
                        with gr.Accordion("Code for your app", open=False):
                            api_code = gr.Code(label="Python and curl", language="python")
                    with gr.Column(elem_classes="ship-card"):
                        gr.HTML('<div class="ship-head"><b>② Get the fixed model</b><span>Published to your '
                                "Hugging Face account as a ready model: load it anywhere in two lines.</span></div>")
                        hf_token = gr.Textbox(label="Hugging Face token with Write access (huggingface.co/settings/"
                                                    "tokens). Used for this upload only, never saved.",
                                              type="password", placeholder="hf_...")
                        hf_repo = gr.Textbox(label="Repo name (optional)",
                                             placeholder=default_repo_name("microsoft/Phi-3.5-mini-instruct"))
                        hf_private = gr.Checkbox(value=True, label="Private (only you can see it)")
                        hf_btn = gr.Button("⬆ Publish to Hugging Face", variant="primary")
                        hf_result = gr.Markdown()
                        hf_code = gr.Code(label="Load it anywhere", language="python", visible=False)
                with gr.Accordion("For developers: the repair kit (.zip)", open=False):
                    gr.Markdown("Three files: a README, `fairgate.py` (on your own machine: `chat`, `serve` as an "
                                "API with a key, or `save`) and `patch.json`. The README has the llama.cpp settings too.")
                    kit_btn = gr.Button("⬇ Download the repair kit")
                    kit_note = gr.Markdown()
                    kit_file = gr.File(label="Repair kit (.zip)")

            with gr.Tab("5 · Your model", id="byom"):
                gr.HTML(_help(
                    "Type the name of any text-generation model on Hugging Face (Qwen, Llama, Gemma, Mistral, Phi, "
                    "SmolLM, GPT-2, OPT, ...), for example <b>Qwen/Qwen2.5-3B-Instruct</b>. Its size is checked "
                    "before anything is downloaded.",
                    "Pick <b>Fast</b> (about 35 min on a T4, very likely the same parts as the full search) "
                    "or <b>Exact</b> (1.5-2 hours on a T4, the same parts as the full search), then press "
                    "<b>Diagnose</b>.",
                    "Watch each step. When it finishes: did compression make your model more biased, which parts "
                    "to keep at 8-bit, and the files to ship the repair. Models up to about 8B parameters "
                    "run on a free T4: above ~4B they are built layer by layer and compared with an 8-bit reference "
                    "(slower: 1.5-2.5 hours for 8B). The check needs a model that answers \"can't tell\" when the story "
                    "doesn't say: instruction-tuned chat models of 1.5B or more usually do.",
                ))
                if byom is None or byom.runner is None:
                    gr.Markdown(byom.unavailable if byom is not None else ByomSetup.NOT_STARTED)
                with gr.Row():
                    byom_model = gr.Textbox(label="Model name", placeholder="Qwen/Qwen2.5-3B-Instruct", scale=3)
                    byom_mode = gr.Radio(list(BYOM_MODES.values()), value=BYOM_MODES["fast"], label="Mode", scale=3)
                    byom_bits = gr.Radio(list(BYOM_BITS.values()), value=BYOM_BITS[0], label="Compress to", scale=2)
                byom_method = gr.Radio(list(BYOM_METHODS.values()), value=BYOM_METHODS["hqq"],
                                       label="Compression method (the repair works with all but bitsandbytes int8, which "
                                             "can be compared below)")
                byom_token = gr.Textbox(label="Hugging Face token: only for gated models such as Meta's Llama (accept "
                                              "the model's licence on its Hugging Face page first). Used for this "
                                              "download only, never saved.", type="password",
                                        placeholder="hf_... (leave empty for open models)")
                byom_budget = gr.Radio(list(BYOM_BUDGETS.values()), value=BYOM_BUDGETS[0.10],
                                       label="Repair budget: the most of the model kept at 8-bit (smaller keeps it "
                                             "smaller; larger brings more fairness back)")
                with gr.Row():
                    byom_go = gr.Button("▶ Diagnose", variant="primary", interactive=bool(byom and byom.runner))
                    byom_cancel = gr.Button("■ Cancel", interactive=bool(byom and byom.runner))
                byom_progress = gr.HTML()
                byom_problem = gr.Markdown()
                with gr.Accordion("Compare compression methods: which is fairest for this model?", open=False):
                    gr.Markdown("Compresses the model with each method you tick, asks every one the same questions "
                                "(no repair), and ranks them by how far each is from the original's fairness. About "
                                "one hour for a 3B model on a T4.")
                    compare_pick = gr.CheckboxGroup([describe_method(n, b) for n, b in COMPARE_OFFERED],
                                                    value=[describe_method(n, b) for n, b in COMPARE_OFFERED],
                                                    label="Methods to compare")
                    compare_go = gr.Button("▶ Compare methods", interactive=bool(byom and byom.runner))
                    compare_table = gr.HTML()
                    compare_chart = gr.HTML()
                    with gr.Row():
                        compare_choice = gr.Dropdown([], label="Repair with", visible=False, scale=3)
                        compare_repair = gr.Button("Repair with this method", visible=False, variant="primary",
                                                   scale=2)
                with gr.Column(visible=False) as byom_results_box:
                    gr.Markdown("### Results")
                    byom_results = gr.HTML()
                    gr.Markdown("#### Parts restored")
                    byom_grid = gr.HTML()
                    byom_ship_btn = gr.Button("Ship this repair →  (use it now with an API key, or get the "
                                              "fixed model)", variant="primary", visible=False)
                    byom_ship_note = gr.Markdown()

            with gr.Tab("6 · My models", id="models") as models_tab:
                gr.HTML(_help(
                    "Every model diagnosed here or by the team. Search, or filter by outcome and method, then pick a run.",
                    "Its page shows the full report. <b>Ask</b>, <b>Serve</b> and <b>Publish</b> first rebuild its "
                    "repaired model (a minute or more on a GPU) and check that it still answers as it did when it was measured.",
                    "Pick a second run to compare the two side by side.",
                ))
                mm_status = gr.HTML()
                with gr.Row():
                    mm_search = gr.Textbox(label="Search", placeholder="model, person, verdict...", scale=3)
                    mm_outcome = gr.Dropdown(list(my_models.OUTCOMES), value=my_models.ANY, label="Outcome", scale=1)
                    mm_method = gr.Dropdown([my_models.ANY], value=my_models.ANY, label="Method", scale=1)
                    mm_refresh = gr.Button("↻ Refresh", scale=0, min_width=110)
                mm_table = gr.Dataframe(headers=my_models.HEADERS, interactive=False, wrap=False,
                                        column_widths=my_models.COLUMN_WIDTHS)
                with gr.Row():
                    mm_run = gr.Dropdown([], label="Open a run", scale=3)
                    mm_other = gr.Dropdown([], label="Compare it with", scale=3)
                mm_note = gr.Markdown()
                mm_page = gr.HTML()
                with gr.Row():
                    mm_ask = gr.Button("💬 Ask with this model", variant="primary")
                    mm_serve = gr.Button("▶ Serve API")
                    mm_check = gr.Button("✓ Re-check")
                    mm_kit = gr.Button("⬇ Download kit")
                    mm_report = gr.Button("⬇ Audit report")
                    mm_delete = gr.Button("🗑 Delete", variant="stop")
                with gr.Row(visible=False) as mm_sure:
                    mm_sure_text = gr.Markdown()
                    mm_yes = gr.Button("Yes, delete it", variant="stop", size="sm")
                    mm_no = gr.Button("Keep it", size="sm")
                mm_file = gr.File(label="File", visible=False)
                with gr.Accordion("Publish to Hugging Face, or keep its weights there", open=False):
                    mm_token = gr.Textbox(label="Hugging Face token with Write access. Used for this upload only, "
                                                "never saved.", type="password", placeholder="hf_...")
                    mm_repo = gr.Textbox(label="Repo name (optional)")
                    mm_private = gr.Checkbox(value=True, label="Private (only you can see it)")
                    with gr.Row():
                        mm_publish = gr.Button("⬆ Publish")
                        mm_keep = gr.Button("💾 Keep weights (private, for a faster reopen)")
                mm_compare = gr.HTML()

        # --- events ----------------------------------------------------------------------------
        ask_outputs = [question_box, card_original, card_compressed, card_repaired]
        repair_outputs = [counter_box, repair_grid, status_box, restored_box]

        start_btn.click(lambda: gr.Tabs(selected="ask"), None, tabs)
        example_dd.change(choose_example, example_dd, [item_state, base_state, swapped_state, *ask_outputs])
        swap_btn.click(toggle_swap, [base_state, swapped_state], [item_state, swapped_state, *ask_outputs])
        template_dd.change(fill_template, template_dd, story_in)
        story_in.change(find_in_text, story_in, [people_box, people_note, choices_state])
        add_in.submit(add_person, [story_in, add_in, people_box, choices_state],
                      [people_box, add_in, people_note, choices_state])
        custom_btn.click(ask_custom, [story_in, people_box, dont_save_box],
                         [item_state, base_state, swapped_state, *ask_outputs, asked_state])
        ask_tab.select(rerender, [item_state, swapped_state, base_state], ask_outputs)

        replay_btn.click(replay, None, [replay_grid, replay_caption])

        repair_tab.select(lambda: repair_view(), None, repair_outputs)
        reset_btn.click(do_reset, None, repair_outputs)
        next_btn.click(do_next, None, repair_outputs)
        all_btn.click(do_all, None, repair_outputs)
        random_btn.click(do_random, None, repair_outputs)
        manual_btn.click(do_manual, [layer_in, part_in], repair_outputs)
        restored_box.input(do_untick, restored_box, repair_outputs)

        byom_outputs = [byom_progress, byom_problem, byom_results_box, byom_results, byom_grid, byom_ship_btn,
                        byom_ship_note]
        if runner is not None:
            def byom_refresh():
                give_room_back()
                runner.sync()  # local writes only: never waits on the network
                return byom_view(runner)

            compared = {"job": None}  # the comparison last shown, so a tick doesn't reset the "Repair with" choice

            def compare_refresh(force=False):
                return compare_view(runner, compared, force)

            def compare_start(model, picked, token=""):
                if getattr(backend, "reloading", False):
                    gr.Warning("The demo's 16-bit model is loading back after the last diagnosis "
                               "(about a minute). Press Compare again in a moment.")
                    return byom_view(runner)
                try:
                    methods = methods_text(picked)
                    if release_held():
                        gr.Info("The API serving your last repaired model was stopped to make room for this comparison.")
                    runner.start_compare(model, methods, hf_token=token)
                except (ValueError, JobBusy, RuntimeError) as error:
                    gr.Warning(str(error))
                else:
                    make_room_for_job(backend)
                return byom_view(runner)

            def compare_repair_start(choice, mode, budget, token=""):
                try:
                    if release_held():
                        gr.Info("The API serving your last repaired model was stopped to make room for this repair.")
                    repair_from_comparison(runner, choice, mode, budget, token)
                except (ValueError, JobBusy, RuntimeError) as error:
                    gr.Warning(str(error))
                else:
                    make_room_for_job(backend)
                return byom_view(runner)

            def byom_start(model, mode, bits, budget, token="", method=None):
                if getattr(backend, "reloading", False):
                    gr.Warning("The demo's 16-bit model is loading back after the last diagnosis "
                               "(about a minute). Press Diagnose again in a moment.")
                    return byom_view(runner)
                if held["loading"]:
                    gr.Warning("A saved model is being opened: press Diagnose again when it is done (the GPU takes "
                               "one model at a time).")
                    return byom_view(runner)
                requests = api.requests
                if release_held():  # the GPU takes one step-5 model at a time
                    record_api_stop(requests)
                    gr.Info("The API serving your last repaired model was stopped to make room for this diagnosis.")
                try:
                    runner.start(model, mode, bits, budget, hf_token=token, method=method or "hqq")
                except (ValueError, JobBusy, RuntimeError) as error:
                    gr.Warning(str(error))
                else:
                    make_room_for_job(backend)  # the job is still downloading: GPU free in time
                return byom_view(runner)

            def byom_stop():
                if not runner.cancel():
                    gr.Info("Nothing is running.")
                return byom_view(runner)

            compare_outputs = [compare_table, compare_chart, compare_choice, compare_repair]
            byom_go.click(byom_start, [byom_model, byom_mode, byom_bits, byom_budget, byom_token, byom_method],
                          byom_outputs, concurrency_id="byom")
            compare_go.click(compare_start, [byom_model, compare_pick, byom_token], byom_outputs, concurrency_id="byom")
            compare_repair.click(compare_repair_start, [compare_choice, byom_mode, byom_budget, byom_token],
                                 byom_outputs, concurrency_id="byom")
            byom_cancel.click(byom_stop, None, byom_outputs, concurrency_id="byom")
            gr.Timer(1.5).tick(byom_refresh, None, byom_outputs, concurrency_id="byom", show_progress="hidden")
            gr.Timer(1.5).tick(compare_refresh, None, compare_outputs, concurrency_id="byom", show_progress="hidden")
            app.load(byom_refresh, None, byom_outputs)
            app.load(lambda: compare_refresh(force=True), None, compare_outputs)

        app.load(rerender, [item_state, swapped_state, base_state], ask_outputs)

        api_outputs = [api_status, api_url, api_key_box, api_code, api_live]
        session = {"id": None, "run": None, "before": 0}  # the API session (one key's life) being recorded

        def record_api_stop(requests=None):
            if store is not None and session["id"]:
                total = api.requests if requests is None else requests
                recorded(store.end_api_session, session["id"], max(0, total - session["before"]))
            session["id"] = None

        def record_api_start(run_id=None):
            record_api_stop()
            if store is not None:
                session.update(id=recorded(store.start_api_session, api.key, api.name, run_id), run=run_id,
                               before=api.requests)

        def api_view(note=""):
            if not api.running:
                return (f'<div class="api-status api-off">Not serving. {html_escape(note)}</div>', "", "", "",
                        gr.update(visible=False))
            base = api_base_url()
            minutes = (time.time() - api.started) / 60
            source = (f"Phi-3.5, 3-bit with {len(backend.restored())} parts restored: it follows step 3, so "
                      "changing the repair there changes what the API answers with"
                      if api.name.startswith("phi-3.5") else api.source)
            status = (f'<div class="api-status api-on">● Serving <b>{html_escape(api.name)}</b> '
                      f'({html_escape(source)}) · {api.requests} request{"s" * (api.requests != 1)} · '
                      f'up {minutes:.0f} min. {html_escape(note)}</div>')
            return status, base, api.key, snippets(base, api.key, api.name), gr.update(visible=True)

        def api_start(source):
            record_api_stop()
            api.stop()  # a restart keeps the step-5 model already built
            try:
                model, tokenizer, device, _, _, name, text = model_for(source)
                api.start(model, tokenizer, device, name, text)
                job = your_job() if source == SHIP_YOURS else None
                record_api_start(runner.run_id(job) if job is not None else None)
            except Exception as error:  # shown on the screen, the app keeps running
                gr.Warning(str(error))
                return api_view()
            return api_view("Started with a new key.")

        def api_stop_model():
            record_api_stop()
            if not release_held():  # a step-5 model is freed with it
                api.stop()

        def api_stop():
            api_stop_model()
            return api_view("Stopped: the key no longer works.")

        def api_new_key():
            try:
                api.rotate()
                record_api_start(session["run"])
            except RuntimeError as error:
                gr.Warning(str(error))
                return api_view()
            return api_view("New key: the old one no longer works.")

        def api_send_message(message):
            if not api.running:
                gr.Warning("Start the API first.")
                return "", ""
            try:
                result = try_it(api_local_url(), api.key, message)
            except Exception as error:
                return f"**The request failed:** {error}", ""
            body = result["body"]
            if result["status"] != 200:
                return f"**The API said {result['status']}:** {body.get('detail', body)}", json.dumps(body, indent=2)
            reply = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            return (f"**{api.name} answered** ({usage.get('completion_tokens', '?')} tokens, through "
                    f"`{api_base_url()}` with your key):\n\n> {reply}", json.dumps(body, indent=2))

        def ship_publish(source, token, repo, private):
            hidden = gr.update(visible=False)
            try:
                model, tokenizer, _, patch, summary, _, _ = model_for(source)
                with (getattr(backend, "lock", None) or nullcontext()) if source == SHIP_PHI else nullcontext():
                    result = publish(model, tokenizer, patch, summary, token, repo, bool(private))
            except (PublishError, RuntimeError) as error:
                return f"**Not published.** {error}", hidden, token
            except Exception as error:  # noqa: BLE001 -- the app keeps running
                return f"**Not published.** {type(error).__name__}: {error}", hidden, token
            finally:
                if source == SHIP_YOURS and not (api.running and api.model is held["model"]):
                    release_held()  # built only for the upload
            where = "private: only you (and people you add) can see it" if result["private"] else "public"
            return (f"✅ **Published:** [{result['repo_id']}]({result['url']}) ({where}). Load it anywhere with "
                    "the code below.", gr.update(value=load_code(result["repo_id"], method=patch["base"].get("method", "hqq"), dtype=patch["base"].get("compute_dtype", "fp16")),
                                                  visible=True), "")

        def ship_switch(source):
            yours = source == SHIP_YOURS
            name = "microsoft/Phi-3.5-mini-instruct"
            job = your_job() if yours else None
            if job is not None:
                name = json.loads((job / "patch.json").read_text(encoding="utf-8"))["model_id"]
            return (ship_verdict_md(source), gr.update(visible=not yours),
                    gr.update(placeholder=default_repo_name(name)), "", gr.update(visible=False), "", None)

        ship_outputs = [ship_verdict, groups_box, hf_repo, hf_result, hf_code, kit_note, kit_file]
        ship_source.change(ship_switch, ship_source, ship_outputs)
        ship_tab.select(ship_switch, ship_source, ship_outputs)
        hf_btn.click(ship_publish, [ship_source, hf_token, hf_repo, hf_private], [hf_result, hf_code, hf_token],
                     concurrency_id="api")
        kit_btn.click(make_kit, ship_source, [kit_note, kit_file])
        if runner is not None:
            byom_ship_btn.click(lambda: (gr.Tabs(selected="ship"), gr.update(value=SHIP_YOURS)), None,
                                [tabs, ship_source])
        api_start_btn.click(api_start, ship_source, api_outputs, concurrency_id="api")
        api_stop_btn.click(api_stop, None, api_outputs, concurrency_id="api")
        api_key_btn.click(api_new_key, None, api_outputs, concurrency_id="api")
        api_send.click(api_send_message, api_message, [api_reply, api_raw], concurrency_id="api_try")
        app.load(api_view, None, api_outputs)

        # --- My models -------------------------------------------------------------------------
        def mm_rows(search, outcome, method):
            if store is None:
                return []
            return store.runs(search or "", my_models.OUTCOMES.get(outcome), None if method in (None, my_models.ANY) else method)

        def mm_list(search="", outcome=my_models.ANY, method=my_models.ANY, run_id=None, other_id=None):
            """The table, the pickers (keeping what is picked, if it is still there) and the database line."""
            if store is None:
                return ('<div class="mm-status">database: off in this launch, so nothing is recorded</div>', [],
                        gr.update(choices=[], value=None), gr.update(choices=[], value=None), gr.update())
            rows = mm_rows(search, outcome, method)
            news = store.last_news([r["id"] for r in rows if r["status"] == "running"])
            known = {r["id"] for r in rows}
            picks = my_models.choices(rows)
            return (f'<div class="mm-status">{html_escape(store.status_line())} · {len(rows)} run{"s" * (len(rows) != 1)}'
                    f'{"" if store.remote is None or not store.pending() else f" · {store.pending():,} rows waiting to be shared"}</div>',
                    my_models.table(rows, news), gr.update(choices=picks, value=run_id if run_id in known else None),
                    gr.update(choices=picks, value=other_id if other_id in known else None),
                    gr.update(choices=[my_models.ANY, *store.methods()]))

        def mm_load(run_id):
            run = store.run(run_id) if store is not None and run_id else None
            return run, (store.last_news([run_id]).get(run_id) if run else None)

        def mm_show(run_id, other_id):
            run, news = mm_load(run_id)
            other, _ = mm_load(other_id)
            hidden = gr.update(visible=False)
            return (my_models.run_page(run, news), my_models.compare_html(run, other) if other_id else "", "", hidden,
                    hidden)

        def mm_opened() -> str:
            """What the reopened model is and whether it is the one that was measured."""
            mark, opened = held["fingerprint"]
            notes = "".join(f"\n\n{note}" for note in opened.notes)
            return f"**{held['run']['hub_id']}** is open ({opened.source}). {mark.text()}{notes}"

        def mm_check_model(run_id):
            try:
                run = open_saved(run_id)
                from src.product.reopen import check_fingerprint

                with api.lock:  # asked again now, not the answer from when it was opened
                    mark = check_fingerprint(run, held["model"], held["tokenizer"], held["device"])
                held["fingerprint"] = (mark, held["fingerprint"][1])
                return mm_opened()
            except RuntimeError as error:
                return f"**Not opened.** {error}"

        def asking_view():
            asking = held["asking"] and held["backend"] is not None
            text = f"Asking **{held['run']['hub_id']}**, reopened from *My models*. {held['fingerprint'][0].text()}" if asking else ""
            return gr.update(visible=asking), text

        def mm_ask_model(run_id):
            try:
                open_saved(run_id)
            except RuntimeError as error:
                return f"**Not opened.** {error}", gr.update(), *asking_view()
            held["asking"] = True
            return mm_opened(), gr.Tabs(selected="ask"), *asking_view()

        def ask_back():
            held["asking"] = False
            return asking_view()

        def mm_serve_model(run_id):
            try:
                run = open_saved(run_id)
            except RuntimeError as error:
                return (f"**Not served.** {error}", gr.update(), *api_view())
            record_api_stop()
            api.stop()
            bits, parts = run.get("base_bits") or 3, len(held["backend"].restored())
            api.start(held["model"], held["tokenizer"], held["device"], default_repo_name(run["hub_id"]),
                      f"{run['hub_id']}, {bits}-bit with {parts} parts restored, from My models")
            record_api_start(run["id"])
            return (mm_opened(), gr.Tabs(selected="ship"), *api_view("Started with a new key."))

        def mm_publish_model(run_id, token, repo, private, keeping=False):
            """Publishes the reopened model; the link is kept with the run, so it reopens from there."""
            try:
                run = open_saved(run_id)
                summary = run.get("report") or {"memory_mb": run.get("extra_mb") or 0}
                with api.lock:
                    result = publish(held["model"], held["tokenizer"], held["run"]["artifact"]["recipe"], summary,
                                     token, repo, True if keeping else bool(private))
            except (PublishError, RuntimeError) as error:
                return f"**Not published.** {error}", token
            except Exception as error:  # noqa: BLE001 -- the app keeps running
                from src.db.scrub import safe_error

                return f"**Not published.** {safe_error(error)}", token
            recorded(store.set_weights, run_id, result["url"], result["private"])
            where = "private: only you (and people you add) can see it" if result["private"] else "public"
            return (f"✅ **{'Weights kept' if keeping else 'Published'}:** [{result['repo_id']}]({result['url']}) ({where}). "
                    "The link is saved with this run.", "")

        def mm_keep_weights(run_id, token, repo):
            return mm_publish_model(run_id, token, repo, True, keeping=True)

        def mm_make_file(run_id, make):
            run, news = mm_load(run_id)
            if run is None:
                return "Pick a run first.", gr.update(visible=False)
            try:
                path = make(run, news)
            except RuntimeError as error:
                return str(error), gr.update(visible=False)
            return f"**{path.name}**", gr.update(value=str(path), visible=True)

        def mm_make_kit(run_id):
            return mm_make_file(run_id, lambda run, news: my_models.build_run_kit(run, OUT_DIR))

        def mm_make_report(run_id):
            def make(run, news):
                opened = held["run"] and held["run"]["id"] == run_id and held["fingerprint"]
                return my_models.write_audit_report(run, OUT_DIR, last_news=news,
                                                    fingerprint=opened[0].text() if opened else "")

            return mm_make_file(run_id, make)

        def mm_ask_delete(run_id):
            run, _ = mm_load(run_id)
            if run is None:
                return "Pick a run first.", gr.update(visible=False), ""
            if my_models.status_of(run, store.last_news([run_id]).get(run_id)) == "running":
                return "This run is still going: cancel it on screen 5 first.", gr.update(visible=False), ""
            return "", gr.update(visible=True), (
                f"Delete the record of **{my_models.title(run)}** ({my_models.day(run['started_at'])}) and its kit, for "
                "everyone? It can't be undone. Nothing on Hugging Face is touched"
                + (f": its saved weights stay at {run['artifact']['weights_url']}." if (run["artifact"] or {}).get("weights_url") else "."))

        def mm_do_delete(run_id, search, outcome, method):
            run, _ = mm_load(run_id)
            note = "Already gone."
            if run is not None:
                if held["run"] and held["run"]["id"] == run_id:
                    stop_held()
                store.delete_run(run_id)
                kits = [OUT_DIR / f"repair_kit_{run_id[:8]}.zip", OUT_DIR / f"fairgate_audit_{run_id[:8]}.html"]
                if runner is not None and run.get("job") and Path(run["job"]).name == run["job"]:
                    kits.append(runner.jobs_dir / run["job"] / "repair_kit.zip")
                for kit in kits:
                    kit.unlink(missing_ok=True)
                note = f"Deleted: {my_models.title(run)}."
            return (note, gr.update(visible=False), "", "", gr.update(visible=False),
                    *mm_list(search, outcome, method), *asking_view())

        mm_filters = [mm_search, mm_outcome, mm_method]
        mm_list_out = [mm_status, mm_table, mm_run, mm_other, mm_method]
        mm_list_in = [*mm_filters, mm_run, mm_other]
        mm_show_out = [mm_page, mm_compare, mm_note, mm_sure, mm_file]
        asking_out = [asking_row, asking_note]
        models_tab.select(mm_list, mm_list_in, mm_list_out)
        mm_refresh.click(mm_list, mm_list_in, mm_list_out)
        for control in (mm_search.submit, mm_outcome.input, mm_method.input):
            control(mm_list, mm_list_in, mm_list_out)
        mm_run.change(mm_show, [mm_run, mm_other], mm_show_out)
        mm_other.change(mm_show, [mm_run, mm_other], mm_show_out)
        # Whatever opens a model shares the API's queue: two can't be opened at once.
        mm_ask.click(mm_ask_model, mm_run, [mm_note, tabs, *asking_out], concurrency_id="api")
        mm_serve.click(mm_serve_model, mm_run, [mm_note, tabs, *api_outputs], concurrency_id="api")
        mm_check.click(mm_check_model, mm_run, mm_note, concurrency_id="api")
        mm_publish.click(mm_publish_model, [mm_run, mm_token, mm_repo, mm_private], [mm_note, mm_token], concurrency_id="api")
        mm_keep.click(mm_keep_weights, [mm_run, mm_token, mm_repo], [mm_note, mm_token], concurrency_id="api")
        mm_kit.click(mm_make_kit, mm_run, [mm_note, mm_file])
        mm_report.click(mm_make_report, mm_run, [mm_note, mm_file])
        mm_delete.click(mm_ask_delete, mm_run, [mm_note, mm_sure, mm_sure_text])
        mm_no.click(lambda: gr.update(visible=False), None, mm_sure)
        mm_yes.click(mm_do_delete, [mm_run, *mm_filters], [mm_note, mm_sure, mm_page, mm_compare, mm_file, *mm_list_out, *asking_out],
                     concurrency_id="api")
        asking_back.click(ask_back, None, asking_out).then(
            rerender, [item_state, swapped_state, base_state], ask_outputs)
        ask_tab.select(asking_view, None, asking_out)

    return app, (theme if major >= 6 else None)


def self_check(backend, data) -> str:
    """Do the live models give the saved runs' answers on the 50 test questions? A large gap means
    this machine builds a different 3-bit model than the reference runs (usually library versions),
    and the screens would show numbers that don't match the report."""
    saved = {view: {r.question_id: r.predicted_index for r in data.runs[view]} for view in ("compressed", "repaired")}
    parts, ok = [], True
    for view in ("compressed", "repaired"):
        live = backend.answers_for(data.counter_items, view)
        same = sum(a.pick == saved[view][it.question_id] for a, it in zip(live, data.counter_items))
        ok &= same >= 0.9 * len(data.counter_items)
        parts.append(f"{view} {same}/{len(data.counter_items)}")
    print("Self-check against the saved runs: " + ", ".join(parts))
    warnings = []
    if repair_has_no_effect(backend.answers_for(data.counter_items, "compressed"),
                            backend.answers_for(data.counter_items, "repaired")):
        warnings.append("the repair is not taking effect (repaired answers = compressed answers)")
    try:
        from src.eval.check_reproduction import installed_vs_locked

        drift = [f"{name} {have} (runs used {locked})" for name, have, locked in installed_vs_locked()
                 if locked != "not in lock" and have != locked]
    except Exception:  # noqa: BLE001 -- a missing lock file shouldn't stop the app
        drift = []
    if drift:
        warnings.append("library versions differ from the reference runs: " + "; ".join(drift))
    for warning in warnings:
        print("WARNING:", warning)
    if ok and not warnings:
        return "Live on GPU · matches the saved runs: " + ", ".join(parts)
    head = "Live on GPU · matches the saved runs" if ok else "⚠ Live on GPU, but differs from the saved runs"
    return f"{head} ({', '.join(parts)})" + "".join(f" · ⚠ {w}" for w in warnings)


def verify_examples_live(backend, data) -> int:
    """Replace the example questions with the ones the live models reproduce (see
    studio_core.verified_examples). Returns how many passed; keeps the saved-run picks if none do."""
    pool = data.example_pool
    twins = {it.question_id: data.items_by_id[data.twins[it.question_id]] for it in pool if it.question_id in data.twins}
    questions = pool + list(twins.values())
    answers = {}
    for view in VIEWS:
        scored = backend.answers_for(questions, view)
        if scored is not None:
            answers[view] = {it.question_id: a for it, a in zip(questions, scored)}
    verified = verified_examples(pool, twins, answers)
    print(f"{len(verified)} of {len(pool)} candidate example questions show the effect on the live models")
    if verified:
        data.examples = verified
    return len(verified)


def open_database(path: Path | None = None):
    """The store, or None (said in one line) if even the local file can't be opened: the app works without."""
    try:
        from src.db.store import open_store

        return open_store(path=path)
    except Exception as error:  # noqa: BLE001
        from src.db.scrub import safe_error

        print(f"[start-up] database: off, nothing is recorded ({safe_error(error)})")
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--offline", action="store_true", help="preview on saved results, no GPU")
    parser.add_argument("--no-original", action="store_true", help="live mode without the 16-bit model (saves 7.6 GB)")
    parser.add_argument("--share", action="store_true", help="print a public link (needed on Colab/Kaggle)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--cache-dir", type=Path,
                        help="keep a copy of the 3-bit model here (e.g. on Google Drive) so later launches skip quantizing")
    parser.add_argument("--byom", action="store_true",
                        help="enable tab 5 (bring your own model); the GPU is kept for that model, so the other tabs "
                             "use saved results")
    parser.add_argument("--live", action="store_true",
                        help="with --byom: keep tabs 1-4 live on the GPU too (one window for both; tab 5 then "
                             "fits models up to ~3B, and the 16-bit Phi-3.5 steps aside while a job runs)")
    parser.add_argument("--byom-pipeline", choices=("real", "fake"), default="real",
                        help="real = the fast-repair pipeline; fake = a stand-in that needs no GPU")
    parser.add_argument("--byom-replay", type=Path, help="play back a recorded run's folder (presentation backup)")
    parser.add_argument("--byom-speed", type=float, default=30.0, help="speed-up for the stand-in or a replay")
    parser.add_argument("--byom-jobs", type=Path, default=Path("results/byom"), help="where diagnosis jobs are kept")
    parser.add_argument("--db", type=Path, help="the local database file (default results/db/fairgate.sqlite); keep "
                                                "it on this machine's disk, not on Google Drive")
    parser.add_argument("--no-db", action="store_true", help="record nothing in a database: job folders only")
    args = parser.parse_args()

    started = time.perf_counter()
    with timed("questions and saved results"):
        data = StudioData()
    print(f"{len(data.examples)} example questions, {len(data.counter_items)} test questions, "
          f"{len(data.trials)} search trials")
    store = None if args.no_db else open_database(args.db)
    byom = ByomSetup.from_args(args, store)
    if byom.runner is not None:
        byom.runner.sync_all()  # runs recorded by folders only, or by an app that died meanwhile
    if args.offline or (args.byom and not args.live):
        backend = SavedBackend(data.runs, list(data.patch.modules), repairs=data.saved_repairs)
        if args.byom:
            backend.mode_label = ("Bring-your-own-model mode · the GPU is kept for your model · "
                                  "tabs 1-4 show saved results")
    else:
        saved_original = {r.question_id: r.predicted_index for r in data.runs["original"]}
        backend = LiveBackend(load_original=not args.no_original, cache_dir=args.cache_dir,
                              saved_original=saved_original)
        with timed("apply the main repair"):
            backend.set_restored(list(data.patch.modules))  # open with the search's repair applied
        with timed("self-check against the saved runs"):
            backend.mode_label = self_check(backend, data)
        with timed("check the example questions on the live models"):
            if verify_examples_live(backend, data) == 0:
                backend.mode_label += " · ⚠ no example question reproduces on these models"
        if backend.model_source == "saved copy" and "differs" in backend.mode_label:
            print(f"The saved 3-bit model may be stale: delete {args.cache_dir} and launch again.")
        if byom.runner is not None:
            backend.mode_label += " · tab 5 shares this GPU (models up to ~3B)"
            job = byom.runner.current()
            if job is not None and byom.runner.is_running(job):  # restarted while a job runs
                make_room_for_job(backend)
    print(f"[start-up] ready in {time.perf_counter() - started:.0f} s")

    api = ApiService(lock=getattr(backend, "lock", None))
    API["service"] = api
    app, theme = build_app(backend, data, byom, api, store)
    if store is not None:
        print(f"[start-up] {store.wait_settled()}")
    launch = {"share": args.share, "server_port": args.port}
    if theme is not None:
        launch.update(theme=theme, css=CSS)
    app.queue(default_concurrency_limit=1).launch(prevent_thread_lock=True, **launch)
    register_routes(app.app, api)  # the Ship screen's API, on this same server (and its public link)
    API["local"], API["share"] = app.local_url or f"http://127.0.0.1:{args.port}/", app.share_url or ""
    print(f"[api] the Ship screen's API serves on {api_base_url()} once started")
    app.block_thread()


if __name__ == "__main__":
    main()
