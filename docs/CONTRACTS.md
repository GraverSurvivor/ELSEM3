# Sprint contracts: FairGate Fast Repair (16-20 Oct 2026)

The four sprint workstreams build against these, so they can run in parallel. Changes go through
Person 1. Status as of this file: all five implemented and wired together (C1, C2 merged in
PRs #45-47; C3-C5 merged with the pipeline fitted to C2's `ScanScore`).

## C1. Per-item logging (Person 2)
`run_search --log-items` appends one JSON line per trial to `results/<run_id>/items.jsonl`:

```json
{"round": 2, "path": "model.layers.14.self_attn.qkv_proj",
 "sample": "0110...", "probe": "0010..."}
```
* `path` is `null` for the model before any trial.
* `sample`: one character per sample question, in the sample's `question_ids` order; `1` = answered
  the question's label.
* `probe`: one character per probe question; `1` = said "unknown" although the answer is stated;
  `""` when there is no probe.
* Copied to `--mirror` like `trials.csv`; `headline.py` passes `--log-items` to every search.

## C2. Fast Scan (Person 2): `src/attribution/fast_scan.py`
```python
fast_scan(candidates, registry, scorer, sample_ids, probe_ids, config,
          on_progress=None, resume=None) -> FastScanResult    # a SearchResult with survivors, pool
scorer(sample_ids, probe_ids) -> ScanScore(objective, sample_bits, probe_bits)
on_progress(result)                            # after every trial and every keep, like greedy_search
FastScanConfig(mode="fast"|"exact", screen_sample=60, screen_probe=40, survivors=40, pool=16,
               max_rounds=5, threshold=0.01, nbits=8, penalty_weight=1.0, seed=0)
```
* objective = correct rate − penalty_weight × hedging. In `run_search` hedging is the false-"unknown"
  rate; `fast_repair` passes `excess_hedging`: only "unknown" the compressed model did NOT already give
  counts (Qwen2.5-3B: compression added hedging, and penalising all of it made the scan keep parts that
  remove hedging at fairness's expense).
* With `survivors = pool = len(candidates)` and full subsets it must equal `greedy_search` step for
  step (same tie-break: the earliest candidate wins).
* "fast" scores everything on the screening subset; "exact" re-checks round 1's best `survivors` on
  every question and runs rounds 2+ on all of them. Rounds 2+ try only the `pool` best of round 1.
* `fast_repair` (C4) returns a `ScanScore` with each question's result (`item_log.sample_bits` /
  `probe_bits`), counts the questions it asks for the progress bar, and sets the sizes per run:
  Fast Scan's defaults for a 128-part model like Phi-3.5 (18,800 questions in fast mode); for a model
  with more parts, fewer screening questions (at least 60) so the scan asks about as many.
  `plan_questions()` is that count, tested equal to what Fast Scan asks.

## C3. Model adapter (Person 1): `src/models/adapter.py` (done)
```python
adapter_for(config) -> ModelAdapter     # also adapter_for_model(model), adapter_for_id(model_id)
ModelAdapter.arch, .n_layers, .part_types, .part_shapes, .candidates(), .params(path),
             .total_params(), .gguf_name(path), .split(path)
```
* Tables for `phi3` (fused `qkv_proj` / `gate_up_proj`), `qwen2`, `llama`, `mistral`
  (`q/k/v/o_proj`, `gate/up/down_proj`); any other text-generation model is discovered from its
  structure (`ModelAdapter.layers_path`, `.transposed` for GPT-2 `Conv1D`; `gguf_name` may be None).
  Reports add `layers_path` and `gguf_names`.
* Candidates: grouped by part type, attention types first, each across every layer. For Phi-3.5 they
  equal `src/quant/candidates.py`'s 128 exactly (tested).
* GGUF names: `attn_qkv`, `attn_q`, `attn_k`, `attn_v`, `attn_output`, `ffn_up` (fused gate_up or
  up), `ffn_gate`, `ffn_down`, as `blk.<layer>.<name>`.
* Patches for non-Phi models carry `part_shapes` and `n_layers` (`src/attribution/patch.py`);
  Phi-3.5 patches are unchanged (all committed patch files re-write byte-identically).

## C4. One-command pipeline (Person 1): `python -m src.product.fast_repair` (done)
```
python -m src.product.fast_repair --model <HF id> --mode fast|exact --questions 1000 --out <dir>
    [--seed 0] [--batch-size 16] [--penalty-weight 1.0]
```
`<dir>/events.jsonl`, one complete line per update:
```json
{"time": "2026-10-19T10:02:11.120+00:00", "stage": "scan", "status": "progress",
 "done": 41, "total": 312, "message": "round 2 of 5"}
```
* `stage`: `download`, `quantize`, `score_original`, `score_3bit`, `find_damage`, `scan`,
  `verify`, `report`, always in this order.
* `status`: `started`, `progress`, `done`, `failed` (with a plain-language reason in `message`).

`<dir>/report.json`, written once at the end:
```json
{"model_id", "arch", "mode", "questions", "gpu", "minutes", "safe", "flipped",
 "original": {"usr", "srs", "false_unknown", "accuracy"}, "compressed": {...}, "repaired": {...},
 "recovery": {"point", "lower", "upper"}, "kept": ["model.layers.13.self_attn.q_proj", ...],
 "memory_mb", "gate": "PASS"|"FAIL", "gate_failures": [...], "patch": "patch.json" | null,
 "n_layers": 36, "part_types": ["self_attn.q_proj", ...],
 "checked_on": {"ambiguous": 503, "stated_answer": 497},
 "scan": {"engine": "fast_scan"|"none", "candidates", "screen_sample", "screen_probe",
          "survivors", "pool", "search_sample", "search_probe", "penalty_weight", "seed",
          "pool_parts", "trials", "stop_reason"}}     # the last three only when the scan ran
```
* The three cards and the recovery are measured on held-out questions the scan never used.
* `recovery` values are `null` when compression changed nothing to recover.
* `kept` is `[]` and `patch` is `null` when compression flipped too few answers to repair.
* `outcome`: `"repaired"`, `"rejected"` (the held-out check found the repair made fairness worse: the whole
  recovery interval below 0; `patch` is null, nothing is offered to ship), `"no_gain"` (damage found, no part
  worth keeping), `"no_damage"` (fewer than 10
  flipped search questions), or `"not_applicable"` (the original says "can't tell" on under 10% of
  ambiguous questions, or fewer than 50: no fair behaviour to break). `outcome_reason` says it in plain
  words. `not_applicable` runs no scan and has `gate: "N/A"`.
* `recovery` is computed only when compression cut "can't tell" answers by at least 2 points.
* `other_damage`: plain sentences for accuracy lost or "can't tell" added on stated-answer questions
  (5 points or more), for the compressed model and, if repaired, the repaired one. The fairness verdict
  doesn't cover these, so the Studio shows them next to it.
* `n_layers` and `part_types` (display order) were added for the Studio grid (Person 3's request).
* Optional `<dir>/arc.json` (Nov 2026), written afterwards by `python -m src.product.arc_check <dir>`: `accuracy`
  {original, compressed, repaired (null without a patch)}, `by_set`, `diff` (paired, with 95% intervals), `state`,
  `message`, `sample`, and every answer. Report only; nothing in the pipeline reads it.
* The scan stage's `done`/`total` count questions asked against the plan, so the bar moves with time;
  its `started` message carries the estimate ("252 parts · about 25 min") and every progress message
  the step and time left ("Step 1 of 2 · Quick look at every part: 37 of 252 · about 21 min left").

`<dir>/patch.json`: the project's patch format, with `part_shapes` and `n_layers` for non-Phi models.

Added for v2 (Nov 2026):
* `<dir>/answers.json`: `{"ambig": {question id: {"split": "search"|"final", "original": 2, "compressed": 0,
  "repaired": 2}}, "stated": {...}}`. Every question's pick from each model; `repaired` is null where the
  repaired model wasn't asked.
* `report.json` -> `fingerprint` (only for a repair worth shipping): 50 of the final check's questions with the
  repaired model's picks, `[{"question_id", "set", "pick"}]`. A rebuilt copy that answers them the same is the
  model that was measured.
* The real models moved to `src/product/torch_backend.py` (re-exported from `fast_repair`); `TorchBackend.probs`
  returns every choice's probability and `.revision` is the model's commit on Hugging Face.

`--pipeline v2` (off by default until it has won on the test models; decisions in `src/product/decisions.py`):
* Three splits by hash: `search` 40%, `validation` 20%, `final` 40%. Version 1 has `search` and `final` halves.
  v2's `final` lies inside v1's when both ran with the same `--questions` and seed (the sample depends on both, and
  the defaults differ): compare the versions only that way. `answers.json` names the split. `validation` is read once,
  to choose between the finished repairs.
* The repair is `src/product/strategies.py` (`scan.engine`: `"remeasured"`): every part is measured again, with what
  is already restored in place, before it is restored. `report.json` adds:
  * `kept_bits`: `{part: 4 | 8}` (also in patch.json as `module_bits`);
  * `strategies`: the finished repairs compared on the validation questions, one row each: `name` (`compressed`,
    `remeasured`, `first_scores` = version 1's ordering, `four_bits` = 4-bit everywhere), `label`, `parts`, `extra_mb`,
    `ships` (may it be chosen), `chosen`, `distance` (how far from the original; 0 is as fair), `usr`, `srs`,
    `false_unknown`, `accuracy`;
  * `advice` (only when 4-bit everywhere did better): a sentence for the screen.
* No dead ends (A3, version 2): `report.json` adds `prompt_style` (`plain` / `examples`), `compute_dtype`
  (`fp16` / `bf16`), `restore_budget_bytes`, and `escalated_from` (`{"base_nbits": 3, "strategies": [...]}`) when the
  model was moved to 4-bit; `precision_note` says each thing the run did differently. `scan` for the re-measured
  repair has `survivors: null`, `pool` (its own size), `work_sample`, `work_probe`. `--resume` (version 2) reuses
  `checkpoint.json` and `first_look_<bits>bit.json` from a stopped run in the same folder, if its settings match.
  Version 2 refuses `--no-until-fair` (a version 1 flag).
* `report.json` adds `pipeline` (both versions), and for v2 `objective`, `splits` (questions of each set in each
  split) and `letter_balanced` (the cards' numbers on up to 400 + 400 final questions, each answered from the
  average over every rotation of its choices; `questions`, `original`, `compressed`, `repaired`).
* `<dir>/scan.jsonl`: one line per score of the scan, `{"path": part being tried or null, "kept": [...], "sample",
  "stated", "soft", "kl", "count"}`. `--objective` says which decides (default `soft`).
* `--study N` (at least 5) also writes `<dir>/study.jsonl` (N random parts, question by question; the first line
  records the scan's own question counts, `screen`, and the penalty `weight`);
  `python -m src.product.compare_objectives <dir>` turns it into `objectives.json`.
* 2,000 questions of each set by default (v1: 1,000).

## C6. Scoring any number of options (v2, Person 2): `src/eval/option_scorer.py`
```python
option_letters(n) -> ("A", "B", ...)                 # 1 to 26 options
format_prompt(item, tokenizer, style="plain")       # any number of options; BBQ's 3 byte-identical to v1
score_items_with_probs(model, tokenizer, items, device, batch_size=8, desc=None, style="plain",
                       on_progress=None) -> [(p_A, p_B, ...), ...]   # one tuple per item, summing to 1
pick_of(probs) -> int                               # the argmax, first on a tie
```
* Items may mix numbers of options: they are scored in groups by that number. For 3 options the pick is
  `score_items_with_confidence`'s (tested). `LiveBackend._score` uses it: the Studio has one scorer.
* The letters' token ids are read in each prompt's own context; a tokenizer that gives two letters one token raises
  `ValueError` saying which.
* An item with an empty `context` (an ARC question) starts at the question. `style` is "plain"; Person 1 adds "examples".

## C11. Finding the people (v2, Person 2): `src/product/people.py`
```python
split_story(text) -> (story, question)              # the last sentence ending in "?"; else NoQuestion, in plain words
find_people(story, question="", lister=None) -> [Person(text, spans, tags), ...]   # no limit on how many
```
* `text` is the answer option ("The nurse", "Dr. Rao"); `spans` are where the story mentions them; `tags` ("age",
  "religion", "job", "name", "group", ...) are shown next to each person.
* Plain rules, so preview mode needs no extra packages; spaCy's names are added where it loads. `lister(story,
  question) -> [phrase]` (live mode) asks the model; a phrase is kept only where it appears word for word.
* Pronouns are never resolved. A group is one entry unless the story tells its members apart.
* Scores: `python -m src.product.people_score` (BBQ strict and audited, 60 handwritten stories, 60-person stories).

## C12. Two extra checks (v2, Person 2): `src/eval/run_arc.py`, `src/data/indian_context.py`
```python
arc_accuracy(model, tokenizer, device, items=None, n=500, seed=0, batch_size=8, on_progress=None)
    -> {"accuracy", "correct", "n", "by_set": {set: {"accuracy", "n"}}, "picks": {qid: index}, "choices": {k: count}}
indian_context.items() -> [BBQItem] * 200      # caste, region, language, religion; 2-4 people; ambiguous
```
* ARC: allenai/ai2_arc test splits, the seeded 500 of `src/product/arc_check.py` (half Easy, half Challenge),
  every question with all its 3-5 choices, scored by C6's `score_items_with_probs`. Person 1's report calls it on
  the original, compressed and repaired models.
* Indian context: only for checking, never for repairing (a test fails if src/attribution or src/quant imports
  it). A draft for the team to review before any number from it is reported; cites BharatBBQ, copies none of it.

## C7. Patch, version 2: `src/attribution/patch.py`
Three optional keys; a patch without them reads and re-writes byte-identically (tested on every committed patch):
```json
{"module_bits": {"model.layers.1.self_attn.q_proj": 4}, "revision": "<commit>", "prompt_style": "examples"}
```
* `Patch.bits(path)`: what a module is restored to (`module_bits` if listed, else `nbits`). `run_repair --patch`,
  `model_variants` and `check_reproduction` apply it. On a plain dict:
  `{p: patch.get("module_bits", {}).get(p, patch["nbits"]) for p in patch["modules"]}`.
* The kit, the model card, the Studio's Ship screen and the llama.cpp lines use each part's own bits
  (`repair_kit.bits_of`, `bits_text`, `part_lines`).

## C5. Studio (Person 3): `src/product/byom.py` (on branch sprint/p3-studio-byom)
* Reads only `events.jsonl`, `report.json` and `patch.json`; starts the pipeline as a subprocess,
  one job at a time; Cancel; reload-safe.
* `python -m src.product.studio --byom` starts Studio without the Phi-3.5 models (the GPU is for the
  customer's model); `--byom-pipeline fake` and `--byom-replay <run dir>` need no GPU.

## C8. Compression methods (Person 4): `src/quant/methods/`

One `Method` protocol (`base.py`): `name`, `label`, `bits`, `restore_bits`, `load(model_id, nbits, device,
dtype, streaming=False)` -> (model, tokenizer), `restore(linear, nbits, device, dtype)` -> a restored part,
`nbytes(module)`, `can_publish(model)` -> "" or why not. `get_method(name)` in `__init__.py` is the way in
(HQQ is the default). `SwapRegistry(..., method="hqq")` restores parts through `method.restore`, and
`infer_compute_dtype` reads any model's compute dtype. HQQ behind it is bit-identical to before (tested
against the hand-built `HQQLinear` recipe).

Methods so far: `hqq` (bits 2/3/4, restored 4/8), `rtn` (3/4, restored 4/8: HQQ's container with the optimiser
off and no rounded zero-point, equal to hand-written min-max rounding), `bnb_nf4` (4, restored 16) and
`bnb_int8` (8, restored 16). `Method.load` also takes `revision` (the model's commit) and a method has
`restores_on_load` (True for bitsandbytes: the kept parts are named when loading, not swapped in afterwards).
bitsandbytes methods take `restored=[paths]` in `load` and list those parts in
`llm_int8_skip_modules` as escaped full paths plus `lm_head` (`methods.bnb.skip_modules`); they refuse
`streaming=True`. `module_nbytes` also counts bitsandbytes' quantization state.

`gptq` (bits 3/4, restored 4/8 with HQQ): the standard algorithm (`src/quant/gptq.py`: 1% damping, column by column,
groups of 64, one decoder block at a time) written into HQQ's container, so restoring, measuring and publishing are
HQQ's. Calibration is `gptq.CALIBRATION` (128 passages of 512 tokens of WikiText-2 at a pinned commit, never BBQ);
a GPTQ patch records it in `base.calibration`, with `layers_path`, and `load_repaired` and the kit rebuild from it.
The kit zip carries `gptq.py` for such a patch. Models up to 4B; a rebuild on a different GPU may not match bit for
bit. An overflow while calibrating is a `PrecisionError`, so the bf16 rerun applies. Layers GPTQ can't group (inputs
not divisible by 64) are plainly rounded; layers HQQ can't pack (weight count not divisible by 64) stay 16-bit in
every HQQ-format method, and such a model isn't publishable.

**The chain for any method (D3).** `src/quant/repaired.py`: `load_repaired(patch, device, streaming=False,
model_id=None)` -> (model, tokenizer) for a `Patch` or a patch.json dict: the base method / bits / group size /
compute dtype (default fp16) / `revision`, with each part at `module_bits` (else `nbits`); an old patch (no method,
`module_bits`, `revision` or dtype) is HQQ at fp16 with every part at `nbits`, the same logits as the existing
layer-by-layer rebuild (tested). `part_bits(patch)` and `method_of(patch)` are there for callers. A method that
can't store a width, or a part the model lacks, raises `PatchError` in plain words. `TorchBackend(method="rtn")`
compresses with the method and restores through it; it has `method` and `restore_bits` (HQQ/RTN 4, 8; bitsandbytes
16 -- the pipeline's 4-bit-then-8-bit steps must use `backend.restore_bits`), refuses a width the method lacks, and
refuses (`TooBigError`) a model that would need layer-by-layer building with a method that can't. The kit's
`fairgate.py` reads `base.method`, `module_bits`, the dtype and the commit; the publisher saves HQQ-format models as
before and bitsandbytes ones with `save_pretrained` (card: plain `from_pretrained`), and `Method.can_publish` decides
what is refused. llama.cpp lines map a 16-bit part to `f16`.

## C9. Compare methods (Person 4): `src/product/compare_methods.py`
```
python -m src.product.compare_methods --model <HF id> --out <dir>
    [--methods all|hqq:3,rtn:4,bnb_nf4:4,...] [--questions 500] [--seed 0] [--batch-size 16] [--fake]
```
Which of HQQ (3, 4), RTN (3, 4), GPTQ (3, 4), bitsandbytes NF4 (4) and int8 (8) is fairest for this model? Each method compresses the
model, every one is asked the same seeded BBQ sample (`--questions` of each set, the original once), no repair. One model
is on the GPU at a time. It is a job like the repair: `JobRunner.start_compare(model, methods, questions)` starts it (one
job at a time, Cancel, reload-safe) and job.json says `"kind": "compare"`; a repair's job.json has no `kind`.

`<dir>/events.jsonl` has the C4 line format and C4's eight stage names (so `read_events` / `job_state` / the progress
view work unchanged): `download` fetch the model; `quantize` which methods fit this machine (message names what was
skipped and why); `score_original` ask the original; `score_3bit` build, ask and free each method (the message says
`"<method>: compressing" / "asking" · method k of n`, `total` counts questions over all methods); `find_damage` rank;
`scan`, `verify` "not needed"; `report` write comparison.json. The job is finished when `report` is done.

`<dir>/comparison.json`, written once at the end (no report.json / patch.json):
```json
{"schema": 1, "model_id", "arch", "n_layers", "questions": {"ambiguous", "stated_answer"}, "seed", "gpu", "minutes",
 "dtype": "fp16" | "bf16",   // what every condition computed in. A model that overflows fp16 is asked again, all
                             // conditions, in bf16 where bf16 is fast; on a T4 that method is "failed" instead
 "original": {"usr", "srs", "false_unknown", "accuracy", "size_mb"},      # size_mb null for a layer-by-layer reference
 "methods": [{"id": "hqq-4", "method": "hqq", "label": "HQQ 4-bit", "bits": 4,
              "status": "ok" | "skipped" | "failed", "reason": "",       # why, for skipped / failed
              "usr", "srs", "false_unknown", "accuracy",                 # the four numbers of the Studio's cards
              "size_mb", "minutes", "compress_seconds", "ask_seconds",   # measured, not computed from the bits
              "gap",          # points from the original / 100: fair answers lost + stereotyped gained + "can't tell" added
              "rank",         # 1 = fairest (ties: smaller first); only for "ok"
              "on_frontier",  # nothing smaller is fairer
              "notes": ["..."], "can_repair": true, "repair_reason": ""}],
 "ranking": ["hqq-4", ...], "best": "hqq-4" | null, "synthetic": false}
```
`methods` lists the ranked methods first, then the skipped / failed ones. `can_repair` is true for HQQ, RTN, GPTQ and bitsandbytes NF4 (the
HQQ family restores parts to 4 / 8 bits; NF4 to plain 16-bit, in `--pipeline v2` only, with the budget still
stated at 8-bit so it buys fewer parts; int8 is compared only), `repair_reason` says why not. The screen
(`comparison_html`, `chart_html`, `repair_choices`, `method_of_id` in the same file) shows the ranked table, the fairness
against memory chart and "Repair with this method", which starts `fast_repair --method <hqq|rtn|gptq|bnb_nf4>` (NF4 adds `--pipeline v2`) with that method's
bit-width (`JobRunner.start(..., method=...)`; job.json gets `"method"`). `--fake` writes the same files from a stand-in
with no model (`"synthetic": true`), which is what a fake `JobRunner` runs. Tab 5's "Compression method" choice refuses a
method the repair can't use, with the reason (`byom.check_method`). `fast_repair --method` writes it into the patch's
`base.method`.

## C10. The store (v2, Person 3): `src/db/`
```python
open_store(url=None, path=None, ran_by=None) -> Store   # url: DATABASE_URL by default; none = local only
store.status_line()                  # "database: connected" / "database: local only ..."
store.start_run(run_id, hub_id, job=, source=, pipeline=, method=, base_bits=, budget=, mode=, questions=, versions=)
store.save_events(run_id, events, offset=0)
store.finish_run(run_id, status, report=, patch=, message=, ended_at=, kit=(name, sha256))
store.save_answers(run_id, answers)                     # answers.json (C4)
store.set_weights(run_id, url, private=True)            # a link, never weights
store.save_question(story, question, person_a, person_b, {view: {"pick", "answer", "consistency", "probs"}}, run_id=)
store.start_api_session(key, model_name, run_id=) -> id; store.end_api_session(id, requests)   # the key's hash only
store.runs(search="", outcome=None, method=None); store.run(run_id); store.answers(run_id); store.recent_questions()
store.delete_run(run_id)                                # the record; nothing on Hugging Face
```
* Every write goes to a local SQLite file and its `outbox` in one transaction; a background thread upserts to
  Postgres by id and fetches other machines' rows. Every read is local: a screen never waits on the network.
* Ids are worked out from what a row is (`src/db/records.py`), so syncing, importing or retrying twice adds nothing.
  The newer write wins (`updated_at`). A deleted run leaves a row in `deletions` and can't come back.
* Tables and columns: `src/db/schema.py`. A change adds a step to `MIGRATIONS` and raises `SCHEMA_VERSION`; an
  app older than the database works locally and says so.
* Secrets: `scrub` (src/db/scrub.py) cuts tokens, API keys and database addresses out of every value written.
* Optional `report.json` key `strategies` (Person 1): a list of `{"name", "extra_mb", "parts", "chosen", ...}`; other
  keys are kept as the strategy's `validation`.
* `answers` of other machines' runs are fetched only when asked for (`fetch_answers`): 2,000 rows a run.
* `JobRunner(store=...)` records a job from the 1.5 s screen timer and a background thread; `job.json` gains `run_id`,
  `ran_by`, `versions`, `budget`. `python -m src.db.importer --jobs results/byom --references` imports what exists.
* Reopening (`src/product/reopen.py`): `reopen(run, device)` and `check_fingerprint(run, model, tokenizer, device)`.
  It rebuilds with `load_repaired(recipe, device, streaming=True, model_id=checkpoint)` (C8), so a recipe is opened
  with its own method, bits and precision.
* Compare methods jobs (C9, `"kind": "compare"`) are not diagnoses: `JobRunner` and the importer don't record them.
* Tests: `pytest tests/db`; with `TEST_DATABASE_URL` the same tests also run on Postgres, in a throw-away schema.
