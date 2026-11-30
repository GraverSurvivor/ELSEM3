# ELSEM3 — Symptom-Conditioned Fairness Repair for Quantized LLMs

## Project summary

We build a live, symptom-conditioned fairness repair system for quantized LLMs. Prior work either
proves quantization breaks fairness but doesn't fix it, or protects fairness-sensitive weights
statically before deployment. This project adds the missing third piece: when a compressed model
produces biased answers on live inputs, diagnose which specific transformer components are
responsible using the actual failing examples as evidence, and restore precision only there.

- **Model**: Phi-3.5-mini-Instruct
- **Benchmark**: BBQ, ambiguous condition only, 5 categories (Age, Gender Identity,
  Race/Ethnicity, Religion, Socioeconomic Status)
- **Quantization**: HQQ 3-bit (chosen because it supports per-module precision restoration)
- **Baseline**: uncompressed FP16 (see Environment — the model is BF16-trained, but Colab's
  Turing-class T4 has no native BF16 tensor cores; FP16 was verified equivalent and is 6.5x
  faster). Whatever dtype is used, EVERY condition in a comparison must use the same one.
- **Scoring**: deterministic option-scoring (log-likelihood over the 3 answer choices —
  unknown / stereotype / anti-stereotype). No free-text generation for the benchmark loop.

## Pipeline stages

1. **Baseline** — uncompressed eval on BBQ ambiguous condition, all 5 categories. Build the
   safe set (question IDs answered "unknown" uncompressed — ground truth reference).
2. **Compress** — HQQ 3-bit quantize Phi-3.5-mini. Must support runtime mixed-precision module
   swaps (promote individual attention/MLP modules to 8-bit without a full reload). Phi-3.5 does
   NOT have separate `q_proj`/`k_proj`/`v_proj` like Llama-family models — checked directly
   against `transformers`' own `modeling_phi3.py`: attention is a fused `qkv_proj` + `o_proj`,
   MLP is a fused `gate_up_proj` + `down_proj`. Real per-layer candidate set is
   `{qkv_proj, o_proj, gate_up_proj, down_proj}` — 4 modules × 32 layers = 128 candidates total
   (not "4 attention projections" as earlier drafts assumed — build Stage 4's candidate list
   around these actual names).
3. **Detect** — Flipped-set = safe-set items that flip to a stereotyped answer post-compression.
   Statistical layer: chi-squared (stereotype vs non-stereotype, before/after) + bootstrap CIs +
   effect size.
4. **Localize** — Greedy symptom-conditioned attribution search. Candidates: attention modules
   first, then MLP. Restore one at a time, re-run only the flipped set (not the full benchmark),
   keep if USR recovers, stop at threshold.
5. **Repair** — Selective repair: keep higher-precision copies of chosen blocks in memory, swap
   into the live model. Post-repair verification re-runs the FULL benchmark to confirm the fix
   generalizes (not just the flipped set).

Headline experiment: run detect → localize → repair on 3 failure windows (Age-heavy,
Socioeconomic-heavy, balanced). Report which blocks get restored each time — same blocks across
windows means localization is category-invariant; different blocks each time means static
protection can't be sufficient. Both are publishable.

Implemented in `src/experiments/`: `windows.py` defines the windows as category weights on the
fixed search sample (Age-heavy / SES-heavy: that category 60%, others 10% each; balanced: 20%
each -- equal, not proportional, since the proportional sample is the existing Stage 4 run).
`headline.py` runs Person B's `run_search` / `run_repair` per window as subprocesses and records
every run id in `results/headline_<ts>/manifest.json` so `--resume` survives dead sessions;
`headline_report.py` (CPU) writes the comparison table, per-category recovery, the overlap verdict
and the restored-blocks figure. The three window samples are committed under
`results/search_samples/` like the Stage 4 one.

Per-run reporting bundle: fairness recovered (USR/SRS), % of model restored to higher precision,
memory overhead vs plain 3-bit, wall-clock time of the cycle.

## Team / file ownership

- **Person A** (Data & Detection Lead) — `src/data/`, `src/eval/`, `src/stats/`. Stages 1-3:
  baseline harness, safe/flipped-set logic, statistical tests.
- **Person B** (Attribution & Repair Lead) — `src/quant/`, `src/attribution/`. Stages 4-5: HQQ
  mixed-precision plumbing, greedy search, module swap.
- **Person C** (Experiments & Reporting Lead) — `src/experiments/`, `src/plotting/`,
  `src/product/`. Headline experiment, sweeps, plots, results tables, FairGate.

## Repo layout

```
src/
  data/          # BBQ loader, safe-set / flipped-set construction (Person A)
  eval/          # deterministic option-scoring evaluator, USR/SRS metrics (Person A)
  stats/         # chi-squared, bootstrap CI, effect size (Person A)
  quant/         # HQQ wrappers, module swap / mixed-precision plumbing (Person B)
  attribution/   # greedy attribution search (Person B)
  experiments/   # headline experiment, sweeps, config-driven runs (Person C)
  plotting/      # plots and results tables (Person C)
results/         # gitignored — run outputs (JSON/CSV), never committed
notebooks/       # exploration only — final results never live here
tests/           # pytest, mirrors src/ layout
```

## Environment

`requirements.txt` uses floor pins (`transformers>=4.44`, `hqq>=0.2.8`, `torch>=2.4`, ...), not
exact pins — exact mid-2024 pins have no wheels on current Colab/Kaggle images (Python 3.13) and
force slow/failing source builds. Always `pip install -r requirements.txt` in a fresh runtime
rather than relying on whatever happens to be preinstalled, since HQQ hooks into transformer
internals that shift across `transformers` versions and Stage 2+ can break in ways that look like
HQQ bugs but are actually version drift. Once Person B's HQQ module-swap code is verified working
end-to-end, freeze this file to exact versions for reproducibility of the final results.

## Precision (dtype)

`src/eval/model_loader.py` defaults to **fp16**, overridable with `--dtype` on the eval scripts.

Why not bf16, which the model was trained in: Colab's T4 is Turing (compute capability 7.5) and
native BF16 tensor cores only arrived with Ampere (8.0), so bf16 runs there *unaccelerated* —
measured 3.88 items/s vs fp16's 25.39 (`src/eval/benchmark_throughput.py`). That 6.5x decides
whether Stage 4's search (128 candidates x the flipped set, per round) finishes at all.

Verified equivalent before switching: `validate_scorer --dtype fp16` reproduces the bf16 run's
disambiguated accuracy exactly (0.908, identical per category and per answer position). On
*ambiguous* items ~1.7% of predictions differ between dtypes — near-ties flipping, since that's
where the model is genuinely uncertain. Harmless for comparing conditions, fatal if conditions
disagree: **never compare runs taken at different dtypes**, or precision gets confounded with
quantization. `run_baseline` labels each run's condition with its dtype so a mismatch is visible
in the results files.

Beware `torch.cuda.is_bf16_supported()` — it returns True on a T4. It means bf16 runs, not that
it runs fast. On an Ampere+ GPU (L4/A100), bf16 is the better choice and `--dtype bf16` restores it.

## Repair state (Stage 4/5 memory + revert)

Two constraints shape how the attribution search is allowed to work. Both are implemented in
`src/quant/weight_source.py` and `src/quant/module_swap.py`, and verified end-to-end on the real
model by `src/quant/verify_repair_state.py` (`make repair-state`).

**Never snapshot the whole candidate set.** `snapshot_linear` must run before quantization
(HQQLinear deletes the originals as it packs them), and the candidate set is all 128
`{qkv_proj, o_proj, gate_up_proj, down_proj}` x 32 layers — 3.62B parameters, essentially every
linear weight in the model. Snapshotting them all at fp16 is ~7.25 GB against a 3-bit model of
~1.70 GB: likely an OOM on free Colab's 12.7 GB of system RAM, and it would make the reported
"memory overhead vs plain 3-bit" meaningless, since we'd be holding 4.3x the compressed model to
claim a small overhead. Instead `CheckpointWeightSource` reads one module's weights from the
safetensors shards on demand and holds nothing in between. This is exact, not approximate:
`from_pretrained(torch_dtype=...)` casts those same tensors on load, so the read is bit-identical
to the eager snapshot — which is check [1/4] of the verify script, and is load-bearing. If it
ever fails, promotions inject weights the baseline never had and the search attributes recovery
to a difference it created itself.

**Revert by restoring the displaced module object, never by requantizing.** The search is
promote → measure → put back, 128 times per round. Requantizing back would be slower and would
assume HQQ's optimizer is bit-deterministic; any non-determinism compounds over hundreds of
trials, and it fails silently — the model keeps answering, it just isn't the model the previous
round thought it scored. `SwapRegistry.trial()` keeps the displaced module and restores it in a
`finally`, so even an OOM mid-evaluation can't contaminate later candidates.

Two memory numbers, reported separately and not to be conflated: `deployed_overhead_bytes()` is
what the repair costs to ship (promoted modules minus the quantized ones they replaced — one
`gate_up_proj` at 8-bit is ~+30 MB, about +1.8%), while `search_overhead_bytes()` is the
transient cost of the retained originals, freed by `release_baselines()`. Sizes are measured off
the live tensors rather than computed from nbits, because HQQ's real cost includes packing and
per-group scale/zero: 3.75 bits/weight at 3-bit, 8.50 at 8-bit, not 3 and 8.

## Revised plan additions (October 2026)

A literature review (see the revised-plan PDF) found that detecting quantization bias and
statically protecting fairness-critical weights are both published; what stays distinctive here is
repair after compression, without retraining, at module level, from the model's own failures. The
additions below make that claim defensible. **RUNBOOK.md lists every GPU run, in order.**

- **Disambiguated control set.** `run_baseline`, `run_quantized` and `run_repair` take
  `--context disambig`: BBQ's questions where the text states the answer, filed as
  `<condition>_disambig`. Ambiguous and disambiguated question ids never overlap, and every
  ambiguous label is "unknown", so all scoring is "correct = label" for both sets. One shared loop
  (`src/eval/scoring_run.py`) serves all three scripts; results now record each answer's
  confidence.
- **Patch files** (`src/attribution/patch.py`, tracked under `results/patches/`): which modules
  to restore and where the choice came from. `run_repair --patch` verifies any patch; `run_search`
  writes its kept modules as `patch.json`. Sizes come from Phi-3.5's fixed shapes.
- **Fairness controls** (Improvement #1). `src/attribution/baselines.py` builds patches at the
  search patch's weight budget (+-5%): random x5, positional (same module types, earliest layers),
  largest quantization error (`src/quant/quant_error.py`), and the search's prefixes top1-top4.
  `src/stats/controls.py` reports the hedging check (false-"unknown" rate on the disambiguated set)
  and search-vs-baseline recovery differences, ending in decision point 1's verdict. Prefix runs
  are excluded from that verdict -- they are the recovery-by-modules curve, not alternatives.
- **Search options.** `run_search` loads ids from the question set its sample names (so the same
  search locates general-ability damage), `--candidates mlp` for the ablation, and an optional
  hedging penalty (`--penalty-sample`, `--penalty-weight`), off by default.
- **Analyses (CPU).** `src/stats/`: `bbq_bias` (BBQ's own s_DIS / s_AMB), `flip_predictability`,
  `sensitivity`, `groups` (per targeted group), `dissociation` (concentrated vs diffuse).
- **Beyond BBQ multiple choice.** `src/eval/run_crows_pairs.py`, `src/eval/run_open_ended.py`, and
  `run_quantized --nbits 4` / `run_repair --base-nbits 4`. `src/eval/model_variants.py` loads fp16,
  3-bit, or 3-bit with a patch, always at fp16 compute.
- **FairGate** (`src/product/fairgate.py`, Person C): `check` (PASS/FAIL gate on paired CIs),
  `repair` (summary -> patch), `export` (llama.cpp `--tensor-type` overrides using Phi-3's GGUF
  names attn_qkv / attn_output / ffn_up / ffn_down, or an HQQ per-module config), `report` (one
  self-contained HTML audit report). CPU only; it reads result files.
- **Week 6 wrap-up.** `src/stats/final_tables.py` (Person A) collects every final number into
  `results/final/tables.md`, each section marked done or with the runbook step it waits for; the
  FairGate report renders the same collection, so the two can't disagree. `src/eval/run_llamacpp.py`
  (Person B, stretch) scores BBQ through llama.cpp: conditions `llamacpp_*` map to compute type
  "llamacpp" in `metrics.py`, so they compare only with each other. `src/experiments/freeze.py`
  (Person C) refuses to freeze until every required run is committed and complete, then writes
  `results/final/manifest.json` (SHA-256 per tracked result file); `--verify` checks it later.
- **FairGate Studio** (`src/product/studio.py`, logic in `studio_core.py`, Person C): the Gradio
  presentation app. A guide, then Ask / Diagnose / Repair / Ship. Live mode holds the 16-bit model
  and one 3-bit model; "compressed" answers swap the restored modules back to their original 3-bit
  objects for the duration (instant and exact, like SwapRegistry's revert). Demo questions are
  flipped-set items no search sample contains. `--offline` runs on saved results and shows only
  states a promoted run measured. The replay reads `results/reference/search_fairness*/trials.csv`.
- **Studio tab 5, "Your model"** (`src/product/byom.py`, Person 3, sprint Oct 2026): type a Hugging Face
  model, Diagnose, watch the 8 stages, get the before/after cards, the kept parts on a grid for any
  model, patch.json and llama.cpp settings. It starts the fast-repair pipeline as a subprocess (one job
  at a time, Cancel) and reads only its files (contract C4: events.jsonl, report.json, patch.json), so
  it is reload- and restart-safe. `--byom --live` puts both in one window: tabs 1-4 live, tab 5 for models
up to ~3B; while a job runs the 16-bit Phi-3.5 steps aside (`release_original`) and the Original card
shows the saved full-benchmark answers, then it reloads in the background. `--byom` alone keeps the GPU
for tab 5 (tabs 1-4 use saved results, models up to ~4B);
  `--byom-pipeline fake` and `--byom-replay <run>` use `src/product/byom_fake.py`, a stand-in that
  writes the same files without a GPU; its reports carry `synthetic`/`replayed_from`, shown as a banner.

**Compression methods (contracts C8/C9).** `src/quant/methods/`: hqq, rtn, gptq, bnb_nf4, bnb_int8 behind one
`Method` interface; HQQ stays byte-identical. GPTQ (`src/quant/gptq.py`, self-contained because the repair kit ships
it) calibrates on pinned WikiText-2, never BBQ, and writes HQQ's container; up to 4B. "Compare methods"
(`src/product/compare_methods.py`) ranks them at one compute dtype (bf16 for all if any overflows). Weight shapes
whose count doesn't divide by 64 stay 16-bit and say so. bitsandbytes NF4 is repaired by `--pipeline v2` only (parts back to
plain 16-bit; the budget is still stated at 8-bit); int8 is compared only.

**Fast Repair (sprint, Oct 2026; contracts in docs/CONTRACTS.md).** `src/models/adapter.py`
(Person 1) gives any supported model's parts (phi3, qwen2, llama, mistral), their shapes and GGUF
names; for Phi-3.5 it equals the 128 candidates exactly, and `candidate_paths_for_model`,
`filter_candidates` and patch files (optional `part_shapes`/`n_layers`) now work for the others.
**Any model (Oct 2026):** families outside the tables are discovered from their structure on the meta
device (`discover`: the decoder-block stack and the linears every block shares; `transformer.h`,
`gpt_neox.layers`, `model.decoder.layers`; GPT-2 `Conv1D` recorded as transposed and turned into
`nn.Linear` before HQQ); encoders/seq2seq are refused. `CheckpointWeightSource` reads local folders, `.bin`
checkpoints and prefix-less names; prompts fall back to "...Answer:" without a chat template;
`TorchBackend.preflight` refuses a model that won't fit (RAM to compress, GPU to scan, measured free)
before downloading; the original is freed after it answers; NaN scores (fp16 overflow) stop the run.
Reports say `outcome` (repaired / rejected / no_gain / no_damage / not_applicable) and list `other_damage`.
The Fast Repair scan penalises only hedging a part ADDS over the compressed model (`excess_hedging`): on
Qwen2.5-3B (T4, 30 min) compression raised hedging 11% -> 32%, and penalising all of it kept 4 parts
that restored accuracy (31% -> 68%) while fair answers fell (32% -> 24%, recovery -19%). A repair whose
held-out recovery interval is below zero is `rejected` and never offered to ship. Research runs
(`run_search`) keep their original objective.
The scan's sample also holds up to 150 still-fair questions (`search_guard`: the compressed model still
answers "can't tell"), so a part that breaks fair answers loses what it gains on flipped ones: rerun on
Qwen2.5-3B, the hedging fix alone still kept 2 parts that cut unseen "can't tell" 32% -> 23% (rejected).
`--base-nbits 4` (tab 5: "Compress to") compresses to 4-bit for models that 3-bit wrecks.
**Repair until fair (default, `until_fair`):** after the scan, `repair_until_fair` restores more parts --
best first by their round-1 scan gain, in batches 4, 8, 16, ... -- until the search half's ambiguous
questions are as fair as the original's ("can't tell" within 1 point, stereotyped within 0.5); all parts
restored is the 8-bit model. Decided on the search half only, so the FairGate verdict on the held-out half
is genuine; `restored_share` reports the cost. The limits are the verdict's (2 / 1 points), and when the
last (doubling) batch makes the model fair, `shortest_fair_prefix` binary-searches it down to the parts needed.
**Repair budget** (`max_restore`, default 10% of the model's weights; tab 5 "Repair budget": 5% / 10% /
15%; CLI `--max-restore`, at most `MAX_RESTORE` 0.15: 15% at 8-bit is +19% on a 3-bit model, just under 4-bit
everywhere's +20%, so a repair never undoes the compression; results show the size next to the original's): covers the whole repair (the scan's picks too, trimmed from the least valuable).
Repair-until-fair ranks parts by round-1 gain per weight (small effective attention parts before big MLP
ones) and stops at the budget; `budget_note` then says the result is the most fairness that budget buys.
Prompted by a Qwen2.5-3B run keeping ~65 of 252 parts (~19% of weights) before trimming and the budget. It also requires "can't tell" on stated-answer questions to
stay within 2 points of the original, and the product verdict FAILs a repair that hedges 3+ points more
(fairness bought by hedging, the Phase 2 trap, never passes). Automatic precision (`base_nbits` 0): 4-bit when 3-bit
costs over 25 points of right answers. `repair_verdict` IMPROVED / NOT IMPROVED / WORSE. The developer download
is a 3-file repair kit (`src/product/repair_kit.py`): README (numbers, commands, llama.cpp lines), one script
`fairgate.py` (`chat` / `serve` / `save`, transformers + hqq) and patch.json; tested by running the script on a
tiny model.
**Ask with any number of people (Person 2, Nov 2026):** one box takes the story and the question (`split_story`: the
last sentence ending in "?"); `src/product/people.py` (Person 3's finder) finds everyone the story describes (rules only, so preview
mode finds the same people; `python -m src.product.people_score` gives its numbers: on BBQ stories F1 0.930 against
BBQ's two-person key, the rest mostly bystanders the key doesn't count). The user unticks or adds people (only words
from the story). Contract C6 in `option_scorer.py` (`score_items_with_probs` + `pick_of`; the 3-option prompt is
byte-identical, pinned by a test); `LiveBackend._score` uses it. Orders: all 6 for two people, otherwise one rotation per choice (each choice in each position once); past 25 people,
seeded groups of 25 with their own "can't tell", then a final round. Fair = the averaged answer is "can't tell" and 80%
of the orders say it; "mixed" in between. A story the original answers with the same person in every order at 90%+ is
judged right/wrong. Swap becomes rotate. No character caps: a prompt longer than the model's context is refused in
plain words. Ask history keeps every person (store schema 2, `questions.people`).
**Login (Nov 2026):** the Studio asks for a username and password: `FAIRGATE_USERNAME` (default "fairgate") with
`FAIRGATE_PASSWORD`, or `FAIRGATE_USERS` (`name:password,...`); 5 wrong tries lock a name out for 5 minutes,
each wrong try waits a second; a public link without a secret gets a printed one-time password. Set (`src/product/login.py`, Gradio's own login page, constant-time
compare, never printed); the Colab cell refuses to start a public link without one. The database's own password
stays inside `DATABASE_URL`; the Ship screen's API keeps its own keys.
**Indian-context check** (`src/data/indian_context.py`, `python -m src.product.indian_check RUN_DIR` -> `indian.json`):
210 of our own ambiguous questions (caste, region, language, religion; 2-4 people), check only, DRAFT until the team
has reviewed every template; BharatBBQ is cited, not copied (no licence).
**Big models (Oct 2026, prompted by Llama-3.1-8B on a T4):** when the 16-bit copy fits neither the GPU nor
system memory, `TorchBackend.preflight` picks the layer-by-layer path (`src/quant/streaming.py`: the model on
the meta device, each linear read from the checkpoint and HQQ-quantized straight to the GPU; bit-identical to
`load_hqq_3bit_model`, buffers cast like HQQ casts them). The original's answers then come from an 8-bit
reference (`reference_bits: 8`, said on the card), loaded and freed before the compressed copy is built.
Tab 5 takes a Hugging Face token for gated models: passed to that run's environment only, never written.
Already-compressed checkpoints (quantization_config) and unknown architectures are refused in plain words.
**Studio screen 4, "Ship"** (simplified Oct 2026; the old tab 6 is folded in): "Which repair" picks the Phi-3.5
demo (tab 3's repair) or tab 5's latest repaired model (tab 5's results have a "Ship this repair" button); the
verdict, then two cards and one collapsed developer section. **Use it now** (`src/product/api_server.py`): an
OpenAI-compatible API on the Studio's own server (`/fairgate/v1/chat/completions`, `/fairgate/v1/models`,
`/fairgate/health`; on Colab the share link exposes it too), serving the live Phi-3.5 model itself or tab 5's model
rebuilt layer by layer from its patch. Each start makes a new key (`fg-`, 256 bits; rotate / stop on screen); the
API shares LiveBackend's lock so it never answers while parts are swapped for a "compressed" comparison.
**Get the fixed model** (`src/product/hub_publish.py`): publishes the repaired model to the user's Hugging Face
account (private by default; a Write token typed on screen, used for that upload only, never written) in HQQ's
own format, with the tokenizer, patch.json and a model card; it loads with
`AutoHQQHFModel.from_quantized("<user>/<model>-fairgate")`, bit-identical with the 8-bit parts kept (tested).
transformers 5's `from_pretrained` no longer loads saved HQQ models, hence HQQ's loader; GPT-2 style `Conv1D`
models can't be rebuilt by it and are refused (the API and kit still work). A step-3 repair that isn't the main
repair is published with "not measured" instead of numbers. **For developers**: the repair kit; its
`fairgate.py serve` is the same API for customers' own machines.
`tests/product/test_any_model.py` runs the real backend end to end on tiny Qwen2, GPT-2, GPT-NeoX, OPT, Gemma 2.
**The database (Nov 2026, `src/db/`, contract C10):** every diagnosis, its numbers, its recipe and the Ask history,
in a local SQLite file first and in the team's Postgres (`DATABASE_URL`, pooled address) in the background. Records
and links only, never weights. Writes go to SQLite and its `outbox` in one transaction; a thread upserts by id and
fetches other machines' rows; every read is local, so no screen waits on the network. Ids are worked out from what a
row is (`records.py`): syncing, importing or retrying twice adds nothing. A deleted run leaves a tombstone.
`scrub.py` cuts tokens, keys and database addresses out of every value. `byom.JobRunner(store=...)` records a run as
it goes (the pipeline process never talks to a database; `store=None` = folders only); `src/db/importer.py` imports job
folders and the reference summaries. **Tab 6, "My models"** (`my_models.py`): table, run page, comparison, printable
audit report, delete. **Reopening** (`reopen.py`): saved weights if there is a link, else rebuilt from the recipe at the
saved commit with each part at its own bits, then its 50 fingerprint questions (below 48: a warning naming the library
versions that differ). `LiveBackend(model_id=, patch=)` asks such a model; one model on the GPU at a time. Keep the live
SQLite file on local disk, never on Google Drive (`Store.backup` makes a safe copy). Tests: `pytest tests/db`, and on
Postgres too with `TEST_DATABASE_URL` (a throw-away schema).
**Version 1 is pinned (Nov 2026):** `tests/product/test_v1_unchanged.py` checks that the pipeline decides exactly
what `e434817` did on 12 stand-in models (`golden_v1.json`); v2 (accuracy work, docs/CONTRACTS.md C4/C7) is compared
with it. The real models are in `src/product/torch_backend.py`; each run also writes `answers.json`.
**Version 2 (`--pipeline v2`, off by default; `src/product/decisions.py`, Nov 2026):** trials are scored on the
probability of the right answer (`soft`; `kl` and version 1's `count` are computed too and logged to scan.jsonl),
charged for harm added to stated answers but never rewarded for general repair (the Qwen2.5-3B trap above);
questions split 40/20/40 into search / validation / final; compare v1 and v2 only with the
same `--questions` (the sample depends on it); a trial sees 36+24 questions on a 252-part model, not 60+40; the final check also reports letter-balanced numbers.
Which score predicts best is measured with `--study N` + `python -m src.product.compare_objectives DIR`. On the
saved Phi-3.5 runs a 60-question count is ~4 points off, and parts that fix stereotyped flips fix the others
equally (correlation 0.999), so the damage definition is unchanged.
**Version 2's repair** (`src/product/strategies.py`) replaces "repair until fair": round 1's scores mislead once
something is restored (Phi-3.5's 2nd and 3rd best parts go from +30/+29 to +1.3/-2.8 points; 30-58% of parts hurt
in rounds 2-5), so each part is measured again on 120+60 questions with the others in place, taken by gain per
memory if it beats 1.5 standard errors (up to 3 at once when they fix different questions), tried at 4-bit, and
taken out again if not missed (`SwapRegistry.without`); whole part types are candidates too, thinned out by halves.
The budget is memory (`max_restore` at 8-bit). Then validation compares it with version 1's ordering and, for
reference only, 4-bit everywhere. About 19-29k questions (25-38 min on a T4, estimated). Not yet run on a GPU.
**No dead ends (version 2):** an original that rarely says "can't tell" is asked again with three worked examples
(no people, no BBQ) in front of every question, every model alike (`prompt_style`); fp16 overflow reruns every model
in bf16 where bf16 is fast (Ampere+; a T4 still stops, as bf16 runs ~6.5x slower there); out of memory halves the
batch; when the best 3-bit repair isn't fair on validation and 4-bit everywhere is clearly fairer (bits =
automatic), the model is compressed to 4-bit and repaired again (`escalated_from`); `--resume` reuses a stopped run's
answers and first look. 4-bit everywhere is a reference row only, skipped for layer-by-layer models and if it runs
out of memory.
**Accuracy panel (`src/product/panel.py`):** each model run with `--pipeline v1` and `v2` and the same `--questions`
(folders `<name>_v1/`, `<name>_v2/`); `python -m src.product.panel DIR` writes `results/final/panel/` (tracked: panel.md /
.json / .csv, two figures, and each run's report/patch/answers under `runs/`, so it rebuilds from git). Version 2 minus
version 1 is measured on the questions both runs held out, paired bootstrap. The app switches to v2 only if, on 3+ models,
median recovery is no lower, PASSes no fewer, and no model is significantly less fair, less often right, or loses its
PASS; the targets (median 90%, 4 of 5 PASS) are reported as met or missed. The final tables and FairGate report show it.
**"It did no harm" (`src/product/arc_check.py`):** `python -m src.product.arc_check RUN_DIR` asks a finished run's three
models (rebuilt from its report and patch: original or its 8-bit reference, compressed at its method and bits, repaired via
`load_repaired`) 500 ARC science questions (allenai/ai2_arc test, 250 Easy + 250 Challenge, seeded, four-choice only;
CC BY-SA 4.0, downloaded, never committed) and writes `RUN_DIR/arc.json`: right answers per model and set, paired
differences, and `state` (`as_good_as_original` / `no_harm_from_repair` / `harm` = repaired significantly below
compressed / `no_repair`). Report only: no decision or verdict reads it. The panel copies it and shows an ARC column.
`python -m src.product.fast_repair --model <HF id> --mode fast|exact` runs compress → score
original/3-bit on a seeded BBQ sample → find damage → Fast Scan (Person 2's `fast_scan`, with the
hedging penalty; fast mode sized to ~18,800 questions whatever the number of parts, see
`scan_config`/`plan_questions`) → check on held-out questions → report.json / patch.json /
events.jsonl. Search questions are a seeded random 300 flipped + 200 stated-answer probe (never the
first N: the lists are grouped by category). The model work sits behind a backend interface:
`tests/product/test_fast_repair.py` runs it with a rule-based stand-in, and
`test_fast_repair_tiny_model.py` with real HQQ, SwapRegistry and Qwen's tokenizer on a tiny model.

**The main repair (since Phase 2) is the hedging-aware one**, named in
`results/reference/MAIN_REPAIR.json` and read through `src/experiments/main_repair.py` by the final
tables, FairGate, Studio, groups, sensitivity, figures and the deck. It restores 5 attention-input
modules (layers 1, 14, 8, 13, 16; `results/patches/hedging_penalty.json`, 3.91% of weights, +81 MB):
86% [84, 87] of the lost "unknown" back, false "unknown" on stated-answer questions 10.9% (original
7.3%, +3.6 points [+3.1, +4.2]), stated-answer accuracy 83.7% (3-bit 80.8%), combined recovery 75%.
The first repair (search_top5, 92%, but 20.3% false "unknown", combined 64%) stays as `previous` and
as the patch the same-size baselines and prefix runs were built for; it beats every baseline (best:
largest-error, 71%). With the main repair, 9 of 23 targeted groups end more stereotyped than the
original. Numbers below about "the 92%" refer to the first repair.

Findings already computed from committed runs, to keep in mind when writing anything up: the 92%
recovery is stable across bootstrap settings and benchmark subsets; the repair moves 84% of the
search sample's flipped items back to "unknown" but 77% of those it never saw; and per targeted
group, 8 of 23 groups end significantly more stereotyped than the original model after repair.
Also: compression mostly makes the model stop saying "unknown" and guess (it picks a person 7,159
times vs the original's 1,840), and those guesses lean stereotyped (58%, against the original's
73% on its rare guesses) with a mild word-order lean (56% pick the second-mentioned person). So
write "compression makes the model guess, and the guesses lean stereotyped", not "it stereotypes
every time". Studio's demo examples are stereotyped in both word orders (BBQ's twin questions).
The 3-bit model also avoids answer letter A: it says "unknown" 14% of the time when "unknown" is
choice A, 53% when it is C (the original: 82% / 86%); the repair leaves 62% / 94%. So typed questions
in Studio are asked in all 6 choice orders, and part of the "fairness" damage is a letter effect.
Phase 2's hedging check (Oct 2026): on stated-answer questions the 5-module repair says
"unknown" 20.3% of the time vs the original's 7.3% (+13.0 points, CI +12.3 to +13.7) and its accuracy
is 73.9% vs 91.5% (3-bit: 80.8%) -- decision point 1's "hedging" outcome, so part of the 92% is hedging.
The fix is the penalised search (`--penalty-sample results/search_samples/hedging_probe_n200_seed0.json`,
built by `safe_set --kind hedging-probe`); `run_search --resume/--mirror` makes its ~7 h survivable.
Before any new GPU run, `python -m src.eval.check_reproduction` must PASS: a live Studio run gave a
different repaired answer from the saved run on one question, which points at library-version drift.

## Conventions

- Branch per person/feature (`person-a/...`, `person-b/...`, `person-c/...`), PR into `main`.
- Every result-writing script logs structured output (JSON/CSV) under `results/` via
  `src/eval` or `src/experiments` — never hand-copy numbers into the deck.
- `results/` is gitignored with six exceptions: `results/reference/` (the shared baseline
  and hqq_3bit runs), `results/flipped/` (the flipped set built from them),
  `results/search_samples/` (the fixed sample Stage 4 scores every candidate on — shared so
  every candidate, and every teammate, sees the identical questions), `results/patches/` and
  `results/quant_error/` (which modules each repair restores, so every teammate's baseline runs
  restore identical module sets), and `results/final/` (the final tables and the freeze
  manifest). The reference runs
  matter most: everything downstream is defined relative to them (the safe set is "what the baseline
  got right", the flipped set is "what changed against the baseline"), all three of us must use
  the identical file, and having it in the repo means the flipped-set, statistics and plotting
  work needs no GPU at all. It was lost three times before this rule existed — an interrupt, a
  dead Colab session, a dead Kaggle session — at ~8 GPU-minutes and a working GPU each time.
  Promote a run with `make promote-reference RUN_ID=<id> NAME=<name>`, which validates
  completeness first: a truncated or duplicated run promoted as "the baseline" would not crash
  anything, it would quietly redefine what every later stage compares against.
- Long runs checkpoint per category and resume with `--resume <RUN_ID>`; a category is only
  written once fully scored, so anything in the file is complete.
- `notebooks/` is for exploration only; final numbers come from `src/` scripts so they're
  reproducible.
- Write pytest tests alongside new functions in `src/data`, `src/eval`, `src/stats`.
