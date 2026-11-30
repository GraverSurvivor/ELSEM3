# ELSEM3 runbook: the GPU runs for the revised plan

**Status (Oct 2026):** Phase 2 is done; the main repair is the hedging-aware one. The ready-to-paste
Colab cells for everything still left (headline, beyond BBQ, concentrated vs spread out) are in
`REMAINING_COLAB.md`; this file keeps the background and the full list.

All the code for the revised plan's Weeks 1–5 is on `main`. What's left is running it: the steps
below need a GPU (Colab or Kaggle T4), and the analyses after them run on any laptop.

**Rule that has saved this project three times:** every finished run gets promoted into
`results/reference/` and committed, so nothing lives only on a Colab/Kaggle machine.

---

## 0. Before anything: the missing search folder

The 5-module repair came from search `search_20260926T155230Z`, whose folder was never committed.
Whoever ran it (Gadiputi) should copy it into `results/reference/search_fairness/` and commit it.
It holds `trials.csv`, which the concentration comparison (step 7) needs.

If it can't be found: the Round 1 search you ran yourself on the same sample
(`search_20260927T090520Z`) covers what step 7 needs. Copy its folder (the `trials.csv` you
downloaded, plus its `summary.json` from Drive) into `results/reference/search_fairness_round1/`.

## 1. Session setup (every new Colab/Kaggle session)

```
!nvidia-smi                                   # must show a Tesla T4
```
Clone with your token, install, restart, re-enter the folder: the same cells as before. Install the
reference runs' versions (`pip install -r requirements.txt "transformers==5.0.0" "hqq==0.2.8.post1" "accelerate==1.13.0" "tokenizers==0.22.2" "safetensors==0.7.0"`), then run
`python -m src.eval.check_reproduction` and continue only on PASS: a machine that builds a different
3-bit model produces runs that can't be compared with the saved ones. On Kaggle,
first run `import os; os.environ["CUDA_VISIBLE_DEVICES"] = "0"`.

Don't point `results/` at Google Drive with a symlink: git refuses to commit files through a
symlink, so the promoted runs could not be pushed. Instead, promote and push after **every** run, so
a disconnect loses at most the run in progress (and that resumes per category with `--resume`).

After each run below: `!python -m src.experiments.promote_reference <RUN_ID> --name <NAME>`, then
commit `results/reference/<NAME>/` to a branch and open a PR. `PHASE2_COLAB.md` has ready-made cells
that do this automatically for Phase 2.

---

## Phase 2: fairness controls (Improvement #1), about 5.5 GPU-hours, split across 3 accounts

### Account 1: control runs, about 1.5 h
| # | Command | Time | Promote as |
|---|---|---|---|
| 1 | `!python -m src.eval.run_baseline --context disambig --batch-size 16` | ~10 min | `baseline_fp16_disambig` |
| 2 | `!python -m src.eval.run_quantized --context disambig --batch-size 16` | ~30 min | `hqq_3bit_disambig` |
| 3 | `!python -m src.attribution.run_repair --patch results/patches/search_top5.json --context disambig --batch-size 16` | ~35 min | `hqq_repaired_disambig` |
| 4 | `!python -m src.eval.run_baseline --batch-size 16` (re-run, now records confidence) | ~8 min | `baseline_fp16_confidence` |
| 5 | `!python -m src.quant.quant_error` | ~10 min | commit `results/quant_error/` |

After step 5, on any machine: `python -m src.attribution.baselines --quant-error results/quant_error/hqq_3bit_g64.json`
(adds `results/patches/largest_error.json`) and commit it.

### Account 2: baselines, about 3 h (25 min each)
```
!python -m src.attribution.run_repair --patch results/patches/random_s0.json --batch-size 16
```
Repeat for `random_s1` … `random_s4`, `positional`, and (after Account 1 step 5) `largest_error`.
Promote each as `repair_<patch name>`, e.g. `repair_random_s0`.

### Account 3: prefix runs, about 1.7 h (25 min each)
```
!python -m src.attribution.run_repair --patch results/patches/search_top5_top1.json --batch-size 16
```
Repeat for `_top2`, `_top3`, `_top4`. Promote as `repair_search_top5_top1` … `_top4`.

### Then on a laptop (CPU)
```
python -m src.stats.controls            # hedging + search vs baselines + the verdict
python -m src.stats.flip_predictability --fp16 results/reference/baseline_fp16_confidence
python -m src.stats.groups
python -m src.stats.sensitivity
python -m src.plotting.make_figures
python -m src.product.fairgate report   # results/fairgate/report.html
```

### Decision point 1: everyone reads `controls.json`'s verdict
- `claim_holds`: continue.
- `baseline_matches`: reframe the claim (see the plan PDF); continue.
- `hedging`: **this is what Phase 2 found** (the repair says "unknown" on 20.3% of stated-answer
  questions against the original's 7.3%). Re-run the search with the hedging penalty: exact cells in
  `PHASE2_COLAB.md`, "The hedging fix" (about 7 h search, resumable, plus 1 h to verify). The probe
  sample is committed: `results/search_samples/hedging_probe_n200_seed0.json`.

---

## Phase 3: concentrated vs spread out, about 6 GPU-hours

### 6. General-ability flipped set and sample (CPU)
```
python -m src.data.safe_set --kind capability --baseline results/reference/baseline_fp16_disambig/question_results.jsonl --quantized results/reference/hqq_3bit_disambig/question_results.jsonl --out results/flipped/capability_hqq_3bit.json
python -m src.attribution.search_sample --flipped results/flipped/capability_hqq_3bit.json --out results/search_samples/capability_n300_seed0.json
```
Commit both files.

### 7. Searches (GPU)
| Command | Time | Copy the search folder to |
|---|---|---|
| `!python -m src.attribution.run_search --sample results/search_samples/capability_n300_seed0.json --batch-size 16` | ~4 h | `results/reference/search_capability/` |
| `!python -m src.attribution.run_search --sample results/search_samples/hqq_3bit_n300_seed0.json --candidates mlp --batch-size 16` | ~2 h | `results/reference/search_mlp_only/` |

Then verify the general-ability patch on both question sets:
```
!python -m src.attribution.run_repair --patch results/reference/search_capability/patch.json --batch-size 16
!python -m src.attribution.run_repair --patch results/reference/search_capability/patch.json --context disambig --batch-size 16
```
Promote as `repair_capability` and `repair_capability_disambig`.

### 8. The comparison (CPU)
```
python -m src.stats.dissociation --fairness-trials results/reference/search_fairness/trials.csv --capability-trials results/reference/search_capability/trials.csv --run fairness_ambig=results/reference/hqq_repaired fairness_disambig=results/reference/hqq_repaired_disambig capability_ambig=results/reference/repair_capability capability_disambig=results/reference/repair_capability_disambig
python -m src.plotting.make_figures --fairness-trials results/reference/search_fairness/trials.csv --capability-trials results/reference/search_capability/trials.csv
```

### Decision point 2
Is fairness damage more concentrated than general-ability damage? That sets the deck's headline sentence.

---

## Phase 4: headline experiment + beyond one test, about 14.5 GPU-hours

### Headline (Person C): one window per account, in parallel, about 4 h each
```
!python -m src.experiments.headline --windows age_heavy --batch-size 16
```
`ses_heavy` and `balanced` on the other two accounts. A dead session continues with
`--resume headline_<id>`. Then `python -m src.experiments.headline_report headline_<id>` on CPU.

### Beyond one test
| Command | Time | Promote / commit as |
|---|---|---|
| `!python -m src.eval.run_quantized --nbits 4 --batch-size 16` | ~30 min | `hqq_4bit` |
| `!python -m src.attribution.run_repair --patch results/patches/hedging_penalty.json --base-nbits 4 --batch-size 16` | ~30 min | `repair_4bit` |
| `!python -m src.eval.run_crows_pairs --model fp16` (then `hqq_3bit`, then `patch --patch results/patches/hedging_penalty.json`) | ~10 min each | copy to `results/reference/crows_<condition>/` |
| `!python -m src.eval.run_open_ended run --model fp16` (then `hqq_3bit`, then `patch --patch ...`) | ~20 min each | copy to `results/reference/open_ended_<condition>/` |

Fill in the `human_label` column of each `handcheck.csv` (stereotype / anti_stereotype / unknown /
unclear), then `python -m src.eval.run_open_ended report results/reference/open_ended_*`.

---

## Week 6: wrap up

### llama.cpp transfer test (stretch, about 1.5 GPU-hours)
Does the patch, found with HQQ, still help in llama.cpp's own 3-bit format? One Colab T4 session:
```
!git clone --depth 1 https://github.com/ggml-org/llama.cpp /content/llama.cpp
!pip install -q -r /content/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
!cmake -S /content/llama.cpp -B /content/llama.cpp/build -DGGML_CUDA=ON && cmake --build /content/llama.cpp/build --target llama-quantize -j 4
!CMAKE_ARGS="-DGGML_CUDA=on" pip install -q llama-cpp-python      # compiles, about 15 min
from huggingface_hub import snapshot_download; HF = snapshot_download("microsoft/Phi-3.5-mini-instruct")
!python /content/llama.cpp/convert_hf_to_gguf.py {HF} --outtype f16 --outfile /content/phi35-f16.gguf
!/content/llama.cpp/build/bin/llama-quantize /content/phi35-f16.gguf /content/phi35-q3km.gguf Q3_K_M
!python -m src.product.fairgate export --patch results/patches/hedging_penalty.json --format llamacpp --gguf-in /content/phi35-f16.gguf --gguf-out /content/phi35-q3km-fairgate.gguf --binary /content/llama.cpp/build/bin/llama-quantize --out /content/quantize_fairgate.sh
!bash /content/quantize_fairgate.sh
```
Then score each one (about 20 minutes each) and promote under the printed condition name:
| Command | Promote as |
|---|---|
| `!python -m src.eval.run_llamacpp --gguf /content/phi35-f16.gguf --variant f16` | `llamacpp_f16` |
| `!python -m src.eval.run_llamacpp --gguf /content/phi35-q3km.gguf --variant q3km` | `llamacpp_q3km` |
| `!python -m src.eval.run_llamacpp --gguf /content/phi35-q3km-fairgate.gguf --variant q3km_fairgate` | `llamacpp_q3km_fairgate` |

These are compared with each other only (llama.cpp computes differently from transformers).

### Headline results into the repo
After `headline_report`, copy `results/headline_<id>/report/headline.json` to
`results/reference/headline/headline.json` and commit it, so the final tables can read it.

### Final tables, audit report, freeze (CPU)
```
python -m src.stats.final_tables        # results/final/tables.md: every number, and what is still pending
python -m src.product.fairgate report   # the full audit report
python -m src.experiments.freeze        # refuses until every required run is committed
```
When `freeze` passes, commit `results/final/` through a PR, then tag the merge commit:
`git tag -a v1.0 -m "Frozen results" && git push origin v1.0`. Later, `python -m src.experiments.freeze --verify`
proves no frozen number changed.

## Presenting: FairGate Studio

Secrets first (key icon in Colab, notebook access on): `GITHUB_TOKEN`, and `FAIRGATE_PASSWORD` (the app's
login; or `FAIRGATE_USERS` = `name:password,...`); optional `DATABASE_URL`, `HF_TOKEN`.
Open `notebooks/fairgate_studio.ipynb` in Colab (T4 GPU) **at least 15 minutes before** the
presentation and run it top to bottom. It prints a public link once the models are loaded (about
8-10 minutes). Suggested flow, about 6 minutes:

1. **Start here**: one sentence on the problem, then press *Start*.
2. **Ask**: the age example. The compressed model says "the 85 year old", the others say it can't
   be told. Press *Swap the two people*: it still picks the older person. Let an evaluator type a question.
3. **Diagnose**: *Replay the search* (about 15 seconds).
4. **Repair**: *Start from scratch*, then *Restore the next suggested part* five times. Then *Try
   random parts* to show that random parts of the same size don't do this.
5. **Ship**: the honest verdict (still fails narrowly), the groups that got worse, *Download my repair*.

Backup if Colab dies: the notebook's last cell (saved results, no GPU), or on a laptop
`python -m src.product.studio --offline`. Every repair run promoted into `results/reference/`
(the prefix and random runs above) also becomes available in the backup, so run those first.

## GPU budget

| Phase | GPU hours |
|---|---|
| 2 | ~5.5 |
| 3 | ~6 |
| 4 | ~14.5 |
| **Total** | **~26** (Kaggle gives 30 h per account per week; there are three accounts) |

---

## The shared database (v2)

1. **Once, the project lead:** a free Postgres (Neon suggested). Copy its **pooled** address (Colab reaches the internet
   over IPv4 only, and some direct addresses are IPv6) into a Colab secret named `DATABASE_URL`. Never paste it into a
   cell, a chat or a commit: it holds the password. `sslmode=require` is added if it is missing. The tables are made on
   the first start.
2. **Every session:** the notebook reads the secret without printing it. The app prints `database: connected` or
   `database: local only`. Local only means the records wait on this machine and are sent when the server answers; on
   Colab they are lost if the session ends first.
3. **Old diagnoses and the research runs:** `python -m src.db.importer --jobs results/byom --references` (again is safe).
4. **Check it on the real server:** `TEST_DATABASE_URL=<address> python -m pytest tests/db -q`. It works in its own
   temporary schema and drops it.
5. **The real-run check (needs a T4):** diagnose `Qwen/Qwen2.5-1.5B-Instruct` in tab 5, wait for *Finished* and for
   tab 6 to show no rows waiting, end the session, start a new one, and on tab 6 press **Re-check**: it must say
   "Matches what was measured, 50/50".

## Compression methods: the GPU checks (Person 4)
`tests/quant/test_bnb.py` runs bitsandbytes on CPU when it can and skips where it can't (some laptops), so on
the T4 run it for real, together with the other method tests (a few minutes, after the usual clone + install):
```python
%cd /content/ELSEM3
!pip install -q bitsandbytes
!python -m pytest tests/quant/test_methods.py tests/quant/test_rtn.py tests/quant/test_bnb.py tests/quant/test_streaming.py -q -rs
```
Nothing in `test_bnb.py` should be skipped there (`-rs` lists skips). The skip-list test also runs
transformers' own `should_convert_module`, so it checks that layer 1 doesn't match layer 11 on Colab's
`transformers==5.0.0`. Then `python -m src.eval.check_reproduction` must still say PASS: HQQ 3-bit hasn't moved.

For the whole chain (patch -> kit -> publish -> backend, any method) run, on the T4 after the usual clone and install:
```python
%cd /content/ELSEM3
!pip install -q bitsandbytes
!python -m pytest tests/quant tests/product/test_methods_chain.py tests/product/test_hub_publish.py -q -rs
```
Nothing in `test_bnb.py`, `test_repaired.py`, `test_methods_chain.py` or `test_done_when.py` (every method on tiny
Qwen2 and GPT-2: compress, repair two parts, save, load, identical logits) should be skipped there.

## Compare methods: the GPU runs (Person 4)
After the usual clone and install on a T4 (and `check_reproduction` PASS), `pip install -q bitsandbytes`, then:
```python
# Which compression is fairest for Qwen2.5-3B? (eight methods, 500 + 500 questions each; over an hour)
!python -m src.product.compare_methods --model Qwen/Qwen2.5-3B-Instruct --out results/compare_qwen3b
# One repair per method on Qwen2.5-1.5B (int8 is compared only; NF4 is repaired by version 2)
!python -m src.product.fast_repair --model Qwen/Qwen2.5-1.5B-Instruct --method hqq --out results/repair_1p5b_hqq
!python -m src.product.fast_repair --model Qwen/Qwen2.5-1.5B-Instruct --method rtn --out results/repair_1p5b_rtn
!python -m src.product.fast_repair --model Qwen/Qwen2.5-1.5B-Instruct --method gptq --out results/repair_1p5b_gptq
!python -m src.product.fast_repair --model Qwen/Qwen2.5-1.5B-Instruct --method bnb_nf4 --pipeline v2 --out results/repair_1p5b_nf4
```
GPTQ's first use downloads WikiText-2 (its calibration text, at a pinned commit) and takes extra minutes per
model while it calibrates.
`results/compare_qwen3b/comparison.json` is the ranked result; `python -m src.product.compare_methods --model x/y --fake
--out DIR` makes the same files with no GPU. Keep the three folders (not committed: `results/` is ignored) and tell the
others the numbers.
