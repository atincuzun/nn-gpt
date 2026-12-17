# AGENTS.md: thesis project "an MoE LLM that improves its own router gates"

For AI coding agents (and people) working on this thesis. Read this first. Details, exact commands and incident notes are in `moe_experiments/HANDOFF_JULIA2.md`; older history is in `moe_experiments/HANDOFF.md`. This file reflects the state of **16 Dec 2026, 00:10 CET**.

---

## 1. The idea in one paragraph

A mixture-of-experts LLM decides for every token which experts process it; a small *router* (gate) makes that decision. In this project the LLM **designs new router gates for itself**. A designed gate replaces the LLM's own routers. The gate's quality is measured by **how well the LLM then does its job**: writing PyTorch CV models (CIFAR-10) that train and reach high accuracy. Every measured gate goes into the LEMUR database, like any CV model in nn-gpt. The LLM is then fine-tuned (LoRA) on "worse gate → better gate" pairs from LEMUR, so it learns to design better gates. Then the loop repeats. The thesis asks whether this closed loop produces real improvement: better gates, and an LLM that designs better gates.

It extends the author's earlier paper, **"Closed-Loop LLM Discovery of Non-Standard Channel Priors in Vision Models"** (arXiv 2601.08517).
- **Earlier paper:** closed loop over CNN channel widths (CIFAR-100, 1 epoch). Best model 0.250 → 0.311. Mean of valid models 0.226 → 0.273 from early to late epochs (p = 0.0033).
- **Difference here:** the LLM's design changes **the LLM itself**, not the CV model it writes.

## 2. The system

```
                    ┌────────────── outer loop (designer learns) ───────────────┐
                    │                                                           │
 LEMUR (gates with  │  random gate from LEMUR + its score ──► LLM writes a gate │
 scores, CV models) │                                              │            │
      ▲             │                                              ▼            │
      │             │  inner loop (measure one gate):                           │
      │             │   1. replace routers of layers 16–23 with the gate        │
      │             │   2. train only the gate (LLM frozen), 150 steps          │
      │             │   3. LLM (with the gate) writes N CV models from nn-gpt   │
      │             │      prompts drawn from LEMUR                             │
      │             │   4. train each CV model 1 epoch on CIFAR-10              │
      │             │   5. score = mean CV accuracy, failed CV models = 0       │
      └─────────────┤◄── save gate + score to LEMUR (task moe-gate, "gate-…")   │
                    │                                                           │
                    │  every cycle: LoRA on (lower → higher) gate pairs from    │
                    │  LEMUR, so the LLM designs better gates next cycle        │
                    └───────────────────────────────────────────────────────────┘
```

- **LLM:** LiquidAI LFM2.5-8B-A1B, with the group's NN-generation adapter merged in bf16, loaded in 4-bit (`out/lfm25_nn_gate_merged_bf16`).
- **Experts:** 32 per MoE layer, 4 active per token.
- **The original router** (`transformers/models/lfm2_moe/modeling_lfm2_moe.py:179–203` in the overlay):
  - one linear map from the 2048-dim hidden state to 32 scores, no bias;
  - sigmoid;
  - a fixed per-expert offset, used only to choose the top 4;
  - the 4 weights rescaled to sum to 1.
- **New gates** keep this interface. They start as an exact copy of the router; a logits check before training confirms the copy is exact.
- **Cold start:** 50 hand-written gates (`moe_cycle/gate_catalog.py`). They are not part of the method.
- **Mirroring nn-gpt / nn-dataset** (a hard requirement of the author): prompts, LEMUR queries, random draws, duplicate checks, `nn_prefixes` filters, saving and the save rule all reuse nn-gpt / nn-dataset code or their exact expressions.

**Outer-loop conditions compared (L0–L5):**

| | LoRA training of the designer | LoRA during gate measurement | keeps a gate that wins re-measurement | new gates start from the kept gate |
|---|---|---|---|---|
| L0 | no (control) | – | no | no |
| L1 | yes | off | no | no |
| L2 | yes | on, not trained | no | no |
| L3 | yes | off | yes; designs while the kept gate is installed | no |
| L4 | yes | off | yes | yes |
| L5 | yes | on, not trained | yes | yes |

## 3. Code map

| part | where |
|---|---|
| entry point of one run | `run_moe_gate_cycle.py` → `moe_cycle/cycle.py:main` |
| set-up: load LLM, designer LoRA, reference output | `moe_cycle/setup.py` (`_validate_args`, `_setup_run`) |
| outer loop: propose, measure, keep, LoRA | `moe_cycle/search.py` (`_run_outer_search`, `_propose_gate`, `_run_candidate_once`) |
| gate generation, validation, duplicate checks | `moe_cycle/candidates.py`, `moe_cycle/gate_source.py` |
| gate prompt text | `moe_cycle/gate_prompt.py`, `ab/gpt/conf/prompt/{test,train}/Gate_proposal.json` (key `reference_best`) |
| inner loop: gate training, CV generation, CV training | `moe_cycle/epochs.py` |
| per-run gate store (records, weights, index) | `moe_cycle/gate_store.py` |
| LEMUR: conditions, save, pairs, random reference gate | `moe_cycle/gate_lemur.py` (`measurement_conditions`, `save_scored_gate`, `lemur_gate_pairs`, `lemur_reference_gates`, `row_matcher`) |
| kept gate, re-measurement, seeds, resume | `moe_cycle/gate_persist.py` |
| designer LoRA training | `moe_cycle/phase_b.py`, `moe_cycle/phase_b_runner.py` |
| LoRA pair query config | `ab/gpt/conf/prompt/train/Gate_improve.json` (`nn_prefixes ["gate-"]`, `improve: true`) |
| gate-training prompts | nn-gpt `NN_gen.json`; `NN_gen_own.json` = the LLM's own working CV models (`gx-q3-cv-*`) |
| experiment stages, shared GPU queue, report | `moe_experiments/gatex.py` (`q3_plan`, `q5_arms`, `run`, `write_report`) |
| SLURM job script | `moe_experiments/q3_scripts/slurm_step.sbatch` |
| nn-gpt code that is mirrored | `ab/gpt/util/tune/Tune.py:nn_gen`, `ab/gpt/util/eval/Seed.py`, `ab/gpt/util/prompt/NNGenPrompt.py`, `ab/gpt/util/llm/Chatbot.py` |
| nn-dataset code that is used | `ab.nn.api.data`, `ab/nn/util/db/Read.py` (random order at :201), `Query.py` (join at :512), `Write.save_nn` |

**Measurement conditions.** A gate's score belongs to the setting it was measured in: LLM, scorer version, gate init, gate-training settings and data, CV prompt procedure, sampling, CV training. These are stored with every LEMUR row (prm `gate_conditions`, plus fingerprints). Pairs and prompt references only use rows with equal conditions.
- The number of CV models per measurement is **not** a condition (`POOLED` in `gate_lemur.py`).
- Changing gate-training steps or data creates new conditions. Existing gates then no longer pair with new ones.
- The gate learning rate is **not** a condition (since 17 Dec): it is the gate's own hyperparameter (see below). Older rows still carry it in their stored conditions; matching leaves it out (`POOLED`).

**Gate training hyperparameters (since 17 Dec, `moe_cycle/gate_hparams.py`, default `--gate-hparams llm`).** They are handled as nn-gpt handles a CV model's `prm`:
- **Part of the gate, not of the experiment.** A gate has `lr` (AdamW learning rate of the gate parameters) and `momentum` (AdamW's first beta; 0.9 = AdamW's default, which every gate before this change was trained with).
- **The LLM proposes them.** It answers `<hp>{"lr": ..., "momentum": ...}</hp>` before `<gate>...</gate>`, with exactly the keys of the gate's `supported_hyperparameters()`, which is nn-gpt's obligatory-keys rule. An answer without usable `<hp>` is retried like an invalid gate.
- **They are applied and stored.** The gate is trained with them, and they are stored as the LEMUR stat row's `prm` (`lr`, `momentum`) and in the gate record (`gate_hparams`).
- **Prompts and pairs carry them.** The design prompt shows the reference gate with `<hp>{prm}</hp>` (as `test/NN_gen.json`). LoRA examples show the lower gate's `<hp>` and teach `<hp>{higher gate's prm}</hp>` plus its code (as `train/NN_gen.json`).
- **Each gate counts with its best run** (as `lemur.data(only_best_accuracy=True)`), merged over all stored runs of the same code.
- **Re-measurements** (keep step, rematch) use the hyperparameters of the gate's first measurement.
- **Gates without an LLM answer** (original router, hand-written gates, gate files) use `--gate-learning-rate` / `--gate-momentum`.
- **`--gate-hparams fixed`** gives the behaviour before this change: one learning rate for every gate, and no `<hp>` in prompts.


## 4. What the data says so far

Setting unless stated: 40 CV models per gate measurement, 1 CV epoch, gate trained 150 steps at learning rate 1e-4 on `NN_gen.json`. Full tables are in `HANDOFF_JULIA2.md` §5 and `out/gatex/report.md`.

**Original router, trained 0 / 150 / 600 steps** (3 repeats each):

| steps | mean score |
|---|---|
| 0 | 0.141 |
| 150 | 0.131 |
| 600 | 0.086 |

Over all 8 measurements at 150 steps (including the 5 repeats below) the router scores 0.143, the same as untrained. **Training the router for 600 steps makes it worse; 150 steps leaves it unchanged.**

**Same gate measured 5 times:**
- original router: 0.150 ± 0.028;
- geglu: 0.252 in its first measurement, mean 0.042.

Spread between gates divided by spread within one gate's repeats: 1.04. **One measurement cannot rank gates.**

**All measurements by group:**

| gates | n | score | CV models that work | accuracy of working CV models |
|---|---|---|---|---|
| original router, untrained | 3 | 0.141 | 30 % | 46.8 % |
| original router, 150 steps at 1e-4 | 8 | 0.143 | 32 % | 45.2 % |
| original router, 600 steps at 1e-4 | 3 | 0.086 | 19 % | 44.9 % |
| hand-written, first measurement (GPU-fault runs excluded) | 50 | 0.114 | 26 % | 44.2 % |
| LLM-designed | 99 | 0.083 | 19 % | 44.5 % |

**Gates change how many CV models work, not how accurate the working ones are.** *(Corrected 16 Dec: the 5 repeat measurements of the router were trained 150 steps; an earlier version of this table listed them as untrained.)*

**Outer loops L0–L5** (2 runs × 3 cycles × 18 designs each):

| condition | working designs of 108 |
|---|---|
| L0 | 0 |
| L1 | 22 |
| L2 | 28 |
| L3 | 23 |
| L4 | 6 |
| L5 | 20 |

- Mean score of LLM-designed gates per cycle: 0.086, 0.091, 0.072. No trend.
- 21 designs were re-measured against the router; none was confirmed better.
- **LoRA taught the LLM to write gate code that works (0 % → about 27 %), not gates that help.**

**LEMUR now holds:**
- 155 gate networks (100 LLM-designed, 50 hand-written, 5 router entries), 234 result rows;
- 98 gates in the main comparable group;
- 1,719 of the LLM's own working CV models (`gx-q3-cv-*`).

**q4t, gate-training settings test** (finished 16 Dec 05:48; 100 CV models, 2 repeats per cell, same CV prompts):

| gate | untrained | lr 1e-4 (as in q3) | lr 1e-5 | trained on own CV models |
|---|---|---|---|---|
| original router | 0.128 | 0.111 | 0.139 | 0.127 |
| hand-written 09 | – | 0.101 | 0.139 | 0.094 |
| hand-written 38 | – | 0.095 | 0.123 | 0.123 |
| LLM-designed 2eb83ce4 | – | 0.094 | 0.128 | 0.125 |
| LLM-designed 6412e1a7 | – | 0.064 | 0.158 | 0.136 |
| LLM-designed a9906e12 | – | 0.050 | 0.133 | 0.034 |
| mean over gates | | 0.086 | 0.137 | 0.107 |

- lr 1e-5 beats lr 1e-4 for all 6 gates (+0.051 on average): the old gate training held the gates back.
- `own` runs started before 23:26 on 15 Dec used the wrong training data and are excluded (§7).

**q4c, confirmation** (finished 16 Dec 13:08; rule fixed before the results; 7 paired repeats per gate, same CV prompts and seeds per repeat):

| | mean of 7 | paired difference to the untrained router | 95 % interval | repeats higher |
|---|---|---|---|---|
| LLM-designed 6412 at lr 1e-5 | 0.150 | +0.019 | −0.001 to +0.039 | 6 of 7 |
| original router at lr 1e-5 | 0.145 | +0.013 | −0.005 to +0.031 | 4 of 7 |
| original router, untrained | 0.131 | – | – | – |

- **Not confirmed** by the fixed rule: the interval for 6412 vs the untrained router reaches −0.001.
- 6412 vs the router at lr 1e-5: +0.006 (−0.010 to +0.022). The LLM's design adds no measurable gain over the original router trained the same way; the gain over the untrained router comes mostly from training at lr 1e-5.
- The sd of the paired differences (about 0.022) means 7 pairs can resolve only effects above about 0.02; an effect of 0.019 needs about 11–12 pairs for 80 % power.
- Table: `Documents/q4c_confirmation_2026-12-16.md`; script `moe_experiments/q3_scripts/q4c_analysis.py`.

**Interpretation, and what is still open:**
1. **Established:**
   - Every new gate starts as an exact copy of the router (about 0.14 untrained in q3). After 150 steps at learning rate 1e-4, the new designs score lower on average (hand-written 0.114, LLM-designed 0.083): this training moves the new architectures below their starting point. The router itself is unchanged at 150 steps and worse at 600.
   - Score differences between gates are at the level of measurement scatter.
   - Gates mainly change the share of CV models that run.
2. **Why no gate has beaten the router yet:** gates are trained by next-token loss on other networks' code, not on the outcome that is scored. Training also moves routing away from what the experts were trained under. This is a property of the procedure, not proof that better gates do not exist. A richer gate can represent the router exactly, and the task (PyTorch code) is narrow.
3. **Open:** with lr 1e-5, trained gates sit about 0.013–0.019 above the untrained router, not yet confirmed. Does an adequately powered replication (about 12 pairs) confirm it, and does gate training aimed at the score (§6) give a larger gain?

## 5. Experiments: stages and status

| stage | what | status |
|---|---|---|
| q3 | 50 hand-written gates, router step check, 5× repeats, L0–L5 (2 runs each) | done |
| q3b | 1 GPU vs 2 GPUs: 1,422 s vs 799 s for the same 4 gates (1.78×) | done |
| q4t | 6 gates × 3 gate-training settings (`cur`, `lowlr`, `own`) × 2 repeats + untrained router; 100 CV models | done (16 Dec 05:48) |
| q4c | confirmation: 6412 at lr 1e-5, untrained router, router at lr 1e-5; 5 more repeats each (7 with q4t) | done (16 Dec 13:08): not confirmed (+0.019, interval −0.001 to +0.039) |
| q5s | test version of q5 (L1, L2, L4; tiny sizes; real LEMUR, no saving) | 18/19 done; to be checked against `HANDOFF_JULIA2.md` §9.2 |
| q5 | **L0–L5 with more data:** 10 cycles × 200 designs per condition, 100 CV models per gate; each cycle split into 10 parts on separate GPUs; 653 runs, about 3,000 GPU-hours, about 2 weeks on 10 GPUs | ready, **not submitted**; submit command in `HANDOFF_JULIA2.md` §9.3 |

**What q5 can show:**
- whether LLM-designed gates in late cycles score higher than in early cycles, per condition, with L0 as the control;
- whether any gate is confirmed better than the original router.

With about 120 scored gates in early and in late cycles, a shift of about 0.015 in the mean is detectable (gate-to-gate sd 0.041). Report the same statistics as the earlier paper: early vs late mean (permutation test), best so far, share of working designs.

## 6. Planned direction: gates consistently better than the router (concept, not built)

1. **Train the gate for what is scored.**
   - Let the LLM write several CV models per prompt under the current gate. Record whether each runs and how accurate it is.
   - Train only the gate on that outcome:
     - next-token loss on the LLM's own high-accuracy working CV models (repeated with fresh samples);
     - or preference pairs (working vs failing output for the same prompt);
     - or reinforcement learning with accuracy as the reward.
2. **Stay close to the original routing.** Start from the exact copy and penalize the distance to the original routing, so experts keep receiving the tokens they were trained on.
3. **Give new gates information the linear router lacks:** the previous layer's routing, a context summary, the position in the code.
4. **Use the right baseline:** the original router trained with the same new procedure.
5. **Measure for "consistently better":**
   - paired prompts and seeds;
   - screen many gates, then re-measure the top ones until the lower confidence bound of (gate − router) is above 0;
   - a final check on unused prompts;
   - report the share of working CV models and their accuracy separately.
6. **Train the designer LoRA only on pairs whose difference was confirmed.**

**First decisive test:** can step 1 make the plain router beat the untrained router?

## 7. Working on julia2: rules for agents

**Cluster** (julia2.hpc.uni-wuerzburg.de; the cluster's own AGENTS.md rules, which the author insists on):
- **Do not run computations on the login node** (4 cores and 16 GB per user there). Use `srun -p cpu_standard ...` for CPU work, or `srun --jobid=<job> --overlap ...` inside a running job. The partition `standard` rejects CPU-only jobs.
- Never use `du`; use `getfattr -n ceph.dir.rbytes <dir>`.
- No global `grep`/`find` in `/home` or `/data`.
- No `sudo`.
- Check free memory before running anything.
- **GPU jobs:**
  - `--partition=standard,gpu_computervision,gpu_computervision_long --qos=computervision --gres=gpu:2 --exclude=jnfat06,jn[001-020],jn[101-120]`;
  - jnfat06 has a GPU with uncorrectable ECC errors; never use it.
  - The job script and full commands are in `HANDOFF_JULIA2.md` §3.
- **GPU budget:**
  - The group QOS `computervision` has **45,540 GPU-hours per month**, apparently reset on the 1st.
  - On 15 Dec, 29 % was used. The group often reaches 75–98 % by month end.
  - Give the GPU-hour cost before any large launch.
- **Storage:**
  - **Home is at 178 of 187 GiB.** The LEMUR database (`db/ab.nn.db`) and logs live there.
  - Large outputs belong in `/data/42-julia-hpc-ai-cv-students/s497179`, which has no quota. Link them from `out/gatex/<stage>`.
- **Pushing:** julia2 cannot push to GitHub. Bundle the commits and push from the workstation (10.85.13.57).
- **Unpushed commits:** d5ee27a8b, e08688fd9, f31cca83f, 860e89c69, e22e8f128, a7c0c28b5.

**Several agents work in this repo at the same time.**
- On 15 Dec, another session changed `moe_cycle/cli.py`, `moe_cycle/context.py`, `moe_cycle/gate_lemur.py` and `test/test_nngpt_data.py`. These changes are **not committed**. They fix `--sft-nn-prefixes`, whose default had overridden the prompt config's `nn_prefixes`, so `NN_gen_own.json` trained on all LEMUR families.
- The same session submitted job 6613088 (`../scripts/q4t_own_replay.sbatch`, writing to `q4t/*_ownfix_r0`).
- **Before acting:**
  - run `git status` and `squeue -u $USER`;
  - never commit, revert or overwrite changes or jobs you did not make; stage only your own files;
  - every new run reads `moe_cycle` from the working tree, so an edit there changes all runs that start afterwards.

**Experiment discipline:**
- Mirror nn-gpt / nn-dataset exactly. Before saying how something works or how it differs, read the code and cite file:line.
- Do not change measurement conditions by accident: gate-training steps, learning rate, data, the LLM, sampling, CV training. Changing them separates new data from the existing LEMUR gates.
- Test a new stage at small size before the full launch. The q4t LLM-gate runs were never test-run, failed at start and cost GPU slots.
- Keep a watcher on running jobs and re-arm it after every trigger.

**Talking to the author:**
- Use plain, literal, scientific language; be direct and concise.
- Do not use "arm", "bank", "smoke", "noise", "floor", "yield", "draw" or "slot" as words to the author; say what is meant.
- Think about how the LLM can be adapted (LoRA/SFT, data) instead of only listing problems.
- No unrequested disk checks.

## 8. Where things are

| | path |
|---|---|
| repo (julia2) | `/home/s497179/dev_nngpt/nn-gpt`, branch `feature/moe-gate-experiment` |
| environment | `.venv` + `PYTHONPATH=$HOME/dev_nngpt/overlays/transformers-5.17:$PWD` |
| outputs | `out/gatex/<stage>/<run>/` (gate stores, records, CV models); large stages in `/data/.../dev_nngpt/out/gatex/` |
| logs | `logs/gatex/<stage>/<run>.log`, `logs/gatex/slurm-<job>.out` |
| report | `out/gatex/report.md` (`python moe_experiments/gatex.py --report`) |
| progress scripts | `../scripts/q4t_results.py`, `../scripts/q5_status.py q5`, `../scripts/check_lemur_pool.py` |
| handoffs | `moe_experiments/HANDOFF_JULIA2.md` (current), `moe_experiments/HANDOFF.md` (history) |
| earlier paper | arXiv 2601.08517 |
