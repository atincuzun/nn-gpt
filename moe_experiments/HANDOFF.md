# HANDOFF — MoE gate self-improvement in nn-gpt (written 2026-12-14 for a session with zero context)

Read this first, then `moe_experiments/GATE_LOOP_DESIGN.md` (design detail and decisions),
then the code it points to. Everything below was true at 2026-12-14 ~17:00 CET.

---

## 0. In one paragraph

The user (PhD/research student, owner of `github.com/atincuzun/nn-gpt`, branch
`feature/moe-gate-experiment`) is adding **gate (MoE router) self-improvement** to nn-gpt.
An LLM (LiquidAI LFM2.5-8B-A1B, a mixture-of-experts model) writes PyTorch code for new **gates**
(routers). Each gate replaces the LLM's own routers in layers 16–23, and is scored by how good the
**CV models** (CIFAR-10 image classifiers the LLM writes as code) then are. Gates and scores are
stored in the LEMUR database (nn-dataset), and the LLM is fine-tuned on (worse gate → better gate)
pairs pulled from LEMUR so it learns to design better gates for itself. It is the same loop nn-gpt
already runs for CV models (Tune.py / NNGenPrompt / NNEval / LEMUR), applied to the LLM's own
architecture.

**State:**
- The system is built and smoke-tested.
- A 50-gate **bank** was running on the user's workstation (36/50 done at 16:30, ETA ~19:20). A
  `logs/gatex/HOLD` file makes the chain stop after the bank: the GPU had to be handed to someone else.
- The work continues on the **SLURM cluster `julia2`** (partitions; jobs request GPUs such as
  2× L40S, 48 GB each) (§9). Code goes over via a git commit + clone. Data (LEMUR DB, model,
  outputs) has to be copied (it is gitignored).
- **Next:** the noise runs, 5 outer loops, then the final exam (§8).

---

## 1. The user and how to work with them

- Wants **plain, human language**, not LLM jargon. Short answers, tables are fine.
- **Always name which loop and which network** a statement is about (LLM / gate / CV model; inner /
  outer loop). "The router scored 12 of 40" confused them. Say instead: "with gate 02 installed, 12 of
  the 40 CV models the LLM wrote trained successfully".
- Hard directives:
  1. **QLoRA 4-bit, plain LoRA, never DoRA.** DoRA on LFM2's conv `in_proj` gives NaN logits.
  2. Only **successful** results go into nn-dataset/LEMUR and into tuning. Bad results get the same
     fate nn-gpt/nn-dataset give them: discarded, via nn-dataset's `good()` rule (> 1.2 × chance).
  3. **Speed is irrelevant**; fidelity and data volume matter ("we are dealing with big data").
- Develop separately but **reuse pipeline functionality** (NNGenPrompt, Tune/LoRA, NNEval, nn-dataset
  save/`good()`), or copy its code verbatim, because this will be merged into nn-gpt. **No local-folder
  example data**: training examples come from LEMUR.
- **Discuss design choices before changing code**; the user likes being asked. Use small runs before
  big ones. Make long runs crash-resilient. Report null results and mistakes honestly; correct earlier
  claims when new evidence changes them.
- Don't commit or push unless asked. Stop only your own processes. Treat the user's email as private.
- The user may message mid-run; GPU jobs run detached (`setsid nohup`) and survive the chat.

---

## 2. Glossary

| term | meaning |
|---|---|
| **LLM** | LFM2.5-8B-A1B + the NN-generation adapter merged in bf16 (`out/lfm25_nn_gate_merged_bf16`), loaded **4-bit NF4** |
| **gate** | a router module replacing the LLM's routers in layers 16–23. Python code following the LEMUR contract: `class Net(nn.Module)` with `__init__(model_dim, num_experts)`, `self.base = nn.Linear(model_dim, num_experts, bias=False)` (gets the native weights), `forward`, `train_setup`, `learn`, `supported_hyperparameters()`. It must reproduce `self.base(x)` exactly at init (extra branches zero-initialized) and must add trainable capacity beyond `base` |
| **CV model** | an image classifier the LLM writes; trained **1 epoch on CIFAR-10**, fixed hp: batch 64, lr 0.01, momentum 0.9, dropout 0.2, transform `norm_32_flip` |
| **inner loop** | score one gate: install it (LLM frozen), train only the gate (150 steps, lr 1e-4, on the frozen q1 pair snapshot), the LLM writes **30 CV models** from 30 pinned held-out prompts, train each, **score = yield** = mean CV accuracy with failures counted as 0 |
| **outer loop** | the LLM designs gate code → inner loop scores it → saved to LEMUR → after each cycle the LLM is fine-tuned (LoRA) on gate pairs from LEMUR → designs again |
| **bank** | the 50 hand-designed catalog gates (`moe_cycle/gate_catalog.py`), each scored once; **bootstrap data only** |
| **baseline gate** | the original router architecture (only `self.base`) as a measurable gate (`gate_persist.BASELINE_GATE_SOURCE`) |
| **conditions** | everything a gate's score depends on (model, quantization, scorer, layers, gate training, number of CV models, prompt file, sampling, CV training, score rule). Stored with each score. Scores pair only under equal conditions |
| **scorer** | the LLM that writes the CV models used to score a gate |
| **persisted gate** | the gate the LLM keeps (promotion with confirmation), §4.5 |

---

## 3. What exists (code map)

All in the nn-gpt repo. New files are marked ★.

| file | role |
|---|---|
| ★ `moe_cycle/gate_lemur.py` | gates in LEMUR: `measurement_conditions` (the conditions dict; **seeds excluded**), `conditions_header` (comment block at the top of stored gate code; stripped from prompts), 4 pairing fingerprints, `save_scored_gate` (nn-dataset `save_nn` behind `good()`; stable LEMUR name per architecture), `lemur_gate_rows`/`lemur_gate_pairs` (NNGenPrompt's query `_build_sql_conf` + `lemur.data`, then condition filter), `lemur_best_gate`, `scoring_context` (disables the designer adapter while scoring), args |
| ★ `moe_cycle/gate_persist.py` | `--gate-persist none\|design\|stack`, promotion with confirmation, `--gate-seed-list` (`baseline` / catalog index / name), resume counts, `outer_progress.json`, baseline gate source |
| `moe_cycle/search.py` | outer loop `_run_outer_search` (resume, seeds, cycle boundaries: promotion → SFT → scorer check), `_run_candidate_once` (seed / baseline / confirm / rematch / proposal), `_measure_candidate`, `_propose_gate` (reference from LEMUR or the persisted gate) |
| `moe_cycle/phase_b.py` | designer LoRA. QLoRA path: after `prepare_model_for_kbit_training`, non-LoRA params go back to bf16 (else the NF4 experts crash: "expected scalar type BFloat16 but found Float"). `strip_training_wrappers`, `ScorerChangedError`, `load_proposer_adapter` (load, never merge, on 4-bit), `train_proposer`, `llm_version` |
| `moe_cycle/phase_b_runner.py` | an SFT batch: pairs from LEMUR or the store; runs under the persisted gate in persist modes, native routers for author=native; `_after_sft_checks` |
| `moe_cycle/candidates.py` | gate preparation (catalog / confirm / rematch / LLM), `_install_and_verify` (step-zero equivalence, carry-forward parent check) |
| `moe_cycle/gate_source.py` | gate validator (`require_new_capacity=False` only for the baseline) |
| `moe_cycle/records.py` | gate record (+ scorer, cycle, confirm, seeds) and the LEMUR save on finalize |
| `moe_cycle/gate_store.py` | local store, `summarize_epoch_metrics` (yield via `NNGPT_GATE_SCORE=yield`), `protocol_metadata`, reuse cache |
| `moe_cycle/setup.py` | model load, designer wrap, `base_version`, persist arg mapping |
| ★ `moe_cycle/lemur_pairs.py`, ★ `lemur_writer.py`, ★ `experience.py` | q1 CV-model loop: confirmed successful (reference → generated) CV pairs saved via nn-dataset `check_nn`; gate training reads them back from LEMUR |
| `moe_cycle/experiment.py` | single-arm runner (q1, exams): `--gate-spec file:… --gate-weights …`, ★`--lora-weights` |
| ★ `moe_experiments/gatex.py` | the queue + report. Stages: p1, q0, q1, q2, **q3s/q3** (smoke/real gate program), v1, **x3s/x3** (final exam). `--plan`, `--report`, `--stages`, `--only` |
| `moe_experiments/analyze.py` | paired stats (bootstrap CI, sign-flip p), paired **by slot id** |
| ★ `moe_experiments/GATE_LOOP_DESIGN.md` | design and decisions |
| ★ `moe_experiments/q3_scripts/` | `resume_q3.sh` (sequential, one GPU), `slurm_step.sbatch` (SLURM template, one gatex per GPU), `make_smoke_root.sh`, `verify_q3s_full.py`, `check_conditions.py` (all path-portable) |
| `moe_experiments/dispatch.py` | `experiment_env()`; `select_gpu` (`GATEX_GPU` picks from the job's GPUs) |
| ★ `moe_experiments/merge_adapter_bf16.py` | builds the merged bf16 model (base + NN adapter) |
| ★ `ab/gpt/conf/prompt/train/Gate_improve.json` | prompt-config entry driving the LEMUR gate-pair query (task `moe-gate`, prefix `gate-`, `num_joint_nns` 2, improve) |
| tests | ★`test/test_gate_lemur.py` (11), ★`test/test_gate_persist.py` (9), ★`test/test_lemur_pairs.py`, `test/test_experience.py`, `test/test_moe_experiment.py`. **Known pre-existing failures (not bugs on the paths used):** 6 in `test_gate_outer_loop.py` (fixtures lack `train_setup`), 2 in `test_phase_b_collator_compat.py` (CPU test model vs CUDA tensors) |

Run the suite:
`.venv/bin/python -m pytest -q test/test_gate_persist.py test/test_gate_lemur.py test/test_lemur_pairs.py test/test_experience.py test/test_moe_experiment.py test/test_gate_store_layout.py test/test_outer_compounding.py`
(all pass; add `test/test_gate_outer_loop.py test/test_phase_b_collator_compat.py` to see the 8 known failures).

---

## 4. Design decisions (agreed with the user; reasons in GATE_LOOP_DESIGN.md)

1. **Data in LEMUR** (task `moe-gate`):
   - each gate = an nn row (code with the conditions header) plus stat rows (scores);
   - `epoch` = CV training epochs; prm = fingerprints, seeds, yield, mean-of-valid, success rate, kind,
     proposer/scorer versions, versions of the libraries, per-epoch stats.
   - Save rule = nn-dataset `good()`: yield > 0.12 on CIFAR-10. The user wants my **opinion on whether
     1.2× is too strict** once the bank is in. Gates below it are informative "bad" examples for pairs
     but get discarded.
2. **Seeds are repeats, not conditions** (mirrors nn-dataset, which stores no seed and keeps many runs
   per CV model). The same gate under the same conditions is one LEMUR network with many stat rows.
3. **Designer adapter while scoring:**
   - `--gate-scoring-adapters off` (default): the scorer is always the frozen base LLM, so all scores
     stay comparable. After every SFT batch the scorer must reproduce its setup output exactly, or the
     run stops.
   - `frozen` (the user's variant, kept for experiments): the adapter stays on while scoring, the
     reference output is re-taken, and pairs ignore the scorer.
4. **Pairs** come from LEMUR via NNGenPrompt's query; formatting via `gate_prompt.gate_sft_examples`
   (identical to proposal prompts). LEMUR's join can only match task/dataset/metric/epoch, so the other
   conditions are matched by a post-filter on prm fingerprints. Upstream TODO: let `JoinConf` match prm
   values.
5. **Gate persistence** (the user calls this essential for "self-architectural" improvement):
   - point 1: the LLM uses the persisted gate for its CV work;
   - point 2: the LLM designs (and is fine-tuned) with it installed;
   - point 3: new gates inherit its trained weights (stacking).
   - `design` = 1+2, `stack` = 1+2+3.
   - **Promotion with confirmation:** after each cycle, the cycle's best gate is re-measured
     `--gate-confirm-repeats` (2) times with new seeds; it is promoted only if its mean is strictly
     higher than the persisted gate's mean. The initial persisted gate is the baseline gate, measured
     1 + repeats times.
   - Exported to `<run>/persisted_gate/`.
   - Under `stack`, pairs ignore the start gate (`router.init`).
6. Agreed sizes: **30 CV models per gate**, **18 gate designs per outer cycle** (user said 15–20),
   3 cycles per loop.
7. The user's vision: scale to **thousands (50k) of gates**. Noise is acceptable at scale. Hand-designed
   gates are just a data bootstrap.

---

## 5. Bugs found and fixed (do not reintroduce)

| bug | symptom | fix |
|---|---|---|
| `--adapter` + `--load-in-4bit` merges LoRA into NF4 weights (lossy) | the LLM answers in prose, 0/8 valid | merge in bf16 first (`merge_adapter_bf16.py`), load the merged model with no `--adapter` |
| `prepare_model_for_kbit_training` upcasts bf16 params to fp32 | experts' bmm "expected BFloat16 but found Float" | restore non-LoRA params to their load dtype (`phase_b`) |
| **Trainer/Accelerate leaves an autocast `forward` wrapper on the PeftModel after SFT** | adapter-disabled LLM differs by 3.28 logits; every gate after SFT fails step-zero; scoring silently changes | `strip_training_wrappers` + `_after_sft_checks` after every SFT batch. **Earlier evidence ("q2: SFT raised valid CV models 18→32") is confounded by this** |
| baseline gate = prompt example without `train_setup`/`learn` | baseline rejected | contract-compliant `BASELINE_GATE_SOURCE` |
| analysis paired on `source_nn`, which is "?" for unparseable outputs | failures dropped from contrasts | pair by slot id (`analyze._prompt_key`) |
| gate score = mean of *valid* CV models | ranked gates with fewer valid models higher | yield |
| writer "duplicate" dropped a second confirmed pair | lost tuning data | point at the existing LEMUR row |
| relative script path, smoke cwd | smoke arm "can't open file" | absolute paths in gatex commands |

---

## 6. Results so far

**q1 (CV loop, 3 rounds, 40 held-out prompts):** new distinct valid CV models, rounds 1–3 pooled:

| arm | new valid CV models |
|---|---|
| frozen | 33 |
| native router tuned on own successful CV pairs | **47** |
| catalog-02 router | 33 |
| QLoRA | 27 |

QLoRA's 33/40 in round 3 were mostly copies of its training CV models. Confirmed successful CV
models saved to LEMUR: 65 `gx-*` rows (q0: 2; q1 native: 30, cat02: 14, qlora: 19).

**q2 (gate search before the redesign, stopped):**
- untuned LLM: 0/10 valid gate designs (hallucinated APIs, syntax errors);
- with 1–2 training pairs the LLM re-emits the same gate.

**q3 bank (real, 37/50 at 16:40):** yield min 0.081, median 0.267, max 0.587. Valid CV models per gate
run from **4/30 to 30/30**; the mean accuracy of valid CV models only spans 55–64% (1 epoch); the best
CV model per gate is 65–70%. **The gate mainly decides whether the LLM's CV code works, not how good a
working network is.**

| best | yield | worst | yield |
|---|---|---|---|
| 22-four-branch-sum (30/30) | 0.587 | 35-fourier-features | 0.081 |
| 12-swiglu | 0.546 | 07-conv1d-kernel3 | 0.084 |
| 03-geglu | 0.513 | 05-multiplicative-modulation | 0.084 |
| 30-bilinear-glu | 0.505 | 11-bottleneck-half-silu | 0.099 |

Gated (GLU-family) and multi-branch-sum gates lead; conv1d and narrow-bottleneck gates trail. 5 gates
fell below the 0.12 floor (not saved). Full table: `python moe_experiments/gatex.py --report` →
`out/gatex/report.md`, section "q3 — gates".

**Smoke (8 CV models/score):**
- the same gate's score varied 0.08–0.27 across seeds, so noise is large at small N;
- promotion with confirmation blocked a lucky single score (0.233 → mean 0.168 < incumbent 0.177);
- the LLM, after a tiny SFT, wrote runnable gate code but forgot to zero-initialize new branches
  (correctly rejected by the step-zero / parent check).

---

## 7. State at handoff

- `logs/gatex/chain_q3full.sh` was running the real program. The **HOLD** file stops it after the bank.
  The bank writes to `out/gatex/q3/bank/` and to LEMUR (`db/ab.nn.db`, task `moe-gate`).
- Bank conditions fingerprint (must be reproduced on the cluster, §9.4):
  `gate_conditions_fingerprint = ba5b528fa56d941864d175544cd47e5eb0ffe8341719ecaee241ef1fbd11854b`.
- Smoke results: `out/gatex/q3s/`, `out/gatex/x3s/` (smoke DB copy was at
  `/tmp/claude-1002/.../gsmoke`, disposable).
- Logs: `logs/gatex/` (`dispatch_q3full.log`, `q3/bank.log`, …). Report: `out/gatex/report.md`.
- Backups of LEMUR: `db/ab.nn.db.backup-pre-gatex-qlora-20261212`,
  `db/ab.nn.db.backup-pre-gate-smoke-delete-20261214`.

---

## 8. Experiments still to run (approved plan)

| # | question | arms (gatex) | decision rule |
|---|---|---|---|
| E0 | does gate design matter? | `q3/bank` (done or finishing) | spread vs E1 noise |
| E1 | how noisy is one inner-loop score? | `q3/noise_r0..2`: baseline + 5 bank gates picked lowest→highest (picked at start from the bank), seeds 42/5234, 1042/6234, 2042/7234 | noise level; offline: how often a single score promotes the wrong gate |
| E2 | does the LLM learn to design better gates? | `q3/loop_nosft` (L0, no fine-tuning) vs `q3/loop_off` (L1) | valid-design rate, scores vs bank (mean, best, > bank median), cycle-to-cycle trend |
| E3 | designer adapter off vs frozen while scoring | `q3/loop_frozen` (L2) vs L1 | final exam (neutral judge) |
| E4 | persistence | `q3/loop_persist` (L3 = design), `q3/loop_stack` (L4 = stack) vs L1 | improvement per cycle + final exam |
| E5 | which LLM is best | `x3/*`: original LLM, baseline retrained, best bank gate, best gate of L0/L1/L2, persisted gates of L3/L4, q1 tuned router — **48 never-used V prompts × 3 seed sets, novelty-aware** | the answer |

- Each loop: 54 designs (3 cycles × 18), SFT at start and between cycles, trains only on
  bank + noise + its own gates (`--gate-lemur-sources`). So **run the noise runs before the loops**,
  and the loops can run in parallel.
- Offline from E0/E1:
  - does a gate's inner-loop training loss predict its score (cheap screening proxy)?
  - yield vs mean-of-valid vs novelty-aware yield;
  - the 1.2× floor.
- Later: E6 data volume (fine-tune the designer on 10/25/50 bank gates); E7 replicate L0/L1 with
  another seed (one loop = one trajectory).
- Single-GPU durations (workstation): noise ~5 h, each loop ~6 h (more if more designs are valid),
  exam ~10 h.
- Run with: `moe_experiments/q3_scripts/resume_q3.sh` (sequential, single GPU). Pause:
  `touch logs/gatex/HOLD`.

---

## 9. Moving to the SLURM cluster `julia2`

Facts given by the user: SLURM, several partitions, many GPUs; e.g. a job can request 2× L40S.
The supervisor has a Docker image for nn-gpt. Development happens on the user's GitHub branch:
commit here, clone there.

**Ask the user first** (unknown at handoff): partition name(s) and GPU `gres` string
(`sinfo -o "%P %G %l"`), wall-time limit per job, account/QOS, storage paths and quotas (home / work
/ scratch; ~25 GB of data plus several GB of outputs per run), the shared filesystem type, whether
compute nodes have internet (assume not), the NVIDIA driver version (`nvidia-smi` on a compute node),
and how the Docker image is used (Apptainer/Singularity? modules?).

### 9.1 Code: commit and clone (ask the user before committing or pushing)

- `git status` on the workstation showed two kinds of changes:
  - **the user's own staged work**: renames `random_nn/* → ab/gpt/brute/random_nn/*`, delete
    `generate_random_nn.py`, untracked `ab/gpt/brute/randnn/`,
    `ab/gpt/brute/random_nn/{contract.py,operations/,rules.py}`. Don't disturb it; ask whether it goes
    into the same commit.
  - **this work, unstaged and untracked**: `moe_cycle/*` (M + new files), `moe_experiments/*`
    (incl. `q3_scripts/`, this file), `test/*`, `ab/gpt/conf/prompt/train/Gate_improve.json`.
- `logs/`, `out/`, `db/`, `gate_archive/` are gitignored. Portable run scripts live in
  `moe_experiments/q3_scripts/`, not `logs/`.
- On julia2: `git clone -b feature/moe-gate-experiment https://github.com/atincuzun/nn-gpt.git`
  (on a filesystem with enough quota).

### 9.2 Data to copy (not in git)

Copy with `rsync -avP` from the workstation.

| what | size | needed for |
|---|---|---|
| `db/ab.nn.db` (into `nn-gpt/db/`) | 1.3 GB | the 65 `gx-*` CV models (q1 gate-training data) and the bank's `moe-gate` rows. **Copy after the bank finished** |
| `out/lfm25_nn_gate_merged_bf16/` | 16 GB | the LLM. **Copy verbatim**: its `MERGED_FROM.txt` and `model.safetensors.index.json` hashes are in the conditions |
| `out/gatex/seed_prompts_*.json` | small | prompt sets (name + sha1 are in the conditions) |
| `out/gatex/q2/pairs_snapshot_q1.jsonl` | small | gate-training data (sha1 in the conditions) |
| `out/gatex/q3/` (at least `bank/`) | ~4 GB | bank gate weights (exam contenders, noise picks), resume state |
| `out/gatex/q1/` | ~1 GB | q1 final router/LoRA weights (exam contender `q1_native_loop`), q1 pairs (novelty check) |
| `../overlays/transformers-5.17/` (sibling of nn-gpt) | 145 MB | **required at runtime**: transformers 5.17, peft 0.22, accelerate 1.16, tokenizers 0.23, huggingface_hub 1.33 (LFM2-MoE only exists in transformers 5.x). First on PYTHONPATH; `dispatch._overlay()` finds it via `MOEX_OVERLAY` |
| `gate_archive/` | 4.6 GB | optional (q2 history) |
| `out/lfm25_nn_gate_adapter/` | 128 MB | optional (rebuilding the merged model changes `MERGED_FROM.txt` → conditions!) |

### 9.3 Environment

- Workstation: Python 3.12 venv `nn-gpt/.venv`, torch 2.9.1+cu130 (CUDA 13.0, needs a recent driver),
  nn-dataset 2.2.11, trl 0.12.2, bitsandbytes 0.50.0. Base transformers 4.46.1 / peft 0.20 are
  shadowed by the overlay. If julia2's driver is older than CUDA 13 needs, build the venv with
  cu128 wheels (`TORCH_INDEX=cu128` in the parent `setup.sh`), and note it: different torch/CUDA
  builds can shift scores slightly (see 9.6).
- The Docker image can run as Apptainer (`apptainer pull docker://…`, then
  `apptainer exec --nv … python …`). It must contain or allow the overlay, nn-dataset 2.2.11 (or a
  compatible API: `ab.nn.api.data(sql=JoinConf…)`, `ab.nn.util.db.Write.save_nn`,
  `ab.nn.util.Util.good/uuid4`, `ab.nn.loader.<dataset>.MINIMUM_ACCURACY`), trl 0.12, bitsandbytes
  with NF4 on the L40S.
- Compute nodes are probably offline; everything runs with `HF_HUB_OFFLINE=1` and local paths.
- nn-dataset finds its database from the **current directory** (first ancestor with `ab/` and
  `README.md`), so jobs run from the nn-gpt root.
- `experiment_env()` (dispatch.py) sets `PYTHONPATH=<overlay>:<repo>`, the offline flags,
  `NNGPT_EVAL_SAVE_TO_DB=0`, pinned seeds. **GPU:** `GATEX_GPU=i` picks the i-th GPU of the job's
  allocation (from the inherited `CUDA_VISIBLE_DEVICES`), never one belonging to another job.
  `GATEX_SKIP_GPU_WAIT=1` skips the free-memory wait (the allocation reserves the GPU).

### 9.4 Keep the conditions identical, or the bank won't pair

- Each stored gate's conditions include **`base_model.path`** (absolute path string of the merged model)
  and **`scoring_llm.version`** (a hash of the same string).
- On julia2, set `GATEX_MERGED_MODEL` to **exactly** `/home/atincuzun/dev_nngpt/nn-gpt/out/lfm25_nn_gate_merged_bf16`
  and make that path exist, e.g. a symlink to the copied model. gatex passes the string unresolved.
  If `/home/atincuzun` cannot be created there, use the alternative below.
- Run `python moe_experiments/q3_scripts/check_conditions.py` (no GPU). It must print `MATCH`; otherwise
  it prints which condition differs. The SLURM template runs it and refuses to start on a mismatch.
- Alternative (cleaner long-term; discuss with the user): make the conditions path-free (content hashes
  only) and migrate the stored rows (header + prm fingerprints + nn name, since the code changes), or
  re-run the bank on julia2 under new conditions (~2–3 h with several GPUs).

### 9.5 SLURM jobs

- Template: `moe_experiments/q3_scripts/slurm_step.sbatch` (fill partition, gres, time, environment).
  It runs one gatex process per allocated GPU (`ARMS_GPU0`, `ARMS_GPU1`, …).
- Example with 2 L40S:
  `sbatch --export=ALL,STAGE=q3,ARMS_GPU0="q3/noise_r0 q3/noise_r1",ARMS_GPU1="q3/noise_r2" moe_experiments/q3_scripts/slurm_step.sbatch`.
- **Time limits:** finished arms are skipped and an interrupted arm resumes from its gate store
  (finished gates, cycles and SFT batches). A job killed at its limit is continued by submitting it
  again, or by chaining `sbatch --dependency=afterany:<jobid>`. A gate in progress at the kill is
  redone.
- **Order:**
  1. noise arms (3, in parallel);
  2. **then** the 5 loops in parallel, e.g. three 2-GPU jobs (they must start after the noise rows
     exist, so all see the same data);
  3. then the exam (`--stages x3`): contenders are picked when the exam starts; spread them over
     GPUs with `--only x3/<name>`.
- Approximate times per arm on one GPU: noise ~1.5 h, loop ~6–10 h, exam contender ~1.2 h.
- **Concurrent LEMUR writes:** nn-dataset's `_serialized_db_write` (an `fcntl.flock` on
  `db/ab.nn.db.lock`) covers `code_to_db`, but `save_nn`'s `save_stat` runs outside it. Parallel arms
  can therefore hit SQLite "database is locked", and file locks need filesystem support.
  - `save_scored_gate` catches the error: the gate record keeps the score, with
    `"lemur": {"status": "error"}`, but the LEMUR row is missing.
  - After every parallel phase: `grep -l '"status": "error"' out/gatex/q3/*/gate_store/*/record.json`.
    Replay those saves (records hold everything needed), or keep all writing arms of a phase in
    **one** job on one node, or give each job a DB copy and merge the `moe-gate` rows afterwards.
- L40S has 48 GB. Keep the same generation batch (15) and settings as the bank, so only the hardware
  differs.

### 9.6 Hardware check (free, with E1)

The bank was scored on an RTX 4090 (CUDA 13.0); julia2 runs L40S. The GPU type is **not** in the
conditions fingerprint (it is in prm `gate_versions.gpu` since 2026-12-14; the 4090 bank rows lack
it). `q3/noise_r0` re-scores 5 bank gates with the **same seeds** as the bank, so comparing its scores
with the bank's shows whether julia2 measures the same:
- equal within noise (judge against the noise_r1/r2 spread): mixing is fine;
- systematically different: treat the hardware as a condition and re-run the bank on julia2 before the
  loops. Discuss with the user.

### 9.7 Smoke on julia2 first

1. `export GATEX_SMOKE_ROOT=<scratch>/gsmoke`, then `moe_experiments/q3_scripts/make_smoke_root.sh`
   (DB copy).
2. Move `out/gatex/q3s` and `out/gatex/x3s` away, then run `gatex.py --stages q3s` and `--stages x3s`
   in a short job.
3. Run `GATEX_REAL_ROWS_EXPECTED=1 python moe_experiments/q3_scripts/verify_q3s_full.py`. The flag is
   needed because the real LEMUR now has bank rows.
4. Only then run the real steps.

---

## 10. Open questions for the user

- The 1.2× floor: keep it (mirrors nn-dataset), or lower it for gates? Gates below it are useful "bad"
  examples. Give an opinion with the bank distribution (5/37 below at 16:40).
- Novelty-aware gate score: should a gate get credit when the LLM writes copies of known CV models?
  QLoRA "won" q1 by copying.
- Path-free conditions + migration vs. same-path trick (§9.4).
- Hardware: if julia2 (L40S) scores differ from the workstation (RTX 4090) bank, re-run the bank there (§9.6)?
- Frozen-mode deliverable: in the exam, should L2's gate be tested with its designer adapter on? Right
  now all contenders run adapter-off.
- After E1: is 30 CV models per gate enough, or more per gate, or repeats?

## 11. TODO list for the next session

1. Confirm the bank finished (50 records in `out/gatex/q3/bank/gate_store`; `[CHAIN] … HOLD file present
   before noise` in `logs/gatex/dispatch_q3full.log`); rebuild the report; send the user the full bank
   table and the floor opinion.
2. With the user: answer the julia2 questions at the top of §9, commit + push (§9.1), copy data
   (§9.2), set up the environment (§9.3), check the conditions fingerprint (§9.4).
3. Fill in the SLURM template (§9.5); smoke on julia2 (§9.7).
4. Run E1 → E2–E4 loops → E5 exam. Report each in plain language, with paired stats from the report.
5. Keep `GATE_LOOP_DESIGN.md` and this file current.

---

## 12. Update 2026-12-14 evening: moved to julia2, inner loop on LEMUR draws, parallel arms

Decided with the user in the julia2 session (supersedes the matching parts above):

- **Start over on julia2**: workstation data is not copied. Repo at `/home/s497179/dev_nngpt/nn-gpt`
  (venv `.venv`, exact workstation pins; overlay `../overlays/transformers-5.17`), fresh LEMUR DB
  (nn-dataset initializes it), CIFAR-10 in `nn-gpt/data` (gitignored; the smoke root links to it).
- **LLM = plain base** `LiquidAI/LFM2.5-8B-A1B` (snapshot b01e354, HF cache), **no NN-generation adapter**
  (the user's choice). Pass its directory as `GATEX_MERGED_MODEL`. The plain base writes CV code that
  misses nn-dataset's contract at first (smoke: 0/8 valid with 6 gate-training steps); whether inner-loop
  gate training fixes that is experiment `router_s{0,150,600}`.
- **Inner loop mirrors nn-gpt (no fixed prompts, no pre-saved files)**:
  - gate-training data = NNGenPrompt corpus from LEMUR (`--train-prompt-config NN_gen.json`, the default);
    the `--lemur-pairs` snapshot is removed from `_q3_scoring`;
  - CV-model prompts = nn-gpt's own `Seed.pin_generation_seeds`: one random LEMUR draw per run (per arm,
    `NNGPT_SEED_SHUFFLE` derived from the arm name), kept within the run and on resume, written to
    `out/gatex/<stage>/<arm>/generation_seeds.json`; `NNGPT_SEED_FILE_EXTERNAL=0` for q3 arms;
  - conditions: `cv_assessment.prompt_set` = `{"selection": "lemur-random-per-run"}` for such draws (a
    sample, like seeds), so gates of different runs still pair. Old fingerprints no longer match.
- **Score stays yield** (failed CV models count 0); mean-of-valid is stored beside it. The report's noise
  section prints a "separation" ratio for both, to decide empirically. The outer-loop prompt now says
  "mean CV accuracy (failed CV models counted as 0)".
- **Parallel arms**: `gatex --gpus 0,1` (or `GATEX_GPUS`) runs one arm per GPU at a time from a queue; each
  arm is a full inner loop on one GPU, identical to a single-GPU run. DDP/FSDP were not used: the 4-bit LLM
  fits one L40S (~5 GB allocated), gate measurements are independent, and splitting one measurement would
  change the numerics and need a rank-aware outer loop. Throughput check: stage `q3b`
  (bench_1gpu vs bench_a + bench_b).
- **q3 plan now**: `router_s{0,150,600}_r{0,1,2}` (original router, gate-training steps), the bank in two
  shards `bank_a`/`bank_b` (readers treat "bank" as both), noise `noise_r0..r4` (5 repeats, picks from the
  bank), **40 CV models per gate** (generation batch 20), loops
  `loop_{nosft,off,frozen,persist,stack,full}_s{1,2}` (L5 `loop_full` = frozen adapter + stack; every loop
  twice, seeds 42/5234 and 5042/10234). A loop's own LEMUR source is matched as `q3/<run>|`, so `_s1`
  never matches `_s12`.
- **SLURM**: `moe_experiments/q3_scripts/slurm_step.sbatch` is filled in for julia2 (gpu_computervision,
  `--gres=gpu:2`; use gpu_computervision_long for the loops) and runs `gatex --gpus` over the job's GPUs.
- **Pending for the exam (x3)**: exclude every prompt the q3 runs drew; add the "LLM + standard nn-gpt
  LoRA" contender; 2x2 attribution {original router, best self-designed gate} x {designer LoRA off, on}.
