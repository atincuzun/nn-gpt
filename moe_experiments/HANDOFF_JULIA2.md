# Handoff: MoE gate self-improvement study on julia2 (state of 15 Dec 2026, 22:20 CET)

This continues `moe_experiments/HANDOFF.md` (sections 1–12). It records what was run on julia2 between 14 and 15 Dec 2026, the data it produced, the exact commands, and what is pending.

## 1. What the study tests

- **LLM:** LFM2.5-8B-A1B (MoE; 32 experts, top 4 per token) with the NN-generation adapter merged in bf16, then loaded in 4-bit.
- **Inner loop: measure one gate.**
  - Replace the routers of layers 16–23 with a gate.
  - Freeze the LLM and train only the gate.
  - Let the LLM write N CV models (CIFAR-10, 1 training epoch each).
  - Score = mean CV accuracy, with failed CV models counted as 0.
  - The gate is saved to LEMUR (task `moe-gate`, name prefix `gate-`) like a CV model.
- **Outer loop: improve the gate designer.** LoRA-train the LLM on (lower-score gate → higher-score gate) pairs from LEMUR, so it designs better gates. Repeat.
- **The original router** (`modeling_lfm2_moe.py:179–203` in the transformers overlay):
  - one linear map 2048 → 32, no bias;
  - sigmoid;
  - a fixed per-expert offset, used only to choose the top 4;
  - the 4 weights rescaled to sum to 1.

  Every new gate starts as an exact copy of it. Before training, a logits check confirms the copy is exact.
- **The 50 hand-written gates** (`moe_cycle/gate_catalog.py`) only start the database.
- **Standing user instruction:** mirror nn-gpt / nn-dataset exactly. That covers LEMUR draws, prompts, duplicate checks, learning from all of LEMUR, and `nn_prefixes`.

## 2. Environment

| what | where |
|---|---|
| repo | `/home/s497179/dev_nngpt/nn-gpt`, branch `feature/moe-gate-experiment` |
| Python env | `.venv` (Python 3.12, torch 2.9.1+cu130, workstation pins installed with `uv --no-deps`); uv at `../tools/uv` |
| transformers overlay | `/home/s497179/dev_nngpt/overlays/transformers-5.17` (must be first on `PYTHONPATH`) |
| LLM | `out/lfm25_nn_gate_merged_bf16` (base + 128 MB adapter, bf16 merge; SHA-256 identical to the workstation's). Base snapshot: HF cache `LiquidAI/LFM2.5-8B-A1B` b01e354a56ff3d155b36e50557817761e9db50c0 |
| LEMUR database | `db/ab.nn.db` in the repo (1.3 GB). nn-dataset finds it from the working directory (first ancestor with `ab/` and `README.md`) |
| test database copy | `/home/s497179/dev_nngpt/gsmoke` (`GATEX_SMOKE_ROOT`) |
| experiment outputs | `out/gatex/<stage>/<run>/`. Large stages are symlinks to `/data/42-julia-hpc-ai-cv-students/s497179/dev_nngpt/out/gatex/<stage>` (q4t, q5, q5s; most q3 runs) |
| logs | `logs/gatex/<stage>/<run>.log`; SLURM output `logs/gatex/slurm-<jobid>.out`. `logs/gatex/q5` and `q5s` link to /data |
| report | `out/gatex/report.md` (rebuilt by `gatex.py --report`) |
| helper scripts | `/home/s497179/dev_nngpt/scripts/` (**not in the repo**): `q5_status.py`, `q4t_results.py`, `check_lemur_pool.py`, `exp_status.py`, `lemur_gates.py`, `save_own_cv_models.py`, `count_train_examples.py`, `show_sft_example.py`, `migrate_to_data.py`, `bench_cpu_gpu.py`, `twin_check.py`, `check_mirror.py`, `setup_env.sh`, `download_model.sh` |
| workstation | 10.85.13.57, user `atincuzun`, `/home/atincuzun/dev_nngpt/nn-gpt` (has GitHub credentials; julia2's token is invalid) |

**Cluster rules** (julia2 AGENTS.md; the user insists on them):
- No computation on the login node: 4 cores and 16 GB per user there.
- Never use `du`. Use `getfattr -n ceph.dir.rbytes <dir>`.
- No global `grep`/`find` in `/home` or `/data`; search only your own directories.
- No `sudo`. Build containers in a job, never on the login node.
- Check available memory before running anything.
- Documentation: https://doku.hpc.uni-wuerzburg.de

**SLURM facts:**
- User `s497179`, account `computervision`.
- GPU partitions: `standard` (1 day), `gpu_computervision` (2 days), `gpu_computervision_long` (4 days, needs `--qos=computervision`).
- Request GPUs as `--gres=gpu:2`; `gpu:L40s:2` is rejected.
- Always add `--exclude=jnfat06,jn[001-020],jn[101-120]`. jnfat06 has a GPU with uncorrectable ECC errors; the `jn` nodes are L40, not L40S.
- CPU work: `srun -p cpu_standard ...`. The partition `standard` rejects CPU-only jobs (QOSMinGRES).
- An SSH session to a node lands in the **newest** job on that node. To run in a specific job: `srun --jobid=<id> --overlap ...`.

**Storage:** home quota is 187 GiB (`/usr/local/bin/getquota.sh`), at 156–159 GiB last time checked. `/data/42-julia-hpc-ai-cv-students/s497179` has no quota. The user allowed deleting our own test outputs. If home runs out, they allowed deleting the large database and adapters in home.

**VS Code:** job 6607494 hit its 1-day limit at about 22:05 on 15 Dec. To reconnect, submit a new GPU job and set `HostName` of host `julia-l40s` in `C:\Users\Atinc\.ssh\config` to the job's node (ProxyJump julia2). The old job's script was passed on stdin and is not on disk.

## 3. Commands

```bash
# environment for any command
cd ~/dev_nngpt/nn-gpt && source .venv/bin/activate
export PYTHONPATH=$HOME/dev_nngpt/overlays/transformers-5.17:$PWD \
       GATEX_MERGED_MODEL=$HOME/dev_nngpt/nn-gpt/out/lfm25_nn_gate_merged_bf16 \
       GATEX_SMOKE_ROOT=$HOME/dev_nngpt/gsmoke HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# a GPU job running one stage's queue (each GPU takes the next ready run; several jobs share the queue)
export STAGE=q4t        # or q5, q5s, ...
sbatch --export=ALL --partition=standard,gpu_computervision,gpu_computervision_long --qos=computervision \
       --time=1-00:00:00 --exclude=jnfat06,jn[001-020],jn[101-120] --job-name=gx-$STAGE-1 \
       moe_experiments/q3_scripts/slurm_step.sbatch
# slurm_step.sbatch: 2 GPUs, 16 CPUs, 160 GB; checks the measurement conditions
# (q3_scripts/check_conditions.py), health-checks each GPU, then runs
#   python moe_experiments/gatex.py --stages $STAGE --claim --retries 0 --gpus <healthy GPUs>
# A run claimed by a job that died is taken over after 15 min (stale .claim);
# a run that failed 3 times gets .failed and is not retried (delete .failed to retry).

# plan / report / progress (CPU work: in cpu_standard, or inside a running job with --overlap)
srun -p cpu_standard -n1 -c2 --mem=8G -t 00:20:00 python moe_experiments/gatex.py --plan --stages q5
srun -p cpu_standard -n1 -c2 --mem=8G -t 00:10:00 python moe_experiments/gatex.py --report
srun -p cpu_standard -n1 -c1 --mem=2G -t 00:05:00 python3 ../scripts/q5_status.py q5s
srun -p cpu_standard -n1 -c1 --mem=2G -t 00:05:00 python3 ../scripts/q4t_results.py
srun --jobid=<running job> --overlap -n1 -c2 --mem=8G --gres=gpu:0 <command>   # alternative

# tests
srun -p cpu_standard -n1 -c4 --mem=16G -t 00:20:00 .venv/bin/python -m pytest -q -p no:cacheprovider \
     test/test_gate_lemur.py test/test_gate_persist.py test/test_gate_store_layout.py test/test_gate_outer_loop.py
# expected: everything passes except 6 tests in test_gate_outer_loop.py (stale, see section 8)
```

**Pushing** (julia2 cannot push to GitHub):
1. On julia2: `git bundle create ../moe.bundle <last pushed commit>..feature/moe-gate-experiment`.
2. Copy the bundle via the Windows machine to the workstation.
3. On the workstation: `git fetch <bundle> feature/moe-gate-experiment` and fast-forward the branch, then `git push origin feature/moe-gate-experiment`.

## 4. Commits

Commits 166ab436b and older are pushed (via the workstation). **d5ee27a8b and e08688fd9 are local on julia2 only.** Push them after the q5s test passes.

| commit | what it changed |
|---|---|
| ee44f13b2 | workstation work: gate loop on LEMUR; random_nn moved to `ab/gpt/brute` |
| 6fa2deea2 | inner loop draws CV-model prompts from LEMUR like nn-gpt (no fixed prompt files); one run per GPU |
| 38858e642 | shared, dependency-aware gatex queue over all GPUs of all jobs (`--claim`) |
| 2d156c45e | workers survive launch errors; SLURM script sets `GATEX_SMOKE_ROOT` |
| f5158633e | release cached GPU memory before CV models are trained (fixed an out-of-memory error) |
| 625b96fae | CV training on the measurement's own GPU (`eval_visible_devices`); save rule applied per CV model: a gate is saved if at least one of its CV models is above 1.2× chance (nn-dataset rule) |
| 73f3fbc8d | `resave_gates.py` reads `gate.py` and selects gates by facts |
| 166ab436b | duplicate checks as in nn-gpt (LEMUR identity + MinHash Jaccard ≥ 0.95); LoRA data from all of LEMUR, filtered only by `nn_prefixes` and equal measurement conditions |
| d5ee27a8b | **today**: random LEMUR draw for gate prompts; the number of CV models no longer separates measurement conditions; adapter reference fix; q5/q5s stages; q4t stage; `NN_gen_own.json` |
| e08688fd9 | comment in `Gate_proposal.json` describes the random draw |

## 5. Data so far

Setting of all q3 measurements, unless stated otherwise:
- 40 CV models per gate, 1 CV epoch on CIFAR-10;
- gate trained 150 steps at learning rate 1e-4 on nn-gpt's `NN_gen.json` prompts;
- LLM in 4-bit;
- score = mean CV accuracy, with failed CV models counted as 0.

### 5.1 Hand-written gates (q3 `bank_g01`–`bank_g50`)
- julia2 scores: 0.030–0.252, median 0.114. Gate 15 was re-measured: 0.145.
- The workstation measured the same gates at a mean of 0.283. Rank correlation julia2 vs workstation: −0.08, so the ranking did not carry over. The other session's comparison of this discrepancy is in the conversation, not in a file.
- LEMUR holds 50 hand-written gate networks (5.6).

### 5.2 Original router, gate-training steps (q3 `router_s{0,150,600}_r{0..2}`)

| training steps | scores (3 repeats) | working CV models of 40 | mean | sd |
|---|---|---|---|---|
| 0 | 0.179, 0.131, 0.112 | 15, 11, 10 | 0.141 | 0.028 |
| 150 | 0.140, 0.129, 0.123 | 12, 12, 11 | 0.131 | 0.007 |
| 600 | 0.096, 0.093, 0.068 | 9, 8, 6 | 0.086 | 0.013 |

Over all 8 measurements at 150 steps (these 3 plus the 5 repeats in 5.3, which were also trained 150 steps) the router scores 0.143, the same as untrained. **600 steps make the router worse; 150 steps leave it unchanged.** New gates start as an exact copy of the router, and at 150 steps of 1e-4 they end below that starting point (5.4). *(Corrected 16 Dec: an earlier version said that training makes the router worse in general.)*

### 5.3 The same gate measured 5 times (q3 `noise_r{0..4}_p{0..5}`; new seeds and new LEMUR prompts each time)

| gate | score per repeat | mean | sd | accuracy of working CV models |
|---|---|---|---|---|
| original router | 0.138, 0.163, 0.198, 0.130, 0.122 | 0.150 | 0.028 | 0.454 |
| 03-geglu | 0.022, 0.019, 0.042, 0.051, 0.076 | 0.042 | 0.021 | 0.430 |
| 08-layernorm-mlp | 0.077, 0.131, 0.104, 0.113, 0.025 | 0.090 | 0.037 | 0.440 |
| 10-additive-mlp-silu | 0.097, 0.123, 0.132, 0.052, 0.024 | 0.086 | 0.041 | 0.437 |
| 36-per-expert-scale | 0.102, 0.056, 0.059, 0.044, 0.083 | 0.069 | 0.021 | 0.446 |
| 50-additive-mlp-softplus | 0.115, 0.098, 0.134, 0.015, 0.091 | 0.091 | 0.041 | 0.459 |

- The spread between gate means divided by the spread within one gate's repeats is 1.04 for the score and 0.27 for the accuracy of working CV models. **One 40-model measurement cannot rank gates.**
- geglu scored 0.252 in its first measurement and has a mean of 0.042 over 5 repeats.

### 5.4 All measurements by group (q3)

| gates | measurements | mean score | share of CV models that work | accuracy of working CV models |
|---|---|---|---|---|
| original router, untrained | 3 | 0.141 | 30 % | 46.8 % |
| original router, 150 steps at 1e-4 | 8 | 0.143 | 32 % | 45.2 % |
| original router, 600 steps at 1e-4 | 3 | 0.086 | 19 % | 44.9 % |
| hand-written, first measurement (GPU-fault runs excluded) | 50 | 0.114 | 26 % | 44.2 % |
| LLM-designed (outer loops) | 99 | 0.083 | 19 % | 44.5 % |

**The gate changes how many CV models work, not how accurate the working ones are** (about 45 % with every gate).

### 5.5 Outer loops L0–L5 (q3 `loop_<cond>_s{1,2}`)

**Settings:**
- 2 runs per condition (seeds 42/5234 and 5042/10234);
- 3 cycles × 18 design attempts, up to 8 generation attempts each;
- LoRA trained once before the first design (`--gate-sft-at-start`) and after each cycle, 30 steps per training.

| condition | meaning | working designs of 108 |
|---|---|---|
| L0 `loop_nosft` | no LoRA training | 0 |
| L1 `loop_off` | LoRA; LoRA off while scoring | 22 |
| L2 `loop_frozen` | LoRA; LoRA on (frozen) while scoring | 28 |
| L3 `loop_persist` | L1 + keeps a gate after it wins re-measurement (1 + 2 measurements) | 23 |
| L4 `loop_stack` | L3 + new gates start from the kept gate's weights | 6 (run 2 stopped by the adapter bug, section 8) |
| L5 `loop_full` | L4 with LoRA on while scoring | 20 |

- **Working designs per cycle, L1–L5 together:** 49, then 21, then 29, out of 180 each.
- **Mean score of LLM-designed gates per cycle:** 0.086 (n=49), 0.091 (n=21), 0.072 (n=29). The overall sd is 0.041. There is no upward trend.
- **Gate keeping:** no gate was ever kept over the original router; 21 designs were re-measured and none was confirmed.
- **Duration:** one q3 measurement took 22–33 min. Loop runs took 254 min (L0) to 715 min for 54 designs.
- The full per-cycle table is in `out/gatex/report.md`.

### 5.6 LEMUR contents (15 Dec)
- **Gates:** 155 gate networks (100 LLM-designed, 50 hand-written, 5 router entries), 234 result rows.
- **Comparable group:** under today's matching (section 6.2), 98 gates share the conditions of base-LLM scoring with the router copied from the original. These are what q5's prompts and LoRA pairs start from.
- **Best LLM-designed gates, single measurement:** gate-llm-a9906e12 0.208 (L2), 049f2ee3 0.197, 6412e1a7 0.189, e30cab90 0.181, 2eb83ce4 0.172.
- **The LLM's own working CV models from q3:** 1,719 networks (2,059 rows), saved as `gx-q3-cv-*` by `../scripts/save_own_cv_models.py`.
  - `NN_gen_own.json` builds 511 gate-training examples from them (mean 2,617 tokens).
  - `NN_gen.json` builds 432 examples (mean 3,213 tokens).

### 5.7 Throughput
- **2 GPUs vs 1:** the same 4 gates took 799 s on 2 GPUs (one run per GPU) and 1,422 s on 1 GPU, a 1.78× speedup. Per-gate times were unchanged (stage q3b).
- **CPU vs GPU:** one CPU node (2× EPYC 9654, job 6607949) runs this workload at about 1/27 of one L40S.

  | step | CPU node is slower by |
  |---|---|
  | prefill | 107× |
  | decode | 8× |
  | gate-training step | 50× |
  | ResNet-18 training | 285× |

## 6. Changes made on 15 Dec (commit d5ee27a8b)

### 6.1 Gate prompts now draw from LEMUR as nn-gpt does
Before, every design prompt showed the single best gate in LEMUR (`lemur_best_gate`), with its score as the goal. That was always geglu at 0.2520.

nn-gpt instead:
- loads all networks, each at its best row (`ab/gpt/util/tune/Tune.py:859`, `lemur.data(only_best_accuracy=True)`);
- shuffles them (`ab/gpt/util/eval/Seed.py:139`: `data.groupby(by="nn").sample(n=1).sample(frac=1)`);
- gives one network per prompt;
- shows its code and accuracy and asks for the maximum, with no target value (`ab/gpt/conf/prompt/test/NN_gen.json`).

Now:
- `moe_cycle/gate_lemur.py` has `lemur_reference_gates` (the same draw, restricted to equal measurement conditions) and `next_reference_gate` (one gate per prompt, a new draw every outer cycle).
- `moe_cycle/search.py` (`_propose_gate`, LEMUR branch) shows that gate and its score, with no numeric goal.
- In L4/L5 (`--gate-persist stack`), the prompt still shows the kept gate, because the new gate inherits its weights.

### 6.2 The number of CV models no longer separates measurement conditions
Rows are matched on their stored full conditions (prm `gate_conditions`), leaving out `cv_assessment.attempts` (`POOLED` and `row_matcher` in `gate_lemur.py`). Gates measured with 40 and with 100 CV models now pair, and they appear in each other's prompts. Without this, a 100-CV run would start with 0 comparable gates.

Checked on the real database: all 234 stored rows reproduce their stored fingerprint from the stored conditions.

### 6.3 Bug fix: reference output with a loaded adapter (`moe_cycle/setup.py`)
**Before:** setup took the reference output with the proposer LoRA switched on, while every measurement scores with it switched off (`--gate-scoring-adapters off`). A fresh LoRA has no effect, so fresh runs were fine. A run that loaded a saved adapter failed every install check, with the same difference for every gate (12.3, 11.9, 9.5), and then the after-training check (ScorerChangedError). That is what stopped `q3/loop_stack_s2`.

**Now:** the reference is taken with the adapter off when scoring is done with it off. Earlier results are unaffected; only the restarted loop_stack_s2 attempts hit this.

### 6.4 `--gate-candidates 0` is allowed with `--gate-outer-search`
A run then does only its start and end steps: the first router measurement, re-measuring a design already in the store, and LoRA training.

### 6.5 Tests
`test/test_gate_lemur.py` has 4 new tests (17 pass): the random draw, one gate per prompt, a new draw per cycle, and 40 vs 100 CV models matching.

### 6.6 Gate hyperparameters as `prm`, as nn-gpt does it (17 Dec)
**Why.**
- In nn-gpt a CV model's training hyperparameters are part of the model:
  - the generation prompt shows `<hp>{prm}</hp>` (`test/NN_gen.json`);
  - the LLM writes its own `<hp>`;
  - the stat row stores them as `prm`;
  - training pairs teach `<hp>{addon_prm}</hp>` (`train/NN_gen.json`);
  - each network is represented by its best stat row (`only_best_accuracy=True`, `Read.py:122`).
- The gate loop instead fixed one learning rate per experiment and made it a measurement condition. So:
  - a gate measured at 1e-4 and the same gate at 1e-5 were never compared;
  - prompts showed no hyperparameters;
  - the L3–L5 keep step judged every new design at lr 1e-4.
- LLM gate 6412 was designed in **both** L3 runs and rejected both times at lr 1e-4: run 1 scored 0.120, re-measured 0.058 and 0.075; run 2 scored 0.189, re-measured 0.010 and 0.100. At lr 1e-5 it scores 0.150 (7 measurements).

**What changed** (default `--gate-hparams llm`; `fixed` restores the behaviour before):

| part | file | change |
|---|---|---|
| rules | `moe_cycle/gate_hparams.py` (new) | `lr` = AdamW learning rate, `momentum` = AdamW first beta (default 0.9); `<hp>` must hold exactly the gate's `supported_hyperparameters()`; lr in (0, 1], momentum in [0, 1) |
| prompt | `gate_prompt.py`, `Gate_proposal.json` (test and train) | reference shown with `<hp>{...}</hp>`; contract asks for `supported_hyperparameters()`; answer = `<hp>` then `<gate>`; fixed mode text unchanged |
| parsing | `gate_source._generate_gate` | reads and validates each answer's `<hp>`; returns them per harvested gate; missing or unusable `<hp>` is retried |
| training | `epochs.py` | AdamW with the gate's own lr and momentum (`gate_optimizer`), logged per epoch |
| re-measurement | `candidates.py` | confirm and rematch reuse the first measurement's hyperparameters; pooled gates keep their answer's |
| LEMUR | `gate_lemur.py` | `prm` stores `lr`, `momentum`; lr removed from the conditions (`POOLED` for older rows); reference draws use each gate's best run, merged over its code; LoRA pairs carry `lower_hparams` / `higher_hparams` |
| LoRA | `gate_prompt.gate_sft_examples`, `phase_b.py` | target `<hp>{higher prm}</hp>` + code |
| q5 | `moe_experiments/gatex.py` | `--gate-hparams llm`; default lr 1e-5 for gates without an LLM answer |

**Checked on the real LEMUR with q5's arguments:**
- 99 gates can be drawn: one row per gate code, its best run.
- All 122 LoRA pairs carry both sides' hyperparameters.
- As in nn-gpt, the best single run represents a gate. For 6412 that is the 0.189 run (lr 1e-4, 40 CV models). Best-run selection rewards lucky measurements; the keep step's re-measurement (L3–L5) is the guard against that.

**Tests:** `test/test_gate_hparams.py` (11 new). 150 pass; the 6 known failures in `test_gate_outer_loop.py` are unchanged.

## 7. Interpretation so far (for the user's paper, arXiv 2601.08517)

The paper (channel widths, CIFAR-100) measured improvement against the LLM's own starting designs:
- best model: 0.250 → 0.311;
- mean of valid models: 0.226 in epochs 0–5 → 0.273 in epochs 16–21, p = 0.0033;
- no repeated measurements;
- 220 candidates, 9.1 % valid.

For gates:
- **What the data shows:**
  - No gate has beaten the original router in a re-measurement.
  - Every replacement, and every bit of router training, lowers the share of working CV models.
- **Explanation given to the user:**
  - Gates are trained with next-token loss on other LEMUR networks' code, not on whether the LLM's own CV models run and score well.
  - Training also moves routing away from what the experts were trained under. New gate designs trained at 1e-4 end below their starting point (an exact router copy); the router itself only gets worse with long training (600 steps, 5.2).
  - So the current inner loop cannot show a better gate, even though a richer gate can represent the router exactly and better routing for this narrow task should exist.
- **The user's position:** better gates must exist, and the goal is gates that are consistently better than the router.
- **Proposed design** (conceptual only; nothing implemented):
  1. Train only the gate's parameters on the outcome that is scored. Options: next-token loss on the LLM's own high-accuracy working CV models (repeated with new samples), preference pairs (working vs failing output for the same prompt), or reinforcement learning with accuracy as the reward.
  2. Penalize the distance from the original routing.
  3. Give gates information the linear router lacks: previous-layer routing, a context summary, position in the code.
  4. Use the original router, trained with the same procedure, as the baseline.
  5. Measure with paired prompts and seeds. Re-measure top candidates until the lower confidence bound of (gate − router) is above 0. Do a final check on unused prompts.
  6. Train the LoRA only on pairs whose difference was confirmed.
- **Decisive first test:** can aligned training make the plain router beat the untrained router?
- **Expected q5 outcome, as told to the user:** later-cycle LLM gates scoring higher than earlier ones is plausible (q5 can detect a shift of about 0.015 in the mean). A gate confirmed above the router is unlikely with the current training.

## 8. Known problems
- **Stale tests:** 6 tests in `test/test_gate_outer_loop.py` fail on the committed code too. Their sample gate lacks `class Net` with `train_setup`, which the generator now requires. Not fixed.
- **Fixed:**
  - out-of-memory before CV training (f5158633e);
  - CV training landing on the other GPU (625b96fae);
  - the loaded-adapter reference (6.3).
- **Not implemented:** the final exam code (unused prompts, a plain nn-gpt LoRA contender, 2×2 attribution) and the import of hand-written gates as regular LEMUR entries.

## 9. Running and pending (22:20, 15 Dec)

### 9.1 q4t, running: are gates bad, or does the gate training hide them?
- 6 gates: original router, hand-written 38 and 09, LLM gates a990/6412/2eb8 (code in `out/gatex/q4t_gates/`).
- 3 training settings:
  - `cur`: as in q3;
  - `lowlr`: learning rate 1e-5;
  - `own`: `--train-prompt-config NN_gen_own.json`, the LLM's own working CV models.
- 2 repeats each, plus the untrained router twice: 38 measurements with 100 CV models, all on one shared CV-prompt draw.
- **Jobs:** 6612885 (jnfat08), 6612886 (jnfat05), 6612887 and 6612888 (jnfat03); 8 GPUs, 1-day limit. Started 21:00–21:30; 0 finished at 22:15. One measurement takes over 1 h.
- **Expected finish:** early morning, 16 Dec.
- **Incident, 22:37–23:05:**
  - The 9 runs of the LLM-designed gates failed at start: `--gate-source` was rejected together with `--gate-outer-search`.
  - gatex took these quick failures for broken GPUs and retired slots. Job 6612886 ended; job 6612888 lost GPU 1.
  - **Fix:** with the outer search, `--gate-source` is now measured as the seed gate, and `--gate-seed-list` accepts a gate file path. q4t uses `--gate-seed-list <file>`.
  - An extra worker runs on GPU 1 of job 6612888 (`logs/gatex/extra-6612888-slot1.out`). Replacement job: 6613068.
- **GPU memory during CV-model generation:**
  - With batches of 25 prompts (up to 14,482 input tokens), generation runs out of GPU memory 3–5 times per run. At the failure, 31.7 GiB is allocated and 6.1 GiB is reserved but fragmented.
  - `Chatbot.chat_batch` (`ab/gpt/util/llm/Chatbot.py:715–724`) then generates that batch one prompt at a time. No CV model is lost, but it is slower, and the code warns that these were generated differently.
  - q3 (batch 20) did the same in 20 of 101 logs.
  - q5 uses batch 20 plus `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (commit e22e8f128). Neither is a measurement condition.
- **Results:** `srun -p cpu_standard -n1 -c1 --mem=2G -t 00:05:00 python3 ../scripts/q4t_results.py`.
- **Question to answer:** does any setting put any gate above the untrained router? Is `own` better than `cur`?

### 9.1b q4c, confirmation of the q4t leader (done 16 Dec 13:08)
- **Measured:** 6412 at lr 1e-5, the untrained router and the router at lr 1e-5; 5 more repeats each (seeds `Q4C_SEEDS` in gatex.py), on q4t's CV prompts with q4t's settings. With q4t's two, that is 7 paired repeats per gate.
- **Rule fixed before the results:** confirmed if the 95 % interval of 6412 minus the untrained router lies above 0.
- **Means:** 6412 0.150, router at lr 1e-5 0.145, untrained router 0.131.
- **6412 minus the untrained router:** +0.019, interval −0.001 to +0.039, 6 of 7 higher. **Not confirmed.**
- **6412 minus the router at lr 1e-5:** +0.006, interval −0.010 to +0.022.
- **The router at lr 1e-5 minus the untrained router:** +0.013, interval −0.005 to +0.031.
- **Power:** the paired differences have an sd of about 0.022. An effect of 0.02 needs about 11–12 pairs for 80 % power.
- **Analysis:** `python3 moe_experiments/q3_scripts/q4c_analysis.py`; table in `Documents/q4c_confirmation_2026-12-16.md`.

### 9.2 q5s, the test version of q5, queued
- **Job:** 6612980, estimated start 00:39, 16 Dec, 8 h limit.
- **Size:** conditions L1, L2, L4; 2 cycles × 2 parts × 2 designs; 4 CV models per gate; LoRA 4 steps; 1 re-measurement. Each part's first design is hand-written gate 09, so the end steps have a scored design to import.
- **LEMUR:** real database, but nothing is saved to it (no `--gate-lemur-save`).
- **Checks when it finishes** (logs in `logs/gatex/q5s/`, progress via `python3 ../scripts/q5_status.py q5s`):
  1. All 19 runs complete; no `.failed`.
  2. Parts log `continuing proposer from .../proposer/adapter` (L1, L2, L4 parts) and `[GATE LEMUR] cycle 0: drew N reference gate(s)`.
  3. Install checks do **not** all show the same nonzero `step-zero max_abs_diff` (that pattern means the adapter bug); `after SFT batch ... max|diff| = 0` for L1 and L4.
  4. The L4 end steps log `[GATE PERSIST] cycle 0: gate ... mean ... vs persisted ...` (an imported design was re-measured). The next cycle's parts have `persisted_gate.json`, and a `kept` gate directory if one was promoted.
  5. `gate_store/.q5_prepared.json` in each part and end step names the right source store.

### 9.3 q5, the full rerun with more data; NOT submitted yet
- **Size:** L0–L5, 10 cycles × 200 designs per condition, 100 CV models per gate. 653 runs; about 3,000 GPU-hours, about 2 weeks on 10 GPUs.
- **Gate training as in q3** (150 steps, 1e-4, `NN_gen.json`), so the 98 comparable gates already in LEMUR stay usable.
- **Structure** (`q5_arms` in `moe_experiments/gatex.py`):
  - `<L>_init`: first LoRA training on all comparable LEMUR pairs. For L3–L5, the original router is first measured 3 times as the kept gate.
  - `<L>_cKK_pPP`: 10 parts × 20 designs, one GPU each, all with the cycle's LoRA. Each part store gets the adapter and kept gate copied in by `q5_prepare`.
  - `<L>_cKK_end`: for L3–L5, the cycle's best design over all parts is imported, re-measured twice, and kept if its mean beats the kept gate; then the next LoRA training continues from the previous adapter. L1/L2 have no end step after the last cycle; L0 has no LoRA steps.
- **Shared settings:**
  - All conditions share LEMUR, as nn-gpt does.
  - One CV-prompt draw is used for the whole stage, so every gate is measured on the same prompts.
  - Part seeds are `10000 + 1000·condition + 100·cycle + part`.
- **Submit after q5s passes**, 5 groups of 2-GPU jobs, each chained so a new job starts when the previous ends:

```bash
cd ~/dev_nngpt/nn-gpt
export STAGE=q5 GATEX_MERGED_MODEL=$HOME/dev_nngpt/nn-gpt/out/lfm25_nn_gate_merged_bf16
OPTS="--export=ALL --partition=standard,gpu_computervision,gpu_computervision_long --qos=computervision \
      --time=1-00:00:00 --exclude=jnfat06,jn[001-020],jn[101-120]"
for lane in 1 2 3 4 5; do
  prev=$(sbatch --parsable $OPTS --job-name=gx-q5-$lane moe_experiments/q3_scripts/slurm_step.sbatch)
  for k in $(seq 2 14); do
    prev=$(sbatch --parsable $OPTS --dependency=afterany:$prev --job-name=gx-q5-$lane \
           moe_experiments/q3_scripts/slurm_step.sbatch)
  done
done
```

- **Progress:** `python3 ../scripts/q5_status.py q5` (per condition and cycle: parts done, designs, scored, mean, best; kept gate per end step).
- **Analysis to report, comparable to the paper:**
  - per condition: the mean score of LLM gates in late vs early cycles (permutation test), best score so far, share of working designs;
  - L0 as the control;
  - separately, any gate confirmed against the original router.

## 10. Next steps, in order
1. Check q5s (9.2). If it passes, submit q5 (9.3) and push d5ee27a8b + e08688fd9.
2. Read q4t (9.1) and report to the user in plain language: per gate and setting, the score, share of working CV models and their accuracy, against the untrained router.
3. If the user wants it: build the outcome-aligned gate training (section 7) and first test it on the plain router.
4. Keep a watcher on running jobs, re-armed after every trigger. The user once waited 15 h because a watcher was not re-armed.

## 11. How the user wants to work
- Use plain, literal, scientific language. Do not use the words "arm", "bank", "smoke", "noise", "floor", "yield", "draw" or "slot" when talking to the user; say what is meant ("the 50 hand-written gates", "test run", "measurement scatter", "mean CV accuracy with failed models counted as 0"). Be direct and concise.
- Mirror nn-gpt / nn-dataset exactly. Before describing how the system works or how it differs from something, read the code and cite file:line.
- Think about how the LLM can be adapted (LoRA/SFT, training data) instead of only listing problems.
- The user is GPU-hour aware: give GPU-hour and duration estimates before large launches. Never keep jobs on jnfat06.
- Do not run unrequested disk-usage checks.
