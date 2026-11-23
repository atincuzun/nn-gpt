# MoE Router Self-Improvement Study: Status Report

Nov 23, 2026 · @Atinc

## Summary

No trained configuration has raised the mean accuracy of the generated CV models above the untrained model so far: the best reach 0.470, the untrained model on the same seeds is 0.470.

- These runs tested a different setup from the channel-priors paper: fixed reference prompts, no feedback of generated models into training, the open improvement prompt and only 3 epochs.
- The plan is to rebuild the paper's closed loop on the MoE model first (E1), then add gate training (E2, E3) and LLM-written gates with keep-best and gate SFT (E4).
- Generation is the bottleneck: about 3 in 10 prompts give a model that trains, so 24 prompts give about 7 accuracy values per epoch.

| Stage | Status on 2026-11-23 | Runs done | Prompts | Models that trained |
| --- | --- | --- | --- | --- |
| s0 measurement checks | done | 6 of 6 | 216 | 42 |
| s1 gate only | done | 9 of 9 | 648 | 210 |
| s2 LoRA | done | 4 of 4 | 288 | 94 |
| s3 repeats on new seeds | running | 1 of 6 (s3/native in progress) | 120 | 27 |
| s4 outer loop | queued | 0 of 4 | 0 | 0 |
| Total |  | 20 of 29 | 1,272 | 373 |

## Terms used in this report

"Epoch" means a loop epoch unless it says CIFAR; every other term below has one meaning throughout.

| Term | Meaning |
| --- | --- |
| Loop epoch (round) | One pass of the inner loop: train the LLM, then generate and measure 24 CV models. Epoch 0 is before any training. |
| CIFAR epoch | One pass over the CIFAR training set when training a generated CV model. Every CV model gets exactly 1. |
| Prompt slot (B0 to B23) | One of the 24 fixed reference prompts. Slot Bi is the same reference model in every run. |
| Working model | A generated CV model that compiled, trained and got an accuracy. |
| Mean accuracy | Average CIFAR test accuracy of the working models. Failed prompts are left out. |
| Yield | Average accuracy over all prompts, a failed prompt counting as 0. |
| Working-model rate | Share of prompts that gave a working model (called valid in `report.md`). |
| Run (arm) | One configuration run end to end in its own process, for example s1/cat06. |
| Stage | A group of runs that answers one question: s0 to s4. |
| Gate | The module that replaces an MoE router. native = a trainable copy of the original router; catalog gate = a built-in design from `gate_catalog.py`. |
| Untrained model (frozen) | LFM2.5-8B-A1B with the NN-generation adapter, nothing trained. The reference for every comparison. |
| Routing changed | Share of probe tokens whose 4 chosen experts differ from the original model's. |
| Seed set A, B | Data-order / sampling / CIFAR seeds. A = 42 / 1000 / 1234 (s0 to s2); B = 43 / 2000 / 2234 (s3). |
| Feedback | Writing generated models back into LEMUR so later training and prompts use them. The paper does it; s0 to s3 do not. |

## Goal and hypothesis

The paper must show that an LLM can improve its own architecture in a closed loop, and that this raises the mean accuracy of the CV models it generates.

- **Hypothesis:** an LLM that replaces its MoE router with gate networks, and keeps the better ones while it fine-tunes, generates CV models with higher mean accuracy than the same LLM fine-tuned without architecture changes.
- **Measure:** mean test accuracy of the generated CV models that train, after 1 training epoch, per epoch of the loop. Generations that fail are left out of the mean.
- **What counts as proof:** mean accuracy rises over the loop (early vs late epochs, as in the channel-priors paper) and ends above two controls with the same compute: the same loop without architecture changes, and a gate search without accuracy feedback.
- **Inner loop (one run):** generate CV models, train each on CIFAR, record accuracy, then train the LLM (LoRA, gate weights or both). Repeat every epoch.
- **Outer loop (between gates):** the LLM writes a new gate, it is installed and trained in the inner loop, it gets a score, the best gate is kept, and the LLM is fine-tuned on worse-to-better gate pairs (gate SFT). The outer loop is the new contribution.

```mermaid
flowchart LR
  subgraph OUTER["Outer loop, between gates (s4, E4)"]
    A["LLM writes a gate<br/>from past scores"] --> B["Install the gate<br/>layers 16 to 23"] --> C["Run the inner loop<br/>train, then measure"] --> D["Score the gate<br/>mean CV accuracy"]
    D -- "keep the best gate; gate SFT on worse-to-better pairs" --> A
  end
  subgraph INNER["Inner loop, every epoch of a run (s1 to s3, E1 to E3)"]
    G["Generate CV models<br/>24 prompts per epoch"] --> T["Train each model<br/>1 epoch on CIFAR"] --> R["Record accuracy<br/>mean of working models"] --> L["Train the LLM<br/>LoRA, gate weights"]
    L -- "next epoch" --> G
    R -.-> S["Store new models in LEMUR<br/>(paper loop only)"]
    S -. "better reference prompts" .-> G
    S -. "training data" .-> L
  end
  C -. "one run" .-> G
```

Dashed: feedback in the paper loop, missing in runs s0 to s3.

Runs s0 to s3 used only the solid inner loop; E1 to E3 add the dashed feedback, and E4 adds the outer loop.

## Baseline: the channel-priors paper

The paper's closed loop raised the mean accuracy of valid generated models from 0.226 (epochs 0 to 5, 9 models) to 0.273 (epochs 16 to 21, 4 models): one-tailed t-test p = 0.0033, permutation test p = 0.0077. The best model went from 0.250 to 0.311.

| Setting | Paper (Closed-Loop LLM Discovery of Non-Standard Channel Priors in Vision Models) |
| --- | --- |
| LLM | OlympicCoder-7B, 16,384-token context |
| Task | change only the channel widths of a network |
| Prompts | `NN_gen_train_channel.json` (training pairs), `NN_gen_test_channel.json` (generation) |
| Seed corpus | 1,129 AST-mutated AlexNet variants (`ast-dimension-` in LEMUR) |
| Vision skeleton, data | AirNet-based, CIFAR-100 (the configs in the repo say `cifar-10`) |
| Loop size | 22 epochs (0 to 21), 10 candidates per epoch, 220 total, 20 valid (9.09%) |
| Each epoch | sample baselines from the current LEMUR database, generate, train each candidate 1 epoch, store it in LEMUR, fine-tune on successful generations and other improving pairs |
| CV training | 1 epoch, batch 64, AdamW, advanced augmentation |
| LoRA | rank 32, alpha 32, dropout 0.05, q/k/v/o projections, paged AdamW 8-bit, cosine schedule, learning rate 1e-6 |
| Sampling | temperature 0.8, top-k 70, top-p 0.9 |

The launch script in the repo today, `ab/gpt/act/tune/code_7B_olympic_channel_alter.py`, differs from the paper text: 10 models per cycle, 4 cycles, learning rate 5e-5, LoRA alpha 64, 512 training prompts, 8k context. Which settings produced the paper's numbers is an open question.

Source: `latex_source/samplepaper.tex` (Experimental Setup, Statistical Analysis) in `D:\rescue_O\channel_optimization_paper\extra_report_channel_optimization`.

## What was wrong in the first gate experiments

The gate cycle on `feature/moe-gate-experiment` (commit 5a79cfed2) could not tell gates apart: every score was taken before the gate trained, while it was still an exact copy of the original router.

- **Order:** each inner epoch measured CV accuracy first and trained the gate after. With `--epochs 1`, training never affected the score.
- **Function-preserving start:** every gate reproduces the original router at step 0 (max logit difference 0.0), so the scored model was the original model.
- **One CV model per gate:** `--test-nn 1`, always the alphabetically first reference model. No statistical power.
- **Too little gate training:** 20 steps at learning rate 5e-6, batch 1. That moves each weight by about 1e-4, too little to change routing.
- **Proposer failures:** in arms b and d, every LLM gate proposal failed after 15 attempts ("No usable \<gate> source was found").
- **Stopping bug:** the stop-at-`</nn>` check read only batch row 0 and never fired for blocks longer than its 256-token window, so generations ran to the token cap.

Evidence from `gate_library/arm_b`: four different gates wrote byte-identical CV code and still scored differently, which is CIFAR-training noise.

| Gate (catalog) | Generated CV code (md5) | Score |
| --- | --- | --- |
| 01-additive-mlp-gelu | d941371c164e | 0.6473 |
| 02-bottleneck-quarter-gelu | d941371c164e | 0.6737 |
| 03-geglu | d941371c164e | 0.6820 |
| 04-two-branch-sum | d941371c164e | 0.6677 |

On 2026-11-21 I stopped arm B (PID 3806398) and its queue script `/tmp/kilo/dispatch.sh` (PID 3806359). That queue had already started arm D (PID 3838567), which was stopped too. Its arms a, c, traj and pop never ran.

## What was built

All changes are on branch `feature/moe-controlled-experiments` (from `feature/moe-gate-experiment` at 5a79cfed2), commit b34f702c3638, pushed to [github.com/atincuzun/nn-gpt](https://github.com/atincuzun/nn-gpt/tree/feature/moe-controlled-experiments). The upstream `ab/gpt` code is unchanged.

| File | Status | What it does |
| --- | --- | --- |
| `run_moe_experiment.py` | new | Entry point for one experiment arm |
| `moe_cycle/experiment.py` | new | Arm runner: router choice (none, native copy, catalog gate, constant, file, noise), what trains (none, gate, LoRA, LoRA + gate), train-then-measure rounds, step-zero check, OOM fallback for batched generation, results file |
| `moe_cycle/routing_probe.py` | new | Compares routing and output with the untouched model: share of tokens whose top-4 experts changed per layer, KL of the next-token distribution (top-64), probe NLL |
| `moe_experiments/dispatch.py` | new | Resumable queue of all stages: environment, wait for free GPU memory, one retry per arm, status file, analysis after each arm |
| `moe_experiments/analyze.py` | new | Writes `report.md`, `arms.csv`, `slots.csv`; paired contrasts with bootstrap intervals and permutation p-values |
| `moe_experiments/seed_prompts.py` | new | Writes the pinned list of 64 reference models |
| `moe_experiments/README.md` | new | How to run and read the study |
| `moe_cycle/cli.py` | changed | `build_parser()`; flags `--measure-after-training`, `--generation-batch`, `--pinned-seed-prompts` |
| `moe_cycle/epochs.py` | changed | Measure and train split into functions; optional train-then-measure order; batched generation; pinned prompts |
| `moe_cycle/generation_stop.py` | changed | Stops each batch row at its own `</nn>`; remembers an opening tag that scrolled out of the window; stops rows stuck in an exact repetition loop (6 repeats of one block) |
| `test/test_moe_experiment.py` | new | 9 unit tests |

- **Tests:** the 9 new tests pass. 10 existing MoE tests fail with and without these changes (in `test_gate_outer_loop.py`, `test_moe_eval_safety.py`, `test_oom_recovery.py`, `test_moe_code_normalization.py`), so no new failures.
- **Not committed:** the corrected pairing in `analyze.py` (pair by prompt slot). Its output of 2026-11-23 is saved as `out/moex/report_slotpaired_20261123.md` on the workstation.

## Environment and how to run

All runs execute on the shared workstation (`ssh 10.85.13.57`, repo `~/dev_nngpt/nn-gpt`) on one RTX 4090 (24 GB) that another user's jobs also use.

| Item | Value |
| --- | --- |
| Python | `.venv`, Python 3.12.13, torch 2.9.1+cu130 |
| transformers | The venv has 4.46.1, which lacks LFM2-MoE. Runs put a 5.17 overlay first on `PYTHONPATH`: `~/dev_nngpt/overlays/transformers-5.17` (copy of `/tmp/kilo/nn-gpt-resolved-overlay`: transformers 5.17.0, peft 0.22.0, tokenizers 0.23.3, huggingface\_hub 1.33.0, accelerate 1.16.0) |
| Model | LiquidAI/LFM2.5-8B-A1B, snapshot b01e354a56ff3d155b36e50557817761e9db50c0: 24 layers, MoE in layers 2 to 23 (22 layers), 32 experts, 4 active per token, hidden size 2048, vocabulary 128,000 |
| Adapter | `out/lfm25_nn_gate_adapter`, merged at load |
| Expert weights | int8 fused experts (`--gate-expert-quant int8`), the rest bfloat16; about 8.6 GB on the GPU |
| LEMUR database | `db/ab.nn.db`, 1.3 GB |
| Environment set by `dispatch.py` | `CUDA_VISIBLE_DEVICES=0`, `NNGPT_MOE_EVAL_CUDA=0`, `NNGPT_EVAL_SAVE_TO_DB=0`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, `PYTHONUNBUFFERED=1`, `OMP_NUM_THREADS=8`, `MKL_NUM_THREADS=8`, `NNGPT_STRIP_THINK_OUTPUT=1`, `PYTORCH_ALLOC_CONF=expandable_segments:True`, `PYTHONPATH=<overlay>:<repo>`, `NNGPT_SEED_FILE=out/moex/seed_prompts.json`, `NNGPT_SEED_FILE_EXTERNAL=1`, `NNGPT_PIN_SEEDS=1` |

Speed on the shared card: a batch of 12 generations takes about 16 minutes, so one measurement of 24 prompts takes about 42 minutes including CIFAR training. One training round (100 steps of 4 sequences) takes 9 to 17 minutes.

```bash
cd ~/dev_nngpt/nn-gpt
.venv/bin/python moe_experiments/dispatch.py --plan        # list every arm and whether it is done
setsid nohup .venv/bin/python -u moe_experiments/dispatch.py > logs/moex/dispatch.log 2>&1 < /dev/null &   # start or resume
cat out/moex/dispatch_status.json; tail -5 logs/moex/dispatch.log     # status
.venv/bin/python moe_experiments/analyze.py --root out/moex           # refresh report.md
pkill -f 'moe_experiments/[d]ispatch.py'; pkill -f 'run_moe_[e]xperiment.py'; pkill -f 'run_moe_gate_[c]ycle.py'   # stop
```

## Experiment protocol: every setting

Stages s0 to s3 share one protocol and differ only in the router, what trains and the seeds; s4 uses the gate cycle with its outer loop.

| Setting | s0 | s1 | s2 | s3 | s4 (queued) |
| --- | --- | --- | --- | --- | --- |
| Router in layers 16 to 23 | original; checks: copy + noise, constant | one gate per run: native copy or catalog gate | none or one gate | as s1 and s2 | one gate per candidate |
| Gate designs per run | none | 1, same design in all 8 layers | 0 or 1 | as s1 and s2 | 10 candidates: 2 catalog, 8 written by the LLM |
| Gate start | none | exact copy of the original router, new branches zero | same | same | copy, or the best gate's weights (keep-best runs) |
| Generation prompt | `NN_gen.json`, key `improve_classification_only` | same | same | same | same |
| Reference models | 24 fixed (section on prompts) | same | same | same | same |
| CV models per epoch | 24 | 24 | 24 | 24 | 24 per candidate |
| Sampling | temperature 0.2, top-k 80, top-p 0.9 | same | same | same | same |
| Generation length | up to 3,072 new tokens; a row stops at `</nn>` or in a repetition loop | same | same | same | same |
| Generation batch | 12 prompts | same | same | same | same |
| CV training | CIFAR-10, 1 epoch, batch 64, transform `norm_32_flip` | same | same | same | same |
| LLM training data | none | `NN_gen.json` train key `improvement_classification_codeonly`: LEMUR worse-to-better pairs from 44 model families, at most 512 sampled, about 390 kept per epoch | same | same | same |
| What trains each epoch | nothing | gate weights | LoRA, plus gate weights when a gate is named | as s1 and s2 | gate weights; proposer LoRA in SFT runs |
| Steps per epoch | none | 100 optimizer steps x 4 sequences (400 sequences) | same | same | 400 steps x 1 sequence |
| Gate learning rate | none | 1e-4 (1e-3 in two runs) | 1e-4 | 1e-4 | 1e-4 |
| LoRA | none | none | rank 16, alpha 32, dropout 0.05, on all 67 linear layers except routers and lm\_head, 7,782,400 parameters, learning rate 1e-4 | as s2 | proposer: rank 16, 30 steps, learning rate 1e-4 |
| Optimizer | none | AdamW, weight decay 0, gradient clip 1.0, gradient checkpointing, context 4,096 | same | same | AdamW (weight decay 0.01) |
| Epochs | 4 measurements (0 to 3), no training | 3 training rounds, measured after each | 3 | 3 | 1 round per candidate |
| Generated models fed back into training | no | no | no | no | no |
| References improve over time | no | no | no | no | no |
| Seeds (data order / sampling / CIFAR) | 42 / 1000 + epoch / 1234 + epoch | same | same | 43 / 2000 + epoch / 2234 + epoch | 42 / 42 + epoch / 1234 |
| Routing probe | 12 sequences x 1,024 tokens from the training validation split | same | same | same | none |

Epoch 0 of every trained run is the untrained model with the same sampling seed, so it is measured once in s0/frozen and shared.

## Gate networks used

Eight gate designs were used; each run installs one design in all 8 routers of layers 16 to 23. Every design keeps `base = nn.Linear(2048, 32, bias=False)`, copied from the original router, and adds a branch whose last layer starts at zero, so each gate starts as an exact copy of the original router.

| Gate | Used in runs | LEMUR code hash | Structural hash | Parameters (8 layers) | What it computes |
| --- | --- | --- | --- | --- | --- |
| native | s0 noise checks, s1/native, s1/native\_lr1e-3, s2/lora\_native, s3/native, s3/lora\_native | f436198729cdd93033aac2645798deed | 4b10dc7308a793c6 | 524,288 | base(x) |
| constant | s0/constant | 040c7e2eb759422ec2ea1d5698ac9542 | 4603ba052b98f16c | 524,288 | base(x) x 0, so experts are chosen by bias alone |
| 01-additive-mlp-gelu | s1/cat01, s1/cat01\_lr1e-3, s2/lora\_second | 8c434413b6e88fbfe6c9009cc5391d0e | a100613027f9ad07 | 68,714,496 | base(x) + Linear(4096 to 32)(GELU(Linear(2048 to 4096)(x))) |
| 05-multiplicative-modulation | s1/cat05 | 9914ad7373b1829ea44d302ad8a71abd | e7a9a476eb8f3e21 | 1,048,832 | base(x) x (1 + tanh(Linear(2048 to 32)(x))) |
| 06-low-rank-gelu | s1/cat06, s2/lora\_best, s3/best, s3/lora\_best | d671aa3966bd8603794206b0095b4b01 | 93f2736cb2798f53 | 9,048,064 | base(x) + Linear(512 to 32)(GELU(Linear(2048 to 512)(x))) |
| 08-layernorm-mlp | s1/cat08 | b268c64f2164ad357db5c01d989c4085 | 4ca0e3896760c744 | 68,747,264 | base(x) + Linear(4096 to 32)(GELU(Linear(2048 to 4096)(LayerNorm(x)))) |
| 12-swiglu | s1/cat12 | 9f8145e72333fb228f63ecc5f6a43733 | b7bfb4dc5cac50f4 | 135,856,128 | base(x) + Linear(4096 to 32)(SiLU(Linear(2048 to 4096)(x)) x Linear(2048 to 4096)(x)) |
| 14-sigmoid-gated-branch | s1/cat14 | 3982e87213c08757a14eed26d249af6a | 314eeb175fa1bdee | 1,573,120 | base(x) + sigmoid(Linear(2048 to 32)(x)) x Linear(2048 to 32)(x) |

- **Zero-initialized layer:** 01 and 08 the branch output, 05 the modulation weight and bias, 06 `up`, 12 `out`, 14 `branch`.
- **Routing around the gate:** the LFM2 wrapper keeps the model's own rule: sigmoid scores, expert bias added for selection, top 4 of 32 experts, weights taken from the scores and renormalized.
- **Hashes:** code hash = `lemur_id` (the hash used for gate folders in the gate library); structural hash = `structural_hash` in `moe_cycle/gate_store.py`, first 16 characters.
- **Sources:** catalog gates in `moe_cycle/gate_catalog.py`; native and constant in `moe_cycle/experiment.py`; commit b34f702c3638.

## The 24 reference prompts

Every run and epoch of s0 to s3 prompts the LLM with the same 24 reference models, in this order; their stated accuracies average 0.482 (median 0.480, range 0.218 to 0.854).

- **How they were chosen:** `moe_experiments/seed_prompts.py` took the best LEMUR row of each CIFAR-10 image-classification model in the gate cycle's 44 families, kept code of 600 to 6,000 characters (14,411 models), excluded earlier MoE-cycle models (`moe-`, `moex`, `xsi`), and drew 64 with random state 2026. `nn_gen` uses the first 24 that fit the context, which are positions 1 to 24.
- **Families:** 8 GenFractalNet, 8 unq, 3 rag, 2 ga, 1 alt, 1 llr, 1 ast-dimension (AlexNet).
- **Stated accuracy:** the reference's accuracy as written into the prompt ("achieved an accuracy of ..."), from LEMUR.

| Slot | Reference model | Stated accuracy |
| --- | --- | --- |
| B0 | ga-mut-689 | 0.5708 |
| B1 | GenFractalNet-36de90b778fec66cefe9624626eab5de | 0.3843 |
| B2 | alt-585e817bf16c23fadd5b786bc36b87e6 | 0.4028 |
| B3 | GenFractalNet-64219b610a972deb015b85b92d8029b3 | 0.5636 |
| B4 | GenFractalNet-fedcee5b642433fef5170a17b35331d9 | 0.6319 |
| B5 | GenFractalNet-fd45c985175abca084c50d6d8a2ca9c8 | 0.4832 |
| B6 | rag-9acec869b24b6c4afd296626a24f3319 | 0.5820 |
| B7 | GenFractalNet-9177f71a60fb7a0f5f9317ef8d14aa6b | 0.6152 |
| B8 | rag-63acde8da355c70027362c99bdf839ac | 0.3589 |
| B9 | unq-158e0a9cb7975650fe2a5785a5b26477 | 0.8543 |
| B10 | rag-08763aeca1e7e35f916501c3711fcd33 | 0.3043 |
| B11 | unq-7291a6e9b9af3727643f3c53353f7b0d | 0.7906 |
| B12 | llr-02229b0dce0b3ea88b7481fcbe61fa02 | 0.2177 |
| B13 | ga-mut-1763 | 0.5627 |
| B14 | GenFractalNet-cd8d16290977d4d811592147c60c57cf | 0.3739 |
| B15 | GenFractalNet-aeccfd855a6c11d3126fd7c9763eb7da | 0.2383 |
| B16 | unq-23ff55252cf6d37ea89e4c602d521603 | 0.8541 |
| B17 | unq-0ea2221c3cab3908876ed2798a297ad3 | 0.4114 |
| B18 | unq-8189f96c14f389aaffc3148f8c537357 | 0.3078 |
| B19 | ast-dimension-AlexNet-c73f98b820e9fb9b2ea4d51e5d9b3e8a | 0.2989 |
| B20 | unq-35943b46d3d0ce64509c47f86b395352 | 0.4776 |
| B21 | GenFractalNet-9997d710329c3ab64ecfb26954f35ae5 | 0.5144 |
| B22 | unq-33ce26c3676aca5635877b963781fcbe | 0.5079 |
| B23 | unq-4dc0d773484c6935317e278faf03aff5 | 0.2585 |

The full list of 64 is in `out/moex/seed_prompts.json` on the workstation.

## Runs: settings, counts and results

20 runs are finished and 1 is running; their 1,272 prompts gave 1,037 outputs with code and 373 CV models that trained.

| Run | Gate in layers 16 to 23 | What trains | Prompts | Had code | Trained | Mean accuracy by epoch | Mean, epochs 1 to 3 | Best | Routing changed, last epoch (replaced / all layers) | KL, last epoch | Hours |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s0/frozen | original | nothing | 96 | 79 | 25 | 0.507 / 0.501 / 0.403 / 0.479 (epochs 0 to 3) | 0.470 | 0.652 | 0 / 0 | 0 | 3.1 |
| s0/frozen\_repeat | original | nothing | 24 | 17 | 6 | 0.493 (epoch 0) | none | 0.612 | 0 / 0 | 0 | 0.8 |
| s0/noise\_0.05 | native + noise 0.05 x weight std | nothing | 24 | 19 | 3 | 0.402 (epoch 0) | none | 0.431 | 12% / 4% | 0.005 | 0.6 |
| s0/noise\_0.2 | native + noise 0.2 x weight std | nothing | 24 | 17 | 5 | 0.499 (epoch 0) | none | 0.638 | 38% / 14% | 0.016 | 0.7 |
| s0/noise\_1.0 | native + noise 1.0 x weight std | nothing | 24 | 18 | 3 | 0.376 (epoch 0) | none | 0.425 | 92% / 34% | 0.238 | 0.7 |
| s0/constant | constant | nothing | 24 | 0 | 0 | none | none | none | 100% / 36% | 3.888 | 0.1 |
| s1/native | native | gate, lr 1e-4 | 72 | 49 | 23 | 0.442 / 0.420 / 0.425 | 0.428 | 0.601 | 72% / 26% | 0.082 | 3.0 |
| s1/native\_lr1e-3 | native | gate, lr 1e-3 | 72 | 66 | 25 | 0.432 / 0.447 / 0.438 | 0.441 | 0.683 | 96% / 35% | 0.337 | 2.6 |
| s1/cat01 | 01-additive-mlp-gelu | gate, lr 1e-4 | 72 | 60 | 27 | 0.460 / 0.414 / 0.441 | 0.440 | 0.672 | 90% / 33% | 0.269 | 2.8 |
| s1/cat01\_lr1e-3 | 01-additive-mlp-gelu | gate, lr 1e-3 | 72 | 44 | 5 | 0.421 / 0.301 / 0.498 | 0.413 | 0.514 | 98% / 36% | 0.461 | 2.8 |
| s1/cat05 | 05-multiplicative-modulation | gate, lr 1e-4 | 72 | 63 | 35 | 0.457 / 0.436 / 0.383 | 0.428 | 0.669 | 83% / 30% | 0.125 | 3.1 |
| s1/cat06 | 06-low-rank-gelu | gate, lr 1e-4 | 72 | 65 | 39 | 0.418 / 0.434 / 0.440 | 0.429 | 0.671 | 81% / 30% | 0.156 | 3.6 |
| s1/cat08 | 08-layernorm-mlp | gate, lr 1e-4 | 72 | 58 | 22 | 0.399 / 0.409 / 0.300 | 0.393 | 0.450 | 94% / 34% | 0.342 | 2.4 |
| s1/cat12 | 12-swiglu | gate, lr 1e-4 | 72 | 59 | 15 | 0.316 / 0.392 / 0.278 | 0.341 | 0.504 | 85% / 31% | 0.230 | 2.1 |
| s1/cat14 | 14-sigmoid-gated-branch | gate, lr 1e-4 | 72 | 60 | 19 | 0.417 / 0.429 / 0.390 | 0.410 | 0.579 | 84% / 30% | 0.135 | 2.9 |
| s2/lora | original, untouched | LoRA, lr 1e-4 | 72 | 60 | 31 | 0.304 / 0.507 / 0.428 | 0.406 | 0.601 | none / 60% | 0.899 | 2.9 |
| s2/lora\_native | native | LoRA + gate | 72 | 70 | 30 | 0.433 / 0.525 / 0.458 | 0.470 | 0.629 | 74% / 63% | 0.962 | 2.5 |
| s2/lora\_best | 06-low-rank-gelu | LoRA + gate | 72 | 71 | 25 | 0.429 / 0.356 / 0.570 | 0.453 | 0.637 | 77% / 64% | 0.851 | 2.5 |
| s2/lora\_second | 01-additive-mlp-gelu | LoRA + gate | 72 | 66 | 8 | 0.398 / 0.312 / none | 0.376 | 0.429 | 82% / 63% | 0.863 | 2.1 |
| s3/frozen | original | nothing | 96 | 84 | 22 | 0.508 / 0.560 / 0.496 / 0.485 (epochs 0 to 3) | 0.518 | 0.646 | 0 / 0 | 0 | 3.1 |
| s3/native | native | gate, lr 1e-4 | 24 so far | 12 | 5 | 0.409 (epoch 1, running) | none yet | 0.425 | 59% / 22% | 0.050 | running |

- **Queued:** s3/best (cat06, gate only), s3/lora, s3/lora\_native, s3/lora\_best (LoRA + cat06), then s4/plain, s4/keepbest, s4/sft, s4/keepbest\_sft.
- **Routing changed:** share of probe tokens whose top-4 experts differ from the original model. KL: from the original model's next-token distribution.
- **Files per run:** `out/moex/<stage>/<run>/` holds `experiment_result.json` (everything above, per prompt), `command.json`, `rounds/R<epoch>/synth_nn/B<slot>/` (the LLM output and the generated model), and `final_gate/` or `final_lora.pt`. Logs: `logs/moex/<stage>/<run>.log`.

## Findings

Training the router or LoRA changed routing a lot but did not raise the mean accuracy of the generated models; one gate (cat06) raised how often a prompt gives a working model, in early epochs only.

1. **The measurement is repeatable but noisy.** Same model and seed gave byte-identical code for 17 of 17 prompts, and CIFAR training of identical code varies by SD 0.010. The sampling seed alone moves the untrained model's epoch mean between 0.403 and 0.560.
2. **The metric reacts to a broken router.** The constant router produced no working model (0 of 24), and large random noise lowered the mean to 0.376 (3 models).
3. **Gates train and change routing.** By epoch 3, 72% to 98% of tokens in layers 16 to 23 changed at least one expert.
4. **Mean accuracy did not rise in any run.** After training the runs reach 0.341 to 0.470, against 0.470 for the untrained model on the same seeds.
5. **Bigger gates got worse with more training.** cat08 fell to 0.300 and cat12 to 0.278 by epoch 3; cat01 at learning rate 1e-3 gave 5 working models from 72 prompts.
6. **Lower training loss did not mean better models.** LoRA cut the probe loss by 0.87 nats per token by epoch 3, yet its models average 0.406.
7. **LoRA fixed the interface but not the code.** Missing `learn`, `train_setup` or `supported_hyperparameters` errors almost vanished with LoRA; shape and runtime errors rose.

Paired contrasts, epochs 1 to 3: two runs compared on the same prompt slot and epoch, which share a sampling seed. Intervals are 95% bootstrap over prompts; p is a sign-flip permutation test. Numbers come from the corrected slot pairing in `out/moex/report_slotpaired_20261123.md`.

| Contrast (A minus B) | Accuracy, prompts where both trained | Yield (failed prompt = 0) | Working-model rate |
| --- | --- | --- | --- |
| native gate trained minus untrained | -0.052 \[-0.111, -0.002\], n = 12, p = 0.135 | +0.013 \[-0.052, +0.081\], p = 0.702 | +0.056, p = 0.585 |
| cat01 minus native | +0.026 \[-0.016, +0.088\], n = 12, p = 0.348 | +0.028 \[-0.031, +0.090\], p = 0.388 | +0.056, p = 0.543 |
| cat05 minus native | -0.002 \[-0.043, +0.043\], n = 17, p = 0.926 | +0.071 \[+0.004, +0.138\], p = 0.055 | +0.167, p = 0.055 |
| cat06 minus native | -0.014 \[-0.054, +0.028\], n = 16, p = 0.561 | +0.096 \[+0.043, +0.148\], p = 0.002 | +0.222, p = 0.002 |
| cat08 minus native | +0.000 \[-0.093, +0.090\], n = 6, p = 1.000 | -0.017 \[-0.072, +0.036\], p = 0.566 | -0.014, p = 1.000 |
| cat12 minus native | -0.076 \[-0.161, +0.018\], n = 9, p = 0.309 | -0.066 \[-0.126, -0.011\], p = 0.035 | -0.111, p = 0.189 |
| cat14 minus native | +0.050 \[-0.009, +0.112\], n = 5, p = 0.378 | -0.029 \[-0.105, +0.044\], p = 0.460 | -0.056, p = 0.645 |
| native gate at lr 1e-3 minus untrained | +0.011 \[-0.050, +0.056\], n = 7, p = 0.747 | +0.029 \[-0.055, +0.111\], p = 0.514 | +0.083, p = 0.498 |
| cat01 at lr 1e-3 minus native at lr 1e-3 | -0.139, n = 2 | -0.125 \[-0.191, -0.062\], p = 0.001 | -0.278, p = 0.002 |
| LoRA minus untrained | -0.016 \[-0.087, +0.065\], n = 11, p = 0.679 | +0.051 \[-0.021, +0.120\], p = 0.185 | +0.167, p = 0.086 |
| LoRA + native gate minus LoRA | +0.028 \[-0.058, +0.112\], n = 15, p = 0.560 | +0.021 \[-0.052, +0.090\], p = 0.565 | -0.014, p = 1.000 |
| LoRA + cat06 minus LoRA + native gate | +0.023 \[-0.069, +0.128\], n = 12, p = 0.663 | -0.038 \[-0.096, +0.019\], p = 0.234 | -0.069, p = 0.335 |
| LoRA + cat01 minus LoRA + native gate | -0.076, n = 3 | -0.154 \[-0.219, -0.092\], p < 0.001 | -0.306, p < 0.001 |

- **Multiple tests:** 8 gate contrasts in s1. cat06's yield p = 0.002 survives a Bonferroni correction (threshold 0.006); cat05's p = 0.055 does not.
- **cat06's gain fades:** it comes from epochs 1 and 2; in epoch 3 cat06 minus native is +0.007 yield. It was also the best of six, so s3/best re-measures it on new seeds.
- **Power:** accuracy values spread with SD 0.09. Detecting a +0.03 change in mean accuracy needs about 130 working models per arm; these runs have 15 to 39.

## Known issues and open questions

The biggest known issue is in the analysis, not the experiment: the committed `analyze.py` drops most failed generations from its paired contrasts.

- **Analysis pairing bug:** `analyze.py` pairs prompts by reference-model name, but outputs with no code have no name, so 220 of 1,224 slots fell out of the contrasts in `out/moex/report.md`. Pairing by slot fixes it; the fix ran only as a scratch copy (`out/moex/report_slotpaired_20261123.md`) and is not committed. The queue's choice of best s1 gate (cat06) is the same either way.
- **No feedback:** generated models are not written to LEMUR (`NNGPT_EVAL_SAVE_TO_DB=0`), so no run trains on its own good models.
- **Low yield:** about 3 in 10 prompts give a model that trains. At temperature 0.2 many rows loop on one block; the loop rule stops them and they count as failures.
- **s4 has the same limits:** open prompt, fixed references, no feedback, and it depends on the LLM writing valid gate code, which failed often before.
- **Pre-existing test failures:** 10 MoE tests fail with and without the new code.
- **Environment dependency:** runs need the transformers 5.17 overlay; the venv's 4.46.1 cannot load LFM2-MoE.
- **Shared GPU:** the other user's jobs take much of the GPU time, so a batch of 12 generations takes about 16 minutes.
- **Unknown file:** `out/moex/run_overview_20261123_1231Z.csv` appeared on 2026-11-23 at 12:31 UTC; the queue did not write it.

Decisions needed before the next experiments:

- [ ] Dataset for the channel task: CIFAR-10 (repo configs) or CIFAR-100 (paper)?
- [ ] LoRA settings: learning rate 1e-6 (paper text) or 5e-5 (current launch script), and 22 epochs or the script's 4 cycles?
- [ ] Reference models for the channel task: only the `ast-dimension-` AlexNet variants plus the loop's own new models?
- [ ] Let s4 run as queued, or replace it with E1 to E3?
- [ ] Commit the analysis pairing fix?

## Comparison with the paper's loop

The code that generates and measures CV models is the same as in the paper; the loop around it is not, and that is the most likely reason no improvement shows.

| What | Paper | Runs s0 to s3 | Effect |
| --- | --- | --- | --- |
| Generated models fed back into training | yes, stored in LEMUR and used to fine-tune | no (`NNGPT_EVAL_SAVE_TO_DB=0`) | The LLM never learns from its own good models |
| Reference models in prompts | sampled from the current database, which gains better models | the same 24 every epoch | Prompts never start from better models |
| Task | change only channel widths | improve any model, 44 families | The paper's task is narrower and easier to learn |
| Epochs | 22 | 3 | The paper's gain shows between epochs 0 to 5 and 16 to 21 |
| Models per epoch | 10 | 24 | More data here, but only about 7 train per epoch |
| LLM | OlympicCoder-7B (dense) | LFM2.5-8B-A1B (MoE, 1B active) | Unknown whether the loop works on this model |
| Temperature, top-k | 0.8, 70 | 0.2, 80 | Less exploration here; more repetition loops |
| LoRA | rank 32, alpha 32, q/k/v/o, learning rate 1e-6 | rank 16, alpha 32, all 67 linear layers, learning rate 1e-4 | Much larger steps here |
| Dataset | CIFAR-100 (paper text) | CIFAR-10 | Accuracies are not comparable across the two |

The first two rows were also missing in the gate cycle before these changes.

## Next experiments

Rebuild the paper's loop on the MoE model first (E1). Only if E1 improves do the gate experiments (E2 to E4) have a baseline to beat.

| Experiment | What changes | Question it answers | Chance of showing improvement | Time, estimated |
| --- | --- | --- | --- | --- |
| E0 (optional) | the paper's own script, OlympicCoder-7B, 24 models per epoch, 22 cycles | Does the paper's gain hold with more models per epoch? | high, if the paper's result is solid | 1 to 2 days |
| E1 | the paper's loop on LFM2.5: channel prompts, models fed back, references from the database, the paper's sampling and LoRA, 22 epochs, 24 models per epoch, no gate | Does the loop work on this model? | highest | about 1 day |
| E2a | E1 without LoRA, native gate copy trained | Control for E2b | low | about 1 day |
| E2b | E1 without LoRA, cat06 trained, no keep-best | Does gate-only training improve by itself in the loop? | low to medium | about 1 day |
| E3 | E1 with LoRA and cat06 trained together | Does a gate add to LoRA? | medium | about 1 day |
| E4 | E3 plus LLM-written gates, keep best, gate SFT | The paper's claim | unknown | several days |

- **Statistics:** for each experiment, compare epochs 0 to 5 with epochs 17 to 22 (t-test and permutation test, as in the paper). Across experiments, compare the late-phase means with bootstrap intervals. 24 prompts per epoch over 6 epochs gives about 40 working models per phase.
- **Code needed first:** an option `--lora-targets attention` (LoRA on the attention projections only), an option `--db-seed-prompts` (references drawn from the database every epoch, including the run's own new models), the environment `NNGPT_EVAL_SAVE_TO_DB=1` and `NNGPT_PIN_SEEDS=0` for these runs, and for E4 a way to run the LoRA loop together with the outer gate loop.
- **Order:** E1, E2a, E2b, E3, then E4 once E1 to E3 are in. The Julia HPC GPUs could run them side by side.

Commands, run from `~/dev_nngpt/nn-gpt` with the environment of the section above plus the two changes. They need the two new options first.

```bash
MODEL=~/.cache/huggingface/hub/models--LiquidAI--LFM2.5-8B-A1B/snapshots/b01e354a56ff3d155b36e50557817761e9db50c0
LOOP=(--model "$MODEL" --adapter out/lfm25_nn_gate_adapter --gate-expert-quant int8 --device-map cuda:0 --dtype bfloat16
  --train-prompt-config NN_gen_train_channel.json --test-prompt-config NN_gen_test_channel.json
  --conf-keys optimal_channel_configuration_test --dataset cifar-10
  --sft-nn-prefixes ast-dimension- --generation-nn-prefixes ast-dimension- --db-seed-prompts
  --temperature 0.8 --top-k 70 --top-p 0.9 --test-nn 24 --generation-batch 12
  --nn-train-epochs 1 --fixed-eval-hyperparameters '{"batch":64,"transform":"norm_32_flip"}'
  --generation-max-new-tokens 3072 --max-length 4096 --max-prompts 512
  --epochs 22 --measure-initial --gate-train-steps 100 --grad-accum 8
  --lora-targets attention --lora-rank 32 --lora-alpha 32 --lora-lr 1e-6
  --seed 42 --gen-seed 1000 --gate-eval-seed 1234)
GATE=(--layers 16 17 18 19 20 21 22 23 --gate-learning-rate 1e-4)

# E1: the paper's loop, LoRA only
.venv/bin/python -u run_moe_experiment.py --arm e1_lora --stage loop --output out/moex/loop/e1_lora --nn-name-prefix xsi-loop-e1 "${LOOP[@]}" --gate-spec none --train lora
# E2a: gate only, native copy (control)
.venv/bin/python -u run_moe_experiment.py --arm e2a_gate_native --stage loop --output out/moex/loop/e2a_gate_native --nn-name-prefix xsi-loop-e2a "${LOOP[@]}" "${GATE[@]}" --gate-spec native --train gate
# E2b: gate only, cat06
.venv/bin/python -u run_moe_experiment.py --arm e2b_gate_cat06 --stage loop --output out/moex/loop/e2b_gate_cat06 --nn-name-prefix xsi-loop-e2b "${LOOP[@]}" "${GATE[@]}" --gate-spec catalog:06-low-rank-gelu --train gate
# E3: LoRA + cat06
.venv/bin/python -u run_moe_experiment.py --arm e3_lora_cat06 --stage loop --output out/moex/loop/e3_lora_cat06 --nn-name-prefix xsi-loop-e3 "${LOOP[@]}" "${GATE[@]}" --gate-spec catalog:06-low-rank-gelu --train lora+gate
```

The `--dataset` and `--lora-lr` values wait on the decisions above.

## How to continue

A new session can continue from this report and the files on the workstation; these are the things the sections above do not spell out.

1. **Refresh the numbers.** The tables here are from 2026-11-23 around 13:00. Run `.venv/bin/python moe_experiments/analyze.py --root out/moex` for `report.md` (it still has the pairing bug in step 2) and `PYTHONPATH=$PWD .venv/bin/python moe_experiments/export_models.py` for `out/moex/models.json`, the file behind the dashboard; upload it to the dashboard again to update the charts.
2. **Fix the analysis pairing.** In `moe_experiments/analyze.py`, function `_values`, key each row by `(row["gen_seed"], row["slot"])` instead of `(row["gen_seed"], row["source_nn"])`. The corrected output of 2026-11-23 is saved as `out/moex/report_slotpaired_20261123.md`.
3. **Add `--lora-targets attention`.** `_inject_lora` in `moe_cycle/experiment.py` now targets all 67 `nn.Linear` layers except the routers and `lm_head`. With `attention`, keep only modules under `self_attn` named `q_proj`, `k_proj`, `v_proj` or `out_proj`; filter on `self_attn`, because the conv layers also have an `out_proj`.
4. **Add `--db-seed-prompts`.** `_measure_cv_epoch` in `moe_cycle/epochs.py` passes `legacy_prompt_selection=not pinned`. The new option calls `nn_gen` with `legacy_prompt_selection=False` while `NNGPT_PIN_SEEDS=0`, so upstream `pin_generation_seeds` draws new references from the database every epoch. `--generation-nn-prefixes` plus the run's own prefix decide the pool, so the run's new models can become references.
5. **Turn feedback on.** Run E1 to E4 with `NNGPT_EVAL_SAVE_TO_DB=1`. Each run's models then land in LEMUR under its own `--nn-name-prefix` (`xsi-...`), and training picks them up through `--sft-nn-prefixes` plus that prefix. They stay in `db/ab.nn.db` until deleted by prefix.
6. **Build E4.** For each candidate: the LLM writes a gate from the history of gates and scores (`Gate_proposal.json` prompt); it is installed in layers 16 to 23; the E3 inner loop runs a fixed number of epochs with feedback; the score is the mean accuracy of the last epochs; the best gate stays installed and seeds the next; every 3 candidates the LLM is fine-tuned on worse-to-better gate pairs. This needs the outer loop in `moe_cycle/search.py` to call the LoRA loop of `moe_cycle/experiment.py`. Not built.
7. **Decisions you made so far (2026-11-21 to 2026-11-23):**
   - Judge results by the mean accuracy of the generated models, not by the working-model rate.
   - Run gate-only experiments without keep-best, to see what gate training does by itself.
   - Do not stop the running queue (s3, then s4).
   - Use more data than the paper (24 or more models per epoch) and 22 epochs.
   - Explain results in plain language.
8. **Saved from `/tmp` on 2026-11-23** (anything still in `/tmp` is lost on a reboot): the corrected report (above), the export script (`moe_experiments/export_models.py`) and the old queue scripts (`out/moex/archive/old_kilo_queue/`: `dispatch.sh`, `gpu-arms2.sh`, `dispatch.log`).

## Where everything is

Code is on GitHub, results and logs are on the workstation, and the charts are on the dashboard.

| What | Where |
| --- | --- |
| Branch | [feature/moe-controlled-experiments](https://github.com/atincuzun/nn-gpt/tree/feature/moe-controlled-experiments), commit b34f702c3638, based on `feature/moe-gate-experiment` at 5a79cfed2 |
| Repo on the workstation | `~/dev_nngpt/nn-gpt` on 10.85.13.57 |
| Results | `out/moex/`: `report.md`, `arms.csv`, `slots.csv`, `dispatch_status.json`, `seed_prompts.json`, and one folder per run under `<stage>/<run>/` |
| Logs | `logs/moex/dispatch.log` and `logs/moex/<stage>/<run>.log` |
| Corrected contrasts | `out/moex/report_slotpaired_20261123.md` (saved copy of the scratch run) |
| Charts | [MoE Gate Study Accuracy](https://claude.ai/artifact/96JTy5C7CvhkPqZPjEXrwx): mean accuracy per epoch for s0 to s3, data as of 2026-11-23 12:52, made by moe\_experiments/export\_models.py |
| Paper source | `D:\rescue_O\channel_optimization_paper\extra_report_channel_optimization\latex_source\samplepaper.tex` |
| Paper launch script | `ab/gpt/act/tune/code_7B_olympic_channel_alter.py` |
| Channel prompts | `ab/gpt/conf/prompt/train/NN_gen_train_channel.json`, `ab/gpt/conf/prompt/test/NN_gen_test_channel.json` |
| Earlier gate-cycle results | `gate_library/arm_b`, `logs/arm_b_20261121_140337.log`, `out/moex/archive/old_kilo_queue/dispatch.sh` |
| transformers overlay | `~/dev_nngpt/overlays/transformers-5.17` |
| Model snapshot | `~/.cache/huggingface/hub/models--LiquidAI--LFM2.5-8B-A1B/snapshots/b01e354a56ff3d155b36e50557817761e9db50c0` |

A Markdown copy of this report, exported on 2026-11-23, is in the repo at `moe_experiments/STATUS_REPORT.md` on the branch above; this doc is the live version and changes after that copy are not in it.
