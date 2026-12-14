# Gate self-improvement loop — design, decisions, persistence

Status: 2026-12-14. Branch `feature/moe-gate-experiment`, uncommitted. Companion
code: `moe_cycle/gate_lemur.py`, `ab/gpt/conf/prompt/train/Gate_improve.json`,
`moe_experiments/gatex.py` (stages `q3s`, `q3`, `v1`), tests `test/test_gate_lemur.py`.

## 1. Goal

An LLM improves its own architecture: it writes new **gates** (the MoE routers inside
itself), the gates replace its own routers, and the measure of a gate is how good the
**CV models** the LLM then writes are. Over many rounds the LLM should learn to design
better gates for itself.

## 2. Terms

| term | meaning |
|---|---|
| **LLM** | the language model being improved (LFM2.5-8B-A1B with the NN adapter merged in bf16, loaded 4-bit NF4) |
| **gate** | a router module inside the LLM (layers 16–23 here); the part that is replaced and improved |
| **CV model** | an image classifier the LLM writes as Python code; trained 1 epoch on CIFAR-10; *valid* if it trains and gets an accuracy |
| **inner loop** | scoring one gate: install it in the LLM (frozen LLM), train only the gate (150 steps), let the LLM write N CV models (N = 30), train them, score = **yield** = mean CV accuracy with failed CV models counted as 0 |
| **outer loop** | improving gate design: the LLM writes gate code → inner loop scores it → gate + score saved to LEMUR → the LLM is fine-tuned (LoRA) on pairs of gates from LEMUR ("gate A scored X → gate B scored Y > X") → the LLM designs again |
| **q1 CV loop** | separate experiment: the LLM's existing router (or a QLoRA adapter) tuned on the LLM's own successful CV models |

## 3. The design mirrors nn-gpt's CV improvement loop

| nn-gpt CV loop | gate loop |
|---|---|
| CV models + statistics in LEMUR | gates + statistics in LEMUR, task `moe-gate` |
| NNGenPrompt pulls (worse → better) CV-model pairs from LEMUR, driven by a prompt config | the same query (`NNGenPrompt._build_sql_conf` + `lemur.data`), driven by `Gate_improve.json` |
| Tune.py fine-tunes the LLM (LoRA) | the outer loop fine-tunes the LLM (QLoRA, plain LoRA, never DoRA) |
| NNEval scores a generated CV model | the inner loop scores a gate, using NNEval on the CV models written through it |
| nn-dataset saves a CV model if `good()`: accuracy > 1.2 × chance | a gate is saved if its yield passes the same `good()` (CIFAR-10: > 0.12) |

The 50 hand-designed gates (`moe_cycle/gate_catalog.py`) are **bootstrap data only**:
the LLM learns from volume, and the catalog is a first source of scored gates. With
only a few gates the outer loop collapses into copies; this was observed (q2 below).

## 4. Decisions (agreed 2026-12-14)

**A. Designer adapter during scoring — `--gate-scoring-adapters off|frozen`.**
The same LLM designs gates and writes the CV models that score them. A gate's score
is therefore a fact about the gate *and* the LLM writing through it (unlike a CV
model's accuracy, which does not depend on who wrote it).
- `off` (default, recommended): the outer-loop LoRA is disabled for everything that
  measures a gate (install check, gate training, CV generation). Every gate is scored by
  the same frozen base LLM, so all scores stay comparable and the data can grow to
  thousands. No re-match of the incumbent is needed after a fine-tuning round.
- `frozen` (the alternative, kept for experiments): the outer-loop LoRA stays active,
  untrained, while gates are scored. The scorer changes with every fine-tuning round,
  so pairs are formed on all conditions *except* the scorer.
- Observed in q2 keepbest_sft: after 30 fine-tuning steps on a single gate pair, re-scoring
  gate 01 raised its valid CV models from 18/40 to 32/40 (yield 0.274 → 0.448).
  **Correction (2026-12-14):** this run also had the trainer's leftover autocast forward
  wrapper (below), so the jump cannot be attributed to the LoRA alone; it shows that
  *something* left by fine-tuning changes scoring, not how much the LoRA itself does.
- **Trainer side effect found 2026-12-14:** HF Trainer/Accelerate replaces the model's
  `forward` with an autocast (mixed-precision) wrapper during training and never removes
  it. Afterwards every call through the LLM runs under autocast, which flips MoE expert
  choices: with the adapter disabled the LLM differed from its pre-fine-tuning output by
  3.28 logits; with the wrapper removed, by 0.0. The smoke test caught it: every gate
  installed after a fine-tuning round failed the step-zero check.
  Fix: `phase_b.strip_training_wrappers` after every fine-tuning round, then
  `phase_b_runner._after_sft_checks`. Under `off` the adapter-disabled LLM must reproduce
  its setup output exactly, or the run stops (`ScorerChangedError`). Under `frozen` the
  reference output is re-taken, because there the scorer changes on purpose.
- A persisted outer-loop adapter is *loaded*, not merged, under `off`
  (`phase_b.load_proposer_adapter`); merging would change the scorer.

**B. Gate score = yield** (`--gate-score-objective yield`); saved with nn-dataset's 1.2×
rule (`lemur_pairs.passes_floor` → `ab.nn.util.Util.good`). Open question: since only
the gate changes, improvements may be small; the 1.2× floor stays for now and will be
reviewed on the bank's score distribution.

**C. The 9 old `moe-gate` rows in LEMUR were smoke tests** (1 CV model, 1 training step);
deleted on 2026-12-14 after a backup (`db/ab.nn.db.backup-pre-gate-smoke-delete-20261214`).

**D. One fixed set of scoring conditions for now; conditions stored with every gate.**
- LEMUR's join can only require equal task/dataset/metric/epoch
  (`epoch` = CV training epochs). The other conditions are matched after the query by
  a fingerprint in prm (`gate_conditions_fingerprint`; `..._without_scorer` for frozen mode).
- The stored gate code starts with a comment block of the conditions
  (`gate_lemur.conditions_header`): base model identity, quantization, scoring LLM
  (adapter mode + version), gate layers/top-k/init, gate training (steps, lr, seed, the
  exact training data file by hash), CV assessment (N CV models, prompt file by hash,
  sampling, seed), CV training (dataset, epochs, fixed hyperparameters), score rule.
- Excluded on purpose: results, timestamps, run ids (so the same gate under the same
  conditions is one LEMUR network with several stat rows), library versions (prm only),
  and **random seeds**: like nn-dataset (which stores no seed and keeps many runs of a CV
  model as stat rows), every measurement is one random sample; its seeds go to prm
  (`gate_seed`, `gate_eval_seed`). Decided 2026-12-14.
- `router.init` records where a measured gate starts: `native-copy`, or
  `inherit:<code>:<weights>` under stacking. prm carries four fingerprints (full; without the
  scorer; without the start gate; without both) so each mode pairs on what it should.
- The header is stripped from every prompt, so the LLM learns architectures, not condition text.

Other agreed values: 30 CV models per gate; 18 gate designs per outer cycle (15–20 asked).

## 5. Gate persistence

Question: does a better gate *stay* in the LLM? Three separate things a persisted gate
can be used for:

1. **Writing CV models** — the LLM uses the persisted gate for its real work (the goal).
2. **Designing the next gate** — the persisted gate is inside the LLM while it writes
   the next gate's code (the designer is the improved LLM).
3. **Starting point of new gates** — in the inner loop, a new gate inherits the persisted
   gate's trained weights and must reproduce its output at step zero, then trains further;
   improvements stack.

Point 2 changes *who designs*; point 3 changes *where a new gate starts*.
Points 1 and 2 leave inner-loop scores comparable, because a scored gate replaces
whatever gate sits in layers 16–23 and starts from the original router. Point 3 changes the
starting point at every promotion, so scores taken from different starting gates are not
comparable, and the bank (all started from the original router) cannot be paired with them.

**Promotion with confirmation** (proposed, not implemented): the rule for *when* a gate
becomes persisted. After each outer cycle, the cycle's best gate is re-scored in the inner
loop; it is persisted only if its mean beats the current persisted gate's mean. This
guards against noise: gate 02 scored 12/40 valid CV models in one inner loop and 4/40 in
another under identical conditions.

### What exists in the code today

| | point 1 | point 2 | point 3 | selection |
|---|---|---|---|---|
| `--gate-author best` | — | yes | — | best single score in the run's local store |
| `--gate-carry-forward best` (q2 keepbest_sft) | — | yes | yes (weights by parameter name, step-zero check, inherit prompt) | best single score in the run's local store; elitist |
| q3 loops as configured | final exam only | no (`--gate-author native`) | no | — |
| `--gate-weights` (experiment) | yes (re-measures a stored gate) | — | — | manual |

**Implemented 2026-12-14** (`moe_cycle/gate_persist.py`, tests `test/test_gate_persist.py`):
`--gate-persist none|design|stack` with `--gate-confirm-repeats` (default 2).
- The initial persisted gate is the original router (the baseline gate: native weights,
  retrained like any candidate), measured 1 + repeats times.
- After each cycle the cycle's best gate is re-measured with new seeds and promoted only
  if its mean is strictly higher than the persisted gate's mean.
- `design` = points 1+2 (the LLM designs, and is fine-tuned, with the persisted gate
  installed; new gates start from the original router). `stack` = points 1+2+3 (new gates
  inherit the persisted gate's trained weights; pairs ignore the start gate).
- State: `<gate_store>/persisted_gate.json` (history of promotions and rejections); the
  persisted gate's code + weights are exported to `<run>/persisted_gate/` (point 1: load
  with `--gate-spec file:... --gate-weights ...`).
- Promotion candidates are the arm's own designs (not bank gates).

**Resilience** (same date): a restarted run resumes from its gate store (finished
candidates, finished seed gates, finished cycle boundaries and SFT batches in
`outer_progress.json`), so gatex's retry of a crashed arm continues instead of starting
over; seed gates are tracked by name, not gate number. The queue survives report errors.

## 6. Experiments

- **q1 CV loop** (done 2026-12-13). New, distinct valid CV models on 40 held-out prompts,
  rounds 1–3: frozen 33, native router tuned 47, catalog-02 router tuned 33, QLoRA 27.
  QLoRA's 33/40 in round 3 was mostly copies of its training CV models.
- **q2** (stopped 2026-12-14; not aligned with this design): 2 catalog gates, local-folder
  pairs, adapter active during scoring. Lessons: designer adapter changes scoring (§4 A);
  with 1–2 pairs the LLM re-emits the same gate (rejected as duplicates); 0/10 gates
  designed by the untuned LLM were valid code.
- **q3s smoke** (database copy): bank of 2 gates saved with conditions header and
  fingerprint; outer-loop fine-tuning pulled its pair from LEMUR in both modes.
- **q3** (queued): bank = all 50 catalog gates, inner loop each, saved to LEMUR; outer loops
  `loop_off` and `loop_frozen`, each 3 cycles × 18 gate designs, fine-tuning on LEMUR pairs
  at the start and between cycles; each loop only uses the bank + its own gates
  (`--gate-lemur-sources`) so the two are comparable.
- **v1 final exam**: the LLM with the original router vs the LLM with the best gates, on 48
  prompts never used anywhere else.

### Experiment plan (approved 2026-12-14; `gatex.py` stages `q3`, `x3`; smoke `q3s`, `x3s`)

| # | question | arms | decides |
|---|---|---|---|
| E0 | does gate design matter? | `q3/bank`: inner loop on the 50 catalog gates | spread of scores vs E1 noise |
| E1 | how noisy is one inner-loop score? | `q3/noise_r0..2`: baseline + 5 bank gates (lowest..highest) re-measured with seeds 42/5234, 1042/6234, 2042/7234 | noise level; offline: does single-score selection pick wrong winners |
| E2 | does the LLM learn to design better gates? | `loop_nosft` (L0, no fine-tuning) vs `loop_off` (L1) | valid-design rate, scores vs bank (mean, best, > bank median), cycle-to-cycle trend |
| E3 | designer adapter off or frozen while scoring? | `loop_frozen` (L2) vs L1 | final exam (neutral judge) |
| E4 | persistence | `loop_persist` (L3: points 1+2), `loop_stack` (L4: 1+2+3) vs L1 | per-cycle improvement, final exam of the persisted LLM |
| E5 | which LLM is best? | `x3`: original LLM; original router retrained; best bank gate; best gate of L0, L1, L2; persisted gates of L3, L4; q1 tuned router — 48 V prompts × 3 seeds, novelty-aware | the answer |
| later | data volume; replicate seeds of L0/L1 | — | — |

Every loop is 3 cycles × 18 designs and trains only on the bank, the noise re-measures and
its own gates. Offline from E0/E1: cheap proxy (gate training loss vs score), score choice
(yield vs mean vs new-CV-model yield), the 1.2× floor.

Order: full smoke of every arm at small size on a database copy (`q3s`, `x3s`, checked by
`logs/gatex/verify_q3s_full.py`), then the real runs (`logs/gatex/chain_q3full.sh`).

What the results answer: does gate design change the inner-loop score by more than noise
(bank)? Does fine-tuning on the bank make the LLM's gate designs valid? Do new gates beat
the bank's mean, then its best, and does each cycle beat the previous one (outer loops)? Does
the best gate still help on unseen prompts (v1)?

Open items: measuring the noise directly (re-score a few bank gates); a novelty-aware
score (a gate should not win by making the LLM copy safe CV models, as QLoRA did in q1);
a cheap proxy (does a gate's inner-loop training loss predict its score?) for screening
many more gates.

## 7. Integration points for merging into nn-gpt

| piece | where now | merge target |
|---|---|---|
| gate pair retrieval | `gate_lemur.lemur_gate_rows` (calls `NNGenPrompt._build_sql_conf` + `lemur.data`) | NNGenPrompt with `Gate_improve.json`, once the gate prompt template moves into the JSON |
| condition matching | post-filter on prm fingerprint | nn-dataset `JoinConf` matching on prm values |
| gate formatting | `gate_prompt.gate_sft_examples` (same text as proposals) | prompt template in `Gate_improve.json` |
| gate saving | `gate_lemur.save_scored_gate` → nn-dataset `save_nn` behind `good()` | same, or nn-dataset `save_results` |
| fine-tuning | `phase_b.train_proposer` (nn-gpt `LoRA` class) | Tune.py |
| CV pair data for gate training | local manifest of LEMUR rows (`lemur_pairs.py`, frozen snapshot) | NNGenPrompt query (kept as a fixed snapshot for now, because a growing database would change the gate-training data, i.e. the scoring conditions) |
