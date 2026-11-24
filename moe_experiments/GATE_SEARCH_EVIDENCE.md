# Can the LLM design a gate that produces better vision models?

**Evidence cut: 2026-11-23, 13:18 UTC.** The generated vision models are the product. Their measured accuracies also tell the LLM which gate designs were useful. The only **architecture** to change is the router in selected LLM layers. Learning new weights inside that router, and optionally learning to write gates with a LoRA adapter, are separate operations.

**Finding:** a prewritten gate called `cat06` scored better than the trained original router across three rounds on the score defined below. It produced more models that worked. Its advantage was small by the last round. We have not yet tested whether successive **batches of LLM-written gates** produce repeatable gains. This report separates what ran from what is proposed. No training was launched or stopped to produce it.

## The score to use

Give each scheduled **vision-model request** one result. If the generated model trains and gets an accuracy, use that accuracy. If the LLM produces no usable model, use zero for this score. Keep its status as a failure, not as a measured 0% accuracy. A machine outage is different: rerun the same request with the same seed or mark the experiment incomplete; do not call it a bad model.

| Example, not measured data | Requests | Models scored | Mean of models scored | Score per request |
|---|---:|---:|---:|---:|
| Original gate, before training | 50 | 35 | 20% | `35 x 0.20 / 50 = 14.0%` |
| Original gate, after first training round | 50 | 37 | 25% | `37 x 0.25 / 50 = 18.5%` |
| Original gate, after tenth training round | 50 | 42 | 30% | `42 x 0.30 / 50 = 25.2%` |

**Gate score over training = sum of the measured accuracies in rounds 1 to 10 / 500 scheduled requests.** Equivalently, add `number scored x mean accuracy of those scored` from **every** round, then divide by 500. The three example rows alone cannot determine the ten-round result. We recommend keeping the **before-training** row separate: 50 baseline requests plus 500 after training means 550 requests, but only 500 in the primary score. If the baseline is included, divide by 550 and give that score a different name.

Always show three numbers: **score per request**, **how many worked / how many asked**, and **mean accuracy among those that worked**. Two gates can tie on the first number for different reasons. Also report the **last-round** score separately: the best gate over its training life need not be the best gate to use at the end.

## What already ran

The controlled runs used LFM2.5-8B-A1B, 24 fixed reference models per round, general model-code improvement on CIFAR-10, and one image-training epoch per usable model. The modified routers were in layers 16 to 23. This is **not** the [channel paper's](https://arxiv.org/abs/2601.08517) narrower CIFAR-100 task. The repo's [channel launcher](../ab/gpt/act/tune/code_7B_olympic_channel_alter.py) names the train/test channel prompts; the controlled runs used `NN_gen.json` instead.

| Run | What it actually tested | Scored / asked | Mean if scored | Score per request |
|---|---|---:|---:|---:|
| `s0/frozen` | Original router, no training, four measurements | 25/96 | 47.90% | 12.47% |
| `s0/frozen_repeat` | Repeat of the first frozen measurement | 6/24 | 49.34% | 12.34% |
| `s0/constant` | Broken routing check | 0/24 | Not defined | 0.00% |
| `s0/noise_0.05`, `0.2`, `1.0` | Three noise settings, in that order | 3/24; 5/24; 3/24 | 40.17%; 49.90%; 37.57% | 5.02%; 10.40%; 4.70% |
| `s1/native` | Train original gate design | 23/72 | 42.81% | 13.68% |
| `s1/cat01` | Train prewritten gate 01 | 27/72 | 43.96% | 16.48% |
| `s1/cat05` | Train prewritten gate 05 | 35/72 | 42.76% | 20.79% |
| `s1/cat06` | Train prewritten gate 06 | 39/72 | 42.94% | 23.26% |
| `s1/cat08`, `cat12`, `cat14` | Three other prewritten gates | 22/72; 15/72; 19/72 | 39.31%; 34.11%; 41.01% | 12.01%; 7.11%; 10.82% |
| `s1/native_lr1e-3`, `cat01_lr1e-3` | Higher learning rate | 25/72; 5/72 | 44.12%; 41.26% | 15.32%; 2.87% |
| `s2/lora` | Teach LLM to write vision code; original gate frozen | 31/72 | 40.57% | 17.47% |
| `s2/lora_native` | Same teaching plus train original gate | 30/72 | 46.99% | 19.58% |
| `s2/lora_best` | Same teaching plus train `cat06` from the start | 25/72 | 45.35% | 15.75% |
| `s2/lora_second` | Same teaching plus train `cat01` from the start | 8/72 | 37.65% | 4.18% |
| `s3/frozen` | Repeat frozen measurements with new seeds | 22/96 | 51.52% | 11.81% |
| `s3/native` **partial** | Repeat trainable original gate; only rounds 1 and 2 in this cut | 17/48 | 42.77% | 15.15% |
| `s4` | Queued outer search, not a measured result in this cut | 0 requests | Not available | Not available |

At this cut: **54 recorded rounds, 1,296 vision-model requests, 1,059 slots with an extracted code hash, 385 scored models.** The [earlier overview CSV](../out/moex/run_overview_20261123_1231Z.csv) is also correct for **12:31**; the difference is one more recorded `s3/native` round. Do not compare a partial two-round mean with a final three-round mean as if they had the same budget.

**The trajectory matters.** The gate-only score per request in rounds 1, 2, 3 was **11.05%, 10.49%, 19.49%** for native versus **26.11%, 23.49%, 20.19%** for `cat06`. The pooled advantage was **+9.58 percentage points** (descriptive prompt-paired 95% interval +4.34 to +14.75). The last-round advantage was **+0.69 points** (interval -11.25 to +12.39). On the 16 requests where both produced a scored model, `cat06` was **1.36 points lower** on average, with an interval spanning zero. These intervals resample prompts, not independently repeated searches. With vision-code LoRA, `cat06` scored **3.83 points below** the trained original gate per request. Neither result establishes that an LLM discovered a better architecture.

**The older A-D pilots were a different experiment.** A/C planned 10 vision requests for each of two prewritten gates; B/D planned one request per gate and four candidate slots per launch. A/B used the best example as the gate prompt, C/D a pair. They used layer 23, one inner round, requested 20 gate updates, and measured **before** the updates. The early [A log](../logs/arms_a_20261121_110931.log) records 0/10 for each of its two gates; the corresponding C log ends before a score. Across later launches, [B](../gate_library/arm_b/) holds four scored prewritten gates and [D](../gate_library/arm_d/) two. All six saved CV source files have the same SHA-256 prefix, `cc9751d6355f262d`, yet scored 64.73% to 68.20%. That spread is not evidence of better generated code. The old launcher also *listed* a ten-round run and a 25-candidate run; the [driver log](../out/moex/archive/old_kilo_queue/dispatch.log) is not evidence they finished.

## Where the current loop differs

| Your intended experiment | What is implemented in these runs |
|---|---|
| Measure the original before training and trace it over ten trained rounds. | `s0/frozen` measures the original **without** updating it. `s1/native` is the three-round **trained** original. Neither is a ten-round control. In `s1` there are 100 gate updates and 24 requests per round. The gate learns from saved vision-code examples; the image score is a measurement, not its training loss. |
| Score every requested vision model, including failures. | The [fixed-gate runner](../moe_cycle/experiment.py#L328-L345) already records the right per-round number as `yield_accuracy`. But the [outer scorer](../moe_cycle/gate_store.py#L223-L250) averages **only the valid-model means of nonempty rounds**. That is a different objective. The [gate-pair builder](../moe_cycle/gate_pairs.py#L66-L94) also uses the stored outer score for LoRA teaching. Fix selection **and** teaching together; version the score instead of relabeling old records. |
| Propose a whole batch from gate 63, compare all children, then change the parent and train LoRA. | [Queued `s4`](dispatch.py#L249-L265) has 10 candidates **total**, 2 prewritten, 1 inner round, 400 gate updates and 24 CV requests per candidate. The [search](../moe_cycle/search.py#L287-L328) considers winners as it goes; SFT arms attempt LoRA after candidates 3, 6 and 9 and may retest a winner. There is no boundary that freezes the parent for a group of 100. Increasing `--gate-candidates` alone will not create that experiment. |
| Distinguish the effect of the router from the effect of a better LLM. | `s2` LoRA learns **vision code**. Outer `s4` LoRA learns **gate code**, with a trained winning gate installed and frozen when available. Only the adapter learns in this step, not every original LLM weight. If it stays on during CV writing, a gain can come from the gate, the adapter, or their combination. |

## The experiment to run next

**Use independent batches.** Save the parent gate code, its exact trained weights, the proposer adapter, and the starting training data. Use that same saved state to **write all the proposals in that batch before revealing any child scores**. Evaluate children in any order. If 63 wins, it becomes the parent of the whole next batch. If none beats 63 on confirmation, keep 63. A later winner such as 269 can replace it. LoRA can still learn at the end of an unsuccessful batch from reliable lower/higher pairs among its children; log a skipped update if none qualify. Nothing changes halfway through the proposal batch.

| Experiment | Change only this | What it answers |
|---|---|---|
| **1. Native trajectory and repeatability** | Run the frozen original, an equally trained original, and `cat06` on the same inputs. Start with a small panel; repeat with independent training seeds. Use separate before-training and after-training measurements. | Can we reproduce a gain, and how much does an unchanged gate's score vary? This sets the noise floor before choosing among 100 candidates. |
| **2. Does changing gate design help?** | Compare (a) continuing to train the parent **without** redesign, (b) random valid gate changes from the allowed design space without a learned proposer, and (c) gates written by the LLM. Conditions (b) and (c) get equal proposal, training and CV budgets and the same selection rule. Keep vision-writing LoRA fixed. Include an equally sized prewritten gate. | Does gate design beat simply training longer, trying many gates, or using a larger router? |
| **3. Does inheriting weights help?** | For the **same child source code**, train a copy from the original router and a copy from the parent's matching weights. Give both the same examples, updates and tests. New parameters start fresh. Include the unchanged parent trained for those additional steps. | Does the design work from scratch? Does keeping trained numbers give an additional benefit? |
| **4. Which data should train a gate?** | Compare three rules: **fixed** saved examples; **own** new scored training examples available to that child next inner round; **shared** new examples pooled and released only to the next outer batch. Use the same initial data, update count and token budget. Use private data stores per condition. | Does feedback help, and does a gate benefit more from its own results or from the batch's? The shared rule needs at least two outer batches to test. |
| **5. What does outer LoRA add?** | Compare **no gate-writing SFT**, **SFT for gate proposals only** (fixed adapter for all CV writing), and **SFT on for both gate proposals and CV writing**. Use the same initial checkpoint and budgets. For finalists, test original vs winning gate with old vs updated adapter, all four combinations. | Did the gate improve, did the CV writer improve, or did they improve together? The four final swaps diagnose the mechanism; repeat complete searches to compare the policies. |
| **6. Can it keep improving?** | At predeclared, equal compute checkpoints, compare the full batch loop with the unchanged-design and random-search controls. Also run the LLM search without gate-score feedback. Record all proposed scores, not just the record holder. | Does a learned proposer write better batches and do the retained gates produce better CV models on unseen inputs? |

Run **all three** data rules and **both** starting-weight rules in small paired studies; do not just pick the one that sounds best. Use the same parent snapshots and proposal lists when isolating an individual choice. Check interactions on the promising conditions, then repeat the chosen full loop with fresh seeds. For the first comparison, fixing the CV skeleton and allowing only channel edits reduces unrelated code failures. Run a separate confirmation on the open CV-code task for the broader claim. Do not mix CIFAR-10 and CIFAR-100 scores in one ranking.

**Budget:** a pilot of 2 batches x 4 child gates x 2 trained rounds x 12 CV requests is **192 child requests per condition**, before controls and confirmation. This checks the mechanics; it is not enough to declare success. The proposed full batch of 100 x 10 x 50 is **50,000 child requests** before controls, before-training measurements or repeats. The median observed measurement of 24 requests was 42.2 minutes over the 54 rounds above. At that throughput, 50,000 would take about **61 days of sequential measurement alone**. This is a rough scale estimate, not a timing guarantee. Fix the final budget and number of independent searches using pilot variance and available hardware before doing the large run.

## How to trust a winner

1. **Freeze the inputs, not just a seed number.** Save the exact prompt IDs, source code, training examples, order, sampling seeds, and seeds actually received by each image-training worker. The first `s1` training round used 380 examples for native and 395 for `cat06`, both for 100 updates. They also had 524,288 vs 9,048,064 trainable gate parameters. In the frozen repeat, 17 saved CV sources matched exactly but all six jointly scored accuracies differed. Do not count repeated prompts or image models as independent search runs.
2. **Separate discovery, confirmation and final test.** Score children on discovery prompts. Compare shortlisted children with the incumbent on fresh matched prompts, with the same vision-writing adapter. Keep a final set of prompt families and image examples unseen by training, selection and SFT. Use a validation split from the image training data during search; the current CIFAR-10 loader uses the official test images for scoring. Own/shared feedback may use discovery outputs, never confirmation or final-test outputs. Keep the test split and its transforms fixed.
3. **Retest the same quantity you selected.** If you select on the ten-round score, save the gate at **each round** and evaluate those checkpoints on new prompts, or rerun the whole ten-round trajectory. Testing only the last weights answers a different, still useful question. For later batches, compare with a native/unchanged gate given the same cumulative training budget, not just an old frozen score.
4. **Count every attempt.** Use a stable request ID (reference, repeat, round, generation seed), not the generated code hash or the possibly unknown source name. At this cut all 24 slots had consistent known references, but 237 rows lacked a source name. The [stock pairing](analyze.py#L78-L104) and [stage-1 selector](dispatch.py#L147-L174) can overwrite these rows. Also log invalid and duplicate **gate proposals** against the proposal budget. A rejected gate has no measured CV trajectory; do not manufacture 500 CV failures for it or silently draw unlimited replacements.
5. **Check the handoffs.** Fresh gates must match the original at step zero; inherited designs should reproduce the parent before training when function-preserving carry is intended. Log the pre-training output difference, which tensors matched and how many were fresh. After an outer LoRA update, remeasure native and incumbent with that same adapter and refresh the native reference used by the gate install check. Test this transition explicitly; an old reference is not evidence that a new design is broken.
6. **State what would change the conclusion.** Before final testing, set a useful gain (for example **2 percentage points per request**, illustrative), budgets and checkpoints. Report paired differences and intervals over independent searches and prompt families. A rising best *discovery* score is expected even by chance. A held-out gain against both trained native and equal-budget random search supports the claim; report whether it came from valid rate, accuracy, or both. If the upper bound rules out the chosen gain, report no useful advantage **for this setting**. A wide interval is inconclusive. No requirement that every single round improves.

## Data, weights and commands

Workstation: `10.85.13.57`; repo: `/home/atincuzun/dev_nngpt/nn-gpt`. All paths below are relative to that repo unless marked otherwise. The experiment implementation was introduced at `b34f702c3`; the reviewed checkout was `7cb2d242a` (only the earlier status report and export script were added between them).

| What | Existing location or proposed retention rule |
|---|---|
| Exact command, inputs and status for each modern run | `out/moex/<stage>/<run>/command.json` (full argument list); [example](../out/moex/s1/cat06/command.json). [Environment](dispatch.py#L329-L355), [seed manifest](../out/moex/seed_prompts.json), `logs/moex/<stage>/<run>.log` and [dispatch status](../out/moex/dispatch_status.json). New CV scores were **not** written to the shared `db/ab.nn.db`. |
| Raw statistics, code and failures | `out/moex/<stage>/<run>/experiment_result.json`, then `rounds/R*/synth_nn/B*/`: `full_output.txt`, `new_nn.py` when extracted, `eval_summary.json` when scored, and error details when present. The [slot-paired report](../out/moex/report_slotpaired_20261123.md) is useful for completed contrasts; `models.json` contains **only scored** models and cannot supply the all-request denominator. |
| Trained weights | `s0`-`s3`: under the run, `final_gate/{gate.py,gate_weights.pt,metadata.json}` for trained gates and `final_lora.pt` for trained LoRA. [Example gate](../out/moex/s1/cat06/final_gate/). `s2/lora_best` reused a design, not the `s1` weights. In `s4`, each trained gate's latest weights go under its run's `gate_store/<gate>/weights/`, and any learned proposer under `gate_store/proposer/adapter/`. These are not ten historical checkpoints. Recorded CV folders retain source and scores, not a trained vision checkpoint for each model. |
| Historical commands and outputs | Archived originals: [four-pilot launcher](../out/moex/archive/old_kilo_queue/gpu-arms2.sh), [later launcher](../out/moex/archive/old_kilo_queue/dispatch.sh), `logs/arms_*_20261121_110931.log`, `logs/arm_[bd]_20261121_140337.log`, `gate_library/arm_{b,d}/`, `gate_archive/`. The launchers are evidence only; **do not run them** on a working machine because they contain process-kill commands. Not all early output directories survive. |
| What to retain for the new batches | Hash the exact gate source; use a **separate ID for its trained state** (weights hash, parent, round, adapter version, data and seed). Identical code with different weights must not overwrite an earlier result. Keep raw proposals including rejections, versions of prompts, all CV attempts/scores/failures, per-epoch checkpoints and costs, LoRA teaching pairs, promotion decisions, and train/validation/test split manifests. Keep the CV weights for finalists if models are to be deployed. Back up the run tree plus adapter/model revisions outside the machine; `out/`, `logs/`, `gate_library/` and `gate_archive/` are Git-ignored. The gate archive alone omits CV-model folders. |

**Inspect commands without launching jobs.** From `~/dev_nngpt/nn-gpt`, the first command prints the exact shell-quoted invocation for each launched modern run; it does not execute those invocations. The second shows the existing `s4` plan. Neither is a command for the proposed 100-gate batch experiment.

```bash
.venv/bin/python -B -c 'import json,shlex; from pathlib import Path; [print(p.parent, shlex.join(json.loads(p.read_text())), sep="\n  ") for p in sorted(Path("out/moex").glob("s[0-4]/*/command.json"))]'
.venv/bin/python -B moe_experiments/dispatch.py --plan --stages s4
```

**Recalculate the evidence table**, including failures. This reads only complete measurement rounds and deliberately stops at this report's cut even if live work has since advanced:

```bash
.venv/bin/python -B - <<'PY'
import json
from pathlib import Path

root = Path('out/moex')
total_rounds = total_requests = total_scored = 0
for path in sorted(root.glob('s[0-3]/*/experiment_result.json')):
    arm = path.parent.relative_to(root).as_posix()
    if arm.startswith('s3/') and arm not in ('s3/frozen', 's3/native'):
        continue
    rounds = [r for r in json.loads(path.read_text())['rounds']
              if arm != 's3/native' or r['round'] <= 2]
    slots = [s for r in rounds for s in r['measurement']['slots']]
    assert all({s['slot'] for s in r['measurement']['slots']} == {f'B{i}' for i in range(24)}
               and len(r['measurement']['slots']) == 24 for r in rounds)
    scores = [s['accuracy'] for s in slots if s['status'] == 'measured' and s['accuracy'] is not None]
    mean = f'{100 * sum(scores) / len(scores):.2f}%' if scores else 'n/a'
    print(f'{arm:21s} {len(scores):2d}/{len(slots):2d}  if scored {mean:>6s}  per request {100 * sum(scores) / len(slots):.2f}%')
    total_rounds += len(rounds)
    total_requests += len(slots)
    total_scored += len(scores)
print('Rounds, requests, scored:', total_rounds, total_requests, total_scored)
PY
```

**Implementation boundary:** there is no verified launch command yet for the fixed-parent batch protocol. It needs the per-request outer score shared by selection and SFT, frozen batch parents, separate proposer/CV-writer adapter settings, isolated feedback data, and per-round checkpoints. Verify those on the pilot before scaling. The [earlier status report](STATUS_REPORT.md) documents the original study and the paper comparison; its valid-only mean is a secondary outcome under this revised protocol.
