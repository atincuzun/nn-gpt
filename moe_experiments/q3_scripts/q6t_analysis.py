"""q6t: gate training with float32 master weights vs the untrained original router (read-only).

3 gates x 4 settings x 3 repeats on q4t's CV prompts. Repeat r0/r1 use the seeds of q4t
r0/r1, r2 those of q4c r2, so every run pairs with the untrained-router run of the same
seeds (q4t/router_untrained_r0, r1; q4c/router_untrained_r2). The bf16 runs of the same
seeds (q4t/q4c *_lowlr, *_cur, *_ownfix) are shown for comparison.
Fixed before any q6t result: the setting with the highest mean paired difference to the
untrained router over its 9 runs (3 gates x 3 repeats) is the gate training of the next
stages.

    python3 moe_experiments/q3_scripts/q6t_analysis.py
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path("out/gatex")
GATES = {"router": "original router", "llm_6412": "LLM-designed 6412", "hw09": "hand-written 09"}
SETTINGS = {"m5": "fp32, lr 1e-5, NN_gen", "m4": "fp32, lr 1e-4, NN_gen",
            "m5own": "fp32, lr 1e-5, own CV models", "m4own": "fp32, lr 1e-4, own CV models"}
# bf16 runs of the same seeds (before the fix), where they exist
BF16 = {"m5": "lowlr", "m4": "cur", "m4own": "own"}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def measurement(stage, run):
    for rec in (ROOT / stage / run / "gate_store").glob("*/record.json"):
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("running") or r.get("kind") != "seed":
            continue
        s = r.get("score") or {}
        if s.get("n_attempted"):
            return s.get("mean_of_epoch_yields"), s.get("success_rate"), s.get("mean_of_epoch_means")
    return None


def old_stage(rep):
    return "q4t" if rep < 2 else "q4c"


untrained = {rep: measurement(old_stage(rep), f"router_untrained_r{rep}") for rep in range(3)}
print("untrained original router (reference):",
      ", ".join(f"r{rep} {m[0]:.3f}" if m else f"r{rep} missing" for rep, m in untrained.items()))
print()


def fmt(m):
    return f"{m[0]:.3f} ({m[1]:.0%} work, acc {m[2]:.3f})" if m else "pending"


summary = {}
for setting, label in SETTINGS.items():
    print(f"### {label}")
    print("| gate | r0 | r1 | r2 | mean | bf16 run, same seeds (mean) |")
    print("|---|---|---|---|---|---|")
    diffs = []
    for gate, name in GATES.items():
        runs = [measurement("q6t", f"{gate}_{setting}_r{rep}") for rep in range(3)]
        done = [m[0] for m in runs if m]
        old = None
        if setting in BF16:
            suffix = BF16[setting]
            olds = []
            for rep in range(3):
                stage = old_stage(rep)
                if stage == "q4c" and not (gate in ("router", "llm_6412") and suffix == "lowlr"):
                    continue
                m = measurement(stage, f"{gate}_{suffix}_r{rep}")
                if m:
                    olds.append(m[0])
            old = f"{st.mean(olds):.3f} (n={len(olds)})" if olds else "-"
        mean_cell = f"{st.mean(done):.3f}" if done else "-"
        print(f"| {name} | " + " | ".join(fmt(m) for m in runs) + f" | {mean_cell} | {old or '-'} |")
        diffs += [m[0] - untrained[rep][0] for rep, m in enumerate(runs) if m and untrained[rep]]
    if len(diffs) >= 2:
        mean, sd = st.mean(diffs), st.stdev(diffs)
        half = T95[len(diffs) - 1] * sd / len(diffs) ** 0.5
        summary[setting] = (mean, len(diffs))
        print(f"\npaired difference to the untrained router: mean {mean:+.3f}, 95 % interval "
              f"[{mean - half:+.3f}, {mean + half:+.3f}], {sum(d > 0 for d in diffs)} of {len(diffs)} higher\n")
    else:
        print(f"\n{len(diffs)} paired run(s) so far\n")

complete = {s: v for s, v in summary.items() if v[1] == 9}
if len(complete) == len(SETTINGS):
    best = max(complete, key=lambda s: complete[s][0])
    print(f"Rule fixed before the results: best setting = {SETTINGS[best]} "
          f"(mean paired difference {complete[best][0]:+.3f} over 9 runs)")
else:
    print("Decision at 9 runs per setting; so far:",
          {SETTINGS[s]: f"{v[0]:+.3f} (n={v[1]})" for s, v in summary.items()})
