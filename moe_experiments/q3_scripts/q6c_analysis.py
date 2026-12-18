"""q6c: LLM gate 6412 and hand-written 09 vs the original router, all trained with fp32 master
weights at lr 1e-5 on NN_gen (read-only).

Repeats r0..r2 from q6t (m5), r3..r6 from q6c; per repeat the same CV prompts and seeds for
all gates, and an untrained-router run with the same seeds (q4t r0/r1, q4c r2..r6).
Rule fixed before any q6c result: a design is confirmed better than the router trained the
same way if the 95 % interval of the paired difference lies above 0, Holm-corrected for the
2 designs (the smaller p-value is tested at 0.025, the other at 0.05).

    python3 moe_experiments/q3_scripts/q6c_analysis.py
"""
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path("out/gatex")
T = {0.975: {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447},
     0.9875: {2: 6.205, 3: 4.177, 4: 3.495, 5: 3.163, 6: 2.969}}


def measurement(stage, run):
    for rec in (ROOT / stage / run / "gate_store").glob("*/record.json"):
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("running") or r.get("kind") != "seed":
            continue
        s = r.get("score") or {}
        if s.get("n_attempted"):
            return s.get("mean_of_epoch_yields"), s.get("success_rate"), s.get("mean_of_epoch_means")
    return None


def run(gate, rep):
    return measurement("q6t", f"{gate}_m5_r{rep}") if rep < 3 else measurement("q6c", f"{gate}_m5_r{rep}")


untrained = {rep: measurement("q4t" if rep < 2 else "q4c", f"router_untrained_r{rep}") for rep in range(7)}
names = {"router": "original router (fp32, lr 1e-5)", "llm_6412": "LLM-designed 6412", "hw09": "hand-written 09"}
print("| repeat | untrained router | " + " | ".join(names.values()) + " |")
print("|---|---|" + "---|" * len(names))
for rep in range(7):
    cells = [f"{untrained[rep][0]:.3f}" if untrained[rep] else "-"]
    for gate in names:
        m = run(gate, rep)
        cells.append(f"{m[0]:.3f} ({m[1]:.0%} work, acc {m[2]:.3f})" if m else "pending")
    print(f"| r{rep} | " + " | ".join(cells) + " |")
print()


def paired(a, b):
    d = []
    for rep in range(7):
        x = run(a, rep) if a != "untrained" else untrained[rep]
        y = run(b, rep) if b != "untrained" else untrained[rep]
        if x and y:
            d.append(x[0] - y[0])
    return d


results = {}
for gate in ("llm_6412", "hw09"):
    for base in ("router", "untrained"):
        d = paired(gate, base)
        if len(d) < 3:
            print(f"{names[gate]} - {base}: {len(d)} pairs")
            continue
        mean, sd = st.mean(d), st.stdev(d)
        se = sd / math.sqrt(len(d))
        half = T[0.975][len(d) - 1] * se
        print(f"{names[gate]} - {'router trained the same way' if base == 'router' else 'untrained router'}: "
              f"{mean:+.3f}, 95 % interval [{mean - half:+.3f}, {mean + half:+.3f}], "
              f"{sum(x > 0 for x in d)} of {len(d)} higher")
        if base == "router":
            results[gate] = (mean, se, len(d))
if len(results) == 2 and all(v[2] == 7 for v in results.values()):
    # Holm: the design with the larger t first at 0.025 (two-sided 97.5 % interval), then 0.05
    order = sorted(results, key=lambda g: -results[g][0] / results[g][1])
    first, second = order
    m, se, n = results[first]
    ok_first = m - T[0.9875][n - 1] * se > 0
    print(f"\nHolm step 1: {names[first]}: lower bound at 97.5 % {m - T[0.9875][n - 1] * se:+.3f} -> "
          + ("CONFIRMED" if ok_first else "not confirmed"))
    if ok_first:
        m, se, n = results[second]
        print(f"Holm step 2: {names[second]}: lower bound at 95 % {m - T[0.975][n - 1] * se:+.3f} -> "
              + ("CONFIRMED" if m - T[0.975][n - 1] * se > 0 else "not confirmed"))
else:
    print("\nDecision at 7 pairs per design")
