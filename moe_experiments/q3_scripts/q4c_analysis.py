"""q4c confirmation: LLM gate 6412 at lr 1e-5 vs the original router (read-only).

Repeats 1-2 come from q4t (r0, r1), repeats 3-7 from q4c (r2..r6). Same CV prompts and,
per repeat, the same seeds for all three gates, so differences are paired by repeat.
Fixed before any q4c result: confirmed if the 95 % interval of the paired difference
6412 - untrained router lies above 0.
"""
import json
import statistics as st
from pathlib import Path

ROOT = Path("out/gatex")
GATES = {"llm_6412_lowlr": "LLM-designed 6412 at lr 1e-5", "router_untrained": "original router, untrained",
         "router_lowlr": "original router at lr 1e-5"}
# two-sided 95 % t quantiles by degrees of freedom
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


table = {}
for rep in range(7):
    stage = "q4t" if rep < 2 else "q4c"
    for key in GATES:
        table[(key, rep)] = measurement(stage, f"{key}_r{rep}")

print("| repeat | source | " + " | ".join(GATES.values()) + " |")
print("|---|---|" + "---|" * len(GATES))
for rep in range(7):
    cells = []
    for key in GATES:
        m = table[(key, rep)]
        cells.append(f"{m[0]:.3f} ({m[1]:.0%} work, acc {m[2]:.3f})" if m else "pending")
    print(f"| {rep + 1} | {'q4t' if rep < 2 else 'q4c'} | " + " | ".join(cells) + " |")

print()
for key in GATES:
    v = [table[(key, rep)][0] for rep in range(7) if table[(key, rep)]]
    if v:
        print(f"{GATES[key]}: mean {st.mean(v):.3f} over {len(v)}" + (f", sd {st.stdev(v):.3f}" if len(v) > 1 else ""))
print()
for a, b in (("llm_6412_lowlr", "router_untrained"), ("llm_6412_lowlr", "router_lowlr"), ("router_lowlr", "router_untrained")):
    d = [table[(a, rep)][0] - table[(b, rep)][0] for rep in range(7) if table[(a, rep)] and table[(b, rep)]]
    if len(d) < 2:
        print(f"{a} - {b}: {len(d)} pair(s), not enough")
        continue
    mean, sd = st.mean(d), st.stdev(d)
    half = T95[len(d) - 1] * sd / len(d) ** 0.5
    wins = sum(x > 0 for x in d)
    if len(d) < 7:
        verdict = "interim only: the decision is made at the fixed 7 pairs"
    else:
        verdict = ("CONFIRMED above 0" if mean - half > 0 else "below 0" if mean + half < 0
                   else "not confirmed (interval contains 0)")
    print(f"{GATES[a]} - {GATES[b]}: mean difference {mean:+.3f}, 95 % interval [{mean - half:+.3f}, {mean + half:+.3f}], "
          f"{wins} of {len(d)} repeats higher, pairs {len(d)} -> {verdict}")
