"""q6r: independent replication, LLM gate 6412 vs the original router (read-only).

28 repeats with new seeds on a new CV-prompt draw; per repeat the same prompts and seeds
for the three gates. Gate training: fp32 master weights, lr 1e-5, NN_gen.
Rule fixed before any q6r result: primary test 6412 - untrained router, confirmed if the
95 % interval of the mean paired difference lies above 0; only then the secondary test
6412 - router trained the same way, same criterion (fixed-sequence, alpha 0.05).

    python3 moe_experiments/q3_scripts/q6r_analysis.py
"""
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path("out/gatex/q6r")
REPEATS = 28
GATES = {"llm_6412": "LLM-designed 6412", "router_untrained": "original router, untrained",
         "router": "original router, trained the same way"}


def t975(dof):
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
             10: 2.228, 12: 2.179, 15: 2.131, 20: 2.086, 25: 2.060, 27: 2.052, 30: 2.042}
    return table[max(k for k in table if k <= dof)]


def measurement(run):
    for rec in (ROOT / run / "gate_store").glob("*/record.json"):
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("running") or r.get("kind") != "seed":
            continue
        s = r.get("score") or {}
        if s.get("n_attempted"):
            return s.get("mean_of_epoch_yields"), s.get("success_rate"), s.get("mean_of_epoch_means")
    return None


table = {(g, rep): measurement(f"{g}_r{rep:02d}") for g in GATES for rep in range(REPEATS)}
for g, name in GATES.items():
    v = [table[(g, rep)] for rep in range(REPEATS) if table[(g, rep)]]
    if v:
        print(f"{name}: mean {st.mean(x[0] for x in v):.3f} over {len(v)}; CV models that work "
              f"{st.mean(x[1] for x in v):.0%}; accuracy of working ones {st.mean(x[2] for x in v):.3f}")
print()


def test(a, b):
    d = [table[(a, rep)][0] - table[(b, rep)][0] for rep in range(REPEATS) if table[(a, rep)] and table[(b, rep)]]
    if len(d) < 2:
        return None, len(d)
    mean, sd = st.mean(d), st.stdev(d)
    half = t975(len(d) - 1) * sd / math.sqrt(len(d))
    print(f"{GATES[a]} - {GATES[b]}: {mean:+.4f}, 95 % interval [{mean - half:+.4f}, {mean + half:+.4f}], "
          f"{sum(x > 0 for x in d)} of {len(d)} higher, sd of differences {sd:.4f}")
    return mean - half > 0, len(d)


primary, n = test("llm_6412", "router_untrained")
secondary, _ = test("llm_6412", "router")
if n < REPEATS:
    print(f"\nDecision at {REPEATS} pairs ({n} so far)")
else:
    print("\nPrimary (6412 - untrained router):", "CONFIRMED" if primary else "not confirmed")
    if primary:
        print("Secondary (6412 - router trained the same way):", "CONFIRMED" if secondary else "not confirmed")
    else:
        print("Secondary not tested (fixed sequence)")
