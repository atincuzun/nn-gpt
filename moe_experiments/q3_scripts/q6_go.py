"""After q6p: is there a real spread between the pool gates? Sets q5_go in q6_choice.json.

Rule fixed before the q6p results: q5 runs if the estimated sd of the true gate scores
under the chosen gate training is at least 0.01. Estimate: the variance of the single q6p
scores (all on q4t's CV prompts with the seeds of r0, plus the q6t r0 runs of the router,
6412 and hand-written 09 at the chosen setting) minus the variance of the measurement
itself. The measurement variance is half the variance of paired differences between two
measurements under different seeds: from q6t at the chosen setting, (gate - untrained
router) per repeat, centred per gate.

    python3 moe_experiments/q3_scripts/q6_go.py [--dry-run]
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path("out/gatex")
choice_path = ROOT / "q6_choice.json"
choice = json.loads(choice_path.read_text(encoding="utf-8"))
setting = choice["setting"]


def measurement(stage, run):
    for rec in (ROOT / stage / run / "gate_store").glob("*/record.json"):
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("running") or r.get("kind") != "seed":
            continue
        s = r.get("score") or {}
        if s.get("n_attempted"):
            return s.get("mean_of_epoch_yields")
    return None


pool = {}
for run in sorted((ROOT / "q6p").glob(f"*_{setting}")):
    m = measurement("q6p", run.name)
    if m is not None:
        pool[run.name] = m
for gate in ("router", "llm_6412", "hw09"):
    m = measurement("q6t", f"{gate}_{setting}_r0")
    if m is not None:
        pool[f"q6t/{gate}"] = m
untrained = {rep: measurement("q4t" if rep < 2 else "q4c", f"router_untrained_r{rep}") for rep in range(3)}
centred = []
dof_total = 0
for gate in ("router", "llm_6412", "hw09"):
    diffs = [measurement("q6t", f"{gate}_{setting}_r{rep}") - untrained[rep]
             for rep in range(3) if measurement("q6t", f"{gate}_{setting}_r{rep}") is not None]
    if len(diffs) >= 2:
        mean = st.mean(diffs)
        centred += [d - mean for d in diffs]
        dof_total += len(diffs) - 1
var_pair = sum(c * c for c in centred) / max(dof_total, 1)
var_measure = var_pair / 2
var_observed = st.variance(pool.values()) if len(pool) > 1 else 0.0
true_sd = max(var_observed - var_measure, 0.0) ** 0.5
go = len(pool) >= 40 and true_sd >= 0.01
result = {"pool_gates": len(pool), "pool_mean": st.mean(pool.values()) if pool else None,
          "pool_sd_observed": var_observed ** 0.5, "measurement_sd": var_measure ** 0.5,
          "true_sd_estimate": true_sd, "q5_go": go,
          "best_5": sorted(pool.items(), key=lambda kv: -kv[1])[:5],
          "router_r0": pool.get("q6t/router"), "untrained_router_r0": untrained[0]}
print(json.dumps(result, indent=1))
if "--dry-run" not in sys.argv:
    choice["q5_go"] = go
    choice["go_check"] = result
    choice_path.write_text(json.dumps(choice, indent=1) + "\n", encoding="utf-8")
    print("written q5_go =", go)
