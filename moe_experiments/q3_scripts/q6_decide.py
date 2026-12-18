"""Apply the rules fixed before the q6t and q5t results; write out/gatex/q6_choice.json.

Gate training (q6t): the setting with the highest mean paired difference to the untrained
original router over its runs (3 gates x 3 repeats; at least 6 finished runs required).
Designer LoRA (q5t/q5ta): the layer choice with the higher share of working designs
(valid gate code that installed and was scored); if that share is less than 5 percentage
points above no LoRA (L0), the LoRA learning rate of q3 (1e-4) instead of 1e-5.

    python3 moe_experiments/q3_scripts/q6_decide.py [--dry-run]
"""
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path("out/gatex")
SETTINGS = {"m5": ["--gate-learning-rate", "1e-5"],
            "m4": ["--gate-learning-rate", "1e-4"],
            "m5own": ["--gate-learning-rate", "1e-5", "--train-prompt-config", "NN_gen_own.json"],
            "m4own": ["--gate-learning-rate", "1e-4", "--train-prompt-config", "NN_gen_own.json"]}
ALL_LINEAR = ["--gate-sft-target-modules", "q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


def measurement(stage, run):
    for rec in (ROOT / stage / run / "gate_store").glob("*/record.json"):
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("running") or r.get("kind") != "seed":
            continue
        s = r.get("score") or {}
        if s.get("n_attempted"):
            return s.get("mean_of_epoch_yields")
    return None


untrained = {rep: measurement("q4t" if rep < 2 else "q4c", f"router_untrained_r{rep}") for rep in range(3)}
gate_result = {}
for setting in SETTINGS:
    diffs = []
    for gate in ("router", "llm_6412", "hw09"):
        for rep in range(3):
            m = measurement("q6t", f"{gate}_{setting}_r{rep}")
            if m is not None and untrained[rep] is not None:
                diffs.append(m - untrained[rep])
    gate_result[setting] = {"mean_paired_difference": st.mean(diffs) if diffs else None, "runs": len(diffs)}
eligible = {s: v for s, v in gate_result.items() if v["runs"] >= 6}
if not eligible:
    sys.exit(f"q6t: no setting has 6 finished runs: {gate_result}")
best = max(eligible, key=lambda s: eligible[s]["mean_paired_difference"])


def working_share(stage, cond):
    designs = working = 0
    for run in (ROOT / stage).glob(f"{cond}_c*_p*"):
        for rec in (run / "gate_store").glob("*/record.json"):
            r = json.loads(rec.read_text(encoding="utf-8"))
            if r.get("kind") != "llm" or r.get("running"):
                continue
            designs += 1
            working += isinstance((r.get("score") or {}).get("accuracy"), float) and not r.get("failure")
    return working / designs if designs else None, designs


l0, n0 = working_share("q5t", "L0")
tune, n1 = working_share("q5t", "L1")
linear, n2 = working_share("q5ta", "L1")
lora_args, lora_note = [], []
if linear is not None and (tune is None or linear >= tune):
    lora_args += ALL_LINEAR
    lora_note.append("all linear layers")
    top = linear
else:
    lora_note.append("Tune target names")
    top = tune
if top is None or l0 is None or top - l0 < 0.05:
    lora_args += ["--gate-sft-lr", "1e-4"]
    lora_note.append("lr 1e-4 (LoRA added < 5 points of working designs at 1e-5)")
else:
    lora_note.append("lr 1e-5 (nn-gpt pipeline default)")
choice = {"setting": best, "gate_args": SETTINGS[best], "lora_args": lora_args,
          "gate_training_results": gate_result,
          "untrained_router": untrained,
          "working_design_share": {"L0 no LoRA": [l0, n0], "L1 Tune names": [tune, n1],
                                   "L1 all linear": [linear, n2]},
          "lora": ", ".join(lora_note)}
print(json.dumps(choice, indent=1))
if "--dry-run" not in sys.argv:
    (ROOT / "q6_choice.json").write_text(json.dumps(choice, indent=1) + "\n", encoding="utf-8")
    print("written", ROOT / "q6_choice.json")
