"""Read-only check of the prm mirroring on the real LEMUR database, with q5's arguments."""
import json, sys
from types import SimpleNamespace
sys.path.insert(0, "moe_experiments")
sys.argv = ["x"]
import gatex
import os
from moe_experiments.dispatch import experiment_env
# the measurement environment every gatex run gets (part of the stored conditions)
os.environ.update({k: v for k, v in experiment_env().items() if k.startswith(("NNGPT_EVAL_", "NNGPT_FIXED_EVAL"))})
from moe_cycle.cli import parse_args
from moe_cycle import gate_lemur as gl
from moe_cycle.gate_store import lemur_id
from ab.nn import api as lemur

arm = next(a for a in gatex.plan() if a.stage == "q5" and a.name == "L1_c00_p00")
cmd = arm.command()
args = parse_args(cmd[cmd.index(next(c for c in cmd if c.endswith("run_moe_gate_cycle.py"))) + 1:])
# the scorer version of the base LLM, as stored by every 'off'-mode measurement
data = lemur.data(only_best_accuracy=False, task="moe-gate", nn_prefixes=("gate-",))
stored = [gl._prm(p).get("gate_conditions") for p in data["prm"]]
version = next(json.loads(c)["scoring_llm"]["version"] for c in stored if c and json.loads(c)["scoring_llm"]["proposer_adapters"] == "off")
ctx = SimpleNamespace(args=args, base_version=version, llm_version=version, session=None, run_root=".")
print("q5 conditions contain a learning rate:", "learning_rate" in gl.measurement_conditions(ctx)["router_training"])
rows = gl.lemur_reference_gates(ctx)
print(f"gates a q5 design prompt can draw from: {len(rows)} (one row per gate code, its best run)")
six = [r for r in rows if lemur_id(r["code"]) == lemur_id(open("out/gatex/q4t_gates/llm_6412.py").read())]
print("gate 6412 is represented by:", [(round(r["accuracy"], 3), r["hparams"], r["name"][:30]) for r in six])
top = sorted(rows, key=lambda r: -r["accuracy"])[:5]
print("best 5 gates now:", [(round(r["accuracy"], 3), r["hparams"]["lr"] if r["hparams"] else None) for r in top])
pairs = gl.lemur_gate_pairs(ctx)
print(f"LoRA pairs: {len(pairs)}; with both sides' hyperparameters: {sum(1 for p in pairs if p['lower_hparams'] and p['higher_hparams'])}")
print("example pair hyperparameters:", pairs[0]["lower_hparams"], "->", pairs[0]["higher_hparams"]) if pairs else None
