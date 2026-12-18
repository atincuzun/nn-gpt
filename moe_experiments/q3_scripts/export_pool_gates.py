"""Write the best LLM-designed gates in LEMUR to out/gatex/q6p_gates/ (read-only on LEMUR).

The q5 start pool is re-measured under float32 master weights (stage q6p). The gates are
the ones a q5 design prompt can draw from today (gate_lemur.lemur_reference_gates: one row
per gate code, its best run, equal measurement conditions); this script takes the LLM-
designed ones (names gate-llm*), orders them by that best score as nn-gpt's best-run rule
does, and writes the TOP of them as gate files (--gate-seed-list accepts .py paths).

    python3 moe_experiments/q3_scripts/export_pool_gates.py [TOP]
"""
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, "moe_experiments")
TOP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
sys.argv = ["x"]
import gatex  # noqa: E402
from moe_experiments.dispatch import experiment_env  # noqa: E402

os.environ.update({k: v for k, v in experiment_env().items() if k.startswith(("NNGPT_EVAL_", "NNGPT_FIXED_EVAL"))})
from ab.nn import api as lemur  # noqa: E402
from moe_cycle import gate_lemur as gl  # noqa: E402
from moe_cycle.cli import parse_args  # noqa: E402

arm = next(a for a in gatex.plan() if a.stage == "q5" and a.name == "L1_c00_p00")
cmd = arm.command()
args = parse_args(cmd[cmd.index(next(c for c in cmd if c.endswith("run_moe_gate_cycle.py"))) + 1:]
                  + ["--gate-master-weights", "none"])   # the stored rows were trained without
data = lemur.data(only_best_accuracy=False, task="moe-gate", nn_prefixes=("gate-",))
stored = [gl._prm(p).get("gate_conditions") for p in data["prm"]]
version = next(json.loads(c)["scoring_llm"]["version"] for c in stored
               if c and json.loads(c)["scoring_llm"]["proposer_adapters"] == "off")
ctx = SimpleNamespace(args=args, base_version=version, llm_version=version, session=None, run_root=".")
rows = gl.lemur_reference_gates(ctx)
llm = sorted((r for r in rows if r["name"].startswith("gate-llm")), key=lambda r: -r["accuracy"])
kinds = {"LLM-designed": len(llm), "all": len(rows)}
print("drawable gates:", kinds)
out = Path("out/gatex/q6p_gates")
out.mkdir(parents=True, exist_ok=True)
index = []
for rank, r in enumerate(llm[:TOP]):
    short = r["name"].replace("gate-llm-", "llm_").replace("gate-llm_", "llm_")[:40]
    path = out / f"{short}.py"
    path.write_text(r["code"].rstrip() + "\n", encoding="utf-8")
    index.append({"rank": rank + 1, "file": str(path), "name": r["name"], "best_score": r["accuracy"],
                  "hparams": r["hparams"]})
    print(f"{rank + 1:2d}. {r['accuracy']:.3f}  {r['name']}  -> {path}")
(out / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
