"""Will this machine measure gates under the same conditions as the stored bank?

No GPU needed. Rebuilds the q3 bank arm's arguments and environment exactly as
gatex runs them, computes the measurement-conditions fingerprint the inner loop
would store, and compares it with the fingerprints of the moe-gate rows already
in LEMUR (db/ab.nn.db, found from the current directory like nn-dataset does).

    cd nn-gpt && python moe_experiments/q3_scripts/check_conditions.py

Exit 0 when the fingerprint matches the bank's; otherwise prints which
condition differs (typically base_model.path / scoring_llm.version, which
contain the absolute model path).
"""

import json
import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from moe_cycle.cli import build_parser  # noqa: E402
from moe_cycle.gate_lemur import (POOLED, apply_score_objective, conditions_fingerprint,  # noqa: E402
                                   fingerprint_excluding, measurement_conditions)
from moe_cycle.gate_persist import configure_args  # noqa: E402
from moe_cycle.phase_b import llm_version  # noqa: E402
from moe_experiments.dispatch import experiment_env  # noqa: E402
from moe_experiments.gatex import plan  # noqa: E402

arm = next(a for a in plan() if a.stage == "q3" and a.name in ("bank", "bank_a", "bank_g01"))
env = {**experiment_env(), "NNGPT_SEED_FILE": str(arm.seed_file), **arm.extra_env}
os.environ.update({k: v for k, v in env.items() if k.startswith(("NNGPT_",))})
command = arm.command()
args = build_parser().parse_args(command[3:])
configure_args(args)
apply_score_objective(args)
ctx = SimpleNamespace(args=args, base_version=llm_version(SimpleNamespace(peft_config=None), args),
                      llm_version="base", start_gate_identity=None)
conditions = measurement_conditions(ctx)
# This check is about the machine and model setup (paths, LLM version, environment).
# The q3 bank was trained without float32 master weights, which are a newer gate-training
# default and a condition of their own (gate_lemur.measurement_conditions): leave it out.
conditions["router_training"].pop("master_weights", None)
mine = conditions_fingerprint(conditions)
print("this setup:", mine)

db = sqlite3.connect(ROOT / "db" / "ab.nn.db")
stored = {}
for (uid,) in db.execute("select prm from stat where task = 'moe-gate'"):
    row = dict(db.execute("select name, value from prm where uid = ?", (uid,)).fetchall())
    if row.get("gate_conditions_fingerprint"):
        stored[row["gate_conditions_fingerprint"]] = json.loads(row.get("gate_conditions", "{}"))
print("stored bank fingerprints:", {k[:12]: None for k in stored})
if not stored:
    print("no moe-gate rows in LEMUR yet: nothing to match, new conditions start here")
    sys.exit(0)
if mine in stored:
    print("MATCH: new measurements here pair with the stored bank")
    sys.exit(0)
# Compare as the pairing code does (gate_lemur.row_matcher): conditions that only pool
# measurements (POOLED: the number of CV models, and the gate learning rate, which is the
# gate's own hyperparameter since f828702e3) are left out on both sides.
pooled = {fingerprint_excluding(theirs, list(POOLED)) for theirs in stored.values()}
if fingerprint_excluding(conditions, list(POOLED)) in pooled:
    print("MATCH, leaving out the pooled conditions", [".".join(path) for path in POOLED],
          ": new measurements here pair with the stored bank")
    sys.exit(0)
for fp, theirs in stored.items():
    diff = {k: (theirs.get(k), conditions.get(k)) for k in set(theirs) | set(conditions) if theirs.get(k) != conditions.get(k)}
    print(f"differs from {fp[:12]} in:", json.dumps(diff, indent=1, default=str)[:3000])
sys.exit(1)
