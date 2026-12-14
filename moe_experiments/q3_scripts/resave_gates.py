"""Save measured q3 gates to LEMUR that the earlier save rule left out.

    cd nn-gpt && python moe_experiments/q3_scripts/resave_gates.py [--dry-run]

The earlier rule applied nn-dataset's floor (accuracy > 1.2 x chance) to the gate's score;
it now applies to the gate's CV models (gate_lemur.save_scored_gate). A gate record plus the
gate.py beside it hold everything a save needs, so this rebuilds each run's context from its
command.json and environment and saves every gate that was measured, did not fail and is not
saved yet. A record is updated only when its gate is saved, so running this again never saves
a gate twice. Before saving, the rebuilt context must reproduce the conditions fingerprint of
a gate saved during the runs.
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from moe_cycle.cli import build_parser  # noqa: E402
from moe_cycle.gate_lemur import (apply_score_objective, conditions_fingerprint,  # noqa: E402
                                  measurement_conditions, save_scored_gate)
from moe_cycle.gate_persist import configure_args  # noqa: E402
from moe_cycle.phase_b import llm_version  # noqa: E402
from moe_experiments.dispatch import experiment_env  # noqa: E402
from moe_experiments.gatex import plan  # noqa: E402

dry = "--dry-run" in sys.argv
base_env = experiment_env()


def context(arm):
    """The run's context as the measurement process built it (args, NNGPT_* environment)."""
    env = {**base_env, "NNGPT_SEED_FILE": str(arm.seed_file), **arm.extra_env}
    for key in [k for k in os.environ if k.startswith("NNGPT_")]:
        del os.environ[key]
    os.environ.update({k: v for k, v in env.items() if k.startswith("NNGPT_")})
    command = json.loads((arm.output / "command.json").read_text(encoding="utf-8"))["command"]
    args = build_parser().parse_args(command[3:])
    configure_args(args)
    apply_score_objective(args)
    return SimpleNamespace(args=args, base_version=llm_version(SimpleNamespace(peft_config=None), args),
                           llm_version="base", start_gate_identity=None, run_root=arm.output.resolve())


def records(arm):
    out = []
    for path in sorted((arm.output / "gate_store").glob("*/record.json")):
        try:
            out.append((path, json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError):
            continue
    return out


def candidate(record) -> bool:
    """Measured, not failed, not saved yet (whatever an earlier rule wrote as status)."""
    score = record.get("score") or {}
    return ((record.get("lemur") or {}).get("status") != "saved" and not record.get("failure")
            and isinstance(score.get("accuracy"), float) and bool(score.get("n_measured")))


arms = [a for a in plan() if a.stage == "q3" and (a.output / "command.json").is_file()]
checked = False
for arm in arms:  # the rebuilt context must reproduce a fingerprint stored during the runs
    saved = [r for _, r in records(arm) if (r.get("lemur") or {}).get("status") == "saved"]
    if saved:
        mine = conditions_fingerprint(measurement_conditions(context(arm)))
        stored = saved[0]["lemur"]["conditions"]
        print(f"fingerprint check on {arm.name}: rebuilt {mine[:12]} stored {stored[:12]}")
        if mine != stored:
            sys.exit("rebuilt conditions differ from the stored ones: nothing saved")
        checked = True
        break
if not checked:
    sys.exit("no saved gate to check the rebuilt conditions against: nothing saved")

saved_now = considered = 0
for arm in arms:
    todo = [(p, r) for p, r in records(arm) if candidate(r)]
    if not todo:
        continue
    ctx = context(arm)
    for path, record in todo:
        considered += 1
        gate_py = path.parent / "gate.py"
        if not gate_py.is_file():
            print(f"{arm.name} gate {record.get('gate_id')}: no gate.py, skipped")
            continue
        if dry:
            print(f"candidate {arm.name} gate {record.get('gate_id')} ({record.get('seed_name')}, "
                  f"score {record['score']['accuracy']:.3f})")
            continue
        result = save_scored_gate(ctx, {**record, "gate_code": gate_py.read_text(encoding="utf-8").rstrip("\n")})
        print(f"{arm.name} gate {record.get('gate_id')} ({record.get('seed_name')}): {result.get('status')}")
        if result.get("status") == "saved":
            saved_now += 1
            record["lemur"] = result
            path.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
print(f"candidates {considered}, saved {saved_now}{' (dry run)' if dry else ''}")
