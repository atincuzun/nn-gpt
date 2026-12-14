"""Gate for the real q3 runs: every q3s smoke step and the x3s exam smoke worked.

Exit 0 only if (on the smoke database copy, small numbers):
  * every q3s arm (bank, noise_r0..2, loop_nosft/off/frozen/persist/stack) completed
    with no dtype error and no cycle-level crash, every x3s exam arm completed;
  * noise arms measured exactly their seed lists with their own seeds, and repeated
    measurements of one gate land on one LEMUR network (same name);
  * loop_nosft ran no proposer SFT; loop_off/frozen/persist/stack trained on LEMUR pairs;
  * loop_persist/stack measured the original router, made a promotion decision at every
    cycle boundary, and kept their progress file;
  * the real LEMUR still has no moe-gate rows.
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
import os
SMOKE = Path(os.environ.get("GATEX_SMOKE_ROOT", "/tmp/claude-1002/s/178615092583/scratchpad/gsmoke"))
OUT, LOGS = ROOT / "out" / "gatex", ROOT / "logs" / "gatex"
problems: list[str] = []


def check(ok: bool, message: str) -> None:
    print(("OK   " if ok else "FAIL ") + message)
    if not ok:
        problems.append(message)


def log(stage: str, arm: str) -> str:
    path = LOGS / stage / f"{arm}.log"
    return path.read_text(encoding="utf-8", errors="ignore") if path.is_file() else ""


def records(arm: str) -> list[dict]:
    out = []
    for path in (OUT / "q3s" / arm / "gate_store").glob("*/record.json"):
        out.append(json.loads(path.read_text(encoding="utf-8")))
    return out


ARMS = ["bank", "noise_r0", "noise_r1", "noise_r2", "loop_nosft", "loop_off", "loop_frozen",
        "loop_persist", "loop_stack"]
for arm in ARMS:
    text = log("q3s", arm)
    check((OUT / "q3s" / arm / "nngpt" / "one_cycle_results.json").is_file(), f"{arm}: completed")
    check("expected scalar type" not in text, f"{arm}: no dtype crash")
    check(not re.search(r'run_moe_gate_cycle\.py", line', text), f"{arm}: no cycle-level traceback")

seeds = {"noise_r0": [42, 5234], "noise_r1": [1042, 6234], "noise_r2": [2042, 7234]}
baseline_names = set()
for arm, expected in seeds.items():
    recs = [r for r in records(arm) if r.get("kind") == "seed"]
    check(len(recs) >= 2 and any(r.get("seed_name") == "00-baseline-native" for r in recs),
          f"{arm}: baseline + bank gates measured ({[r.get('seed_name') for r in recs]})")
    check(all([r.get("seeds", {}).get("seed"), r.get("seeds", {}).get("gate_eval_seed")] == expected for r in recs),
          f"{arm}: measured with seeds {expected}")
    for r in recs:
        if r.get("seed_name") == "00-baseline-native" and (r.get("lemur") or {}).get("status") == "saved":
            baseline_names.add(r["lemur"]["name"])
check(len(baseline_names) <= 1, f"baseline repeats share one LEMUR network ({baseline_names})")

check("proposer SFT batch" not in log("q3s", "loop_nosft"), "loop_nosft: no proposer SFT")
for arm in ("loop_off", "loop_frozen", "loop_persist", "loop_stack"):
    text = log("q3s", arm)
    check("LEMUR, current conditions" in text or "no comparable gate pairs in LEMUR yet" in text,
          f"{arm}: proposer SFT pulled LEMUR pairs")
for arm in ("loop_off", "loop_frozen", "loop_persist", "loop_stack", "loop_nosft"):
    text = log("q3s", arm)
    # Gates known to satisfy the contract (catalog seeds, the baseline, confirmation
    # re-measures) must never fail the step-zero check: if they do, the scorer moved.
    # LLM designs may fail it legitimately (e.g. a branch that is not zero-initialized).
    bad = [r.get("gate_id") for r in records(arm)
           if r.get("kind") in ("seed", "baseline", "confirm")
           and "reproduce native step-zero" in (r.get("failure") or "")]
    check(not bad, f"{arm}: no known-good gate failed the step-zero check against the scorer ({bad})")
    check("ScorerChangedError" not in text, f"{arm}: scorer never changed")
    diffs = re.findall(r"scorer output vs reference max\|diff\| = ([0-9.e+-]+)", text)
    if arm != "loop_nosft":
        check(len(diffs) >= 2, f"{arm}: scorer checked after every SFT batch ({diffs})")
    if arm in ("loop_off", "loop_persist", "loop_stack"):
        check(all(float(d) == 0.0 for d in diffs), f"{arm}: adapter-off scorer identical after SFT ({diffs})")
for arm in ("loop_persist", "loop_stack"):
    text = log("q3s", arm)
    store = OUT / "q3s" / arm / "gate_store"
    check(re.search(r"\[GATE PERSIST\] cycle 0: gate \d+ mean", text) is not None,
          f"{arm}: cycle-0 gates were measured, confirmed and compared")
    check("[GATE PERSIST] original router mean score" in text, f"{arm}: original router measured as incumbent")
    decisions = re.findall(r"\[GATE PERSIST\] cycle (\d+):", text)
    check(sorted(set(decisions)) == ["0", "1"], f"{arm}: promotion decision at both cycle ends ({decisions})")
    progress = json.loads((store / "outer_progress.json").read_text()) if (store / "outer_progress.json").is_file() else {}
    check(progress.get("boundaries_done") == [2, 4], f"{arm}: progress file {progress}")
    check((store / "persisted_gate.json").is_file(), f"{arm}: persisted gate state written")
    print(f"     {arm}: " + "; ".join(re.findall(r"\[GATE PERSIST\] cycle \d+:[^\n]*", text)))

for path in sorted((OUT / "x3s").glob("*/experiment_result.json")):
    data = json.loads(path.read_text(encoding="utf-8"))
    check(bool(data.get("complete")), f"x3s/{path.parent.name}: exam arm completed")
exam_arms = {p.parent.name for p in (OUT / "x3s").glob("*/command.json")}
check(len(exam_arms) >= 3, f"x3s: exam arms ran ({sorted(exam_arms)})")
for arm in exam_arms:
    check(not re.search(r'run_moe_experiment\.py", line', log("x3s", arm)), f"x3s/{arm}: no crash")

with sqlite3.connect(SMOKE / "db" / "ab.nn.db") as db:
    rows = db.execute("select s.nn, count(*) from stat s where s.task = 'moe-gate' group by s.nn").fetchall()
    print(f"     smoke DB gates: {rows}")
    check(any(count >= 2 for _, count in rows), "smoke DB: some gate has several measurements on one entry")
with sqlite3.connect(ROOT / "db" / "ab.nn.db") as db:
    real = db.execute("select count(*) from stat where task = 'moe-gate'").fetchone()[0]
if os.environ.get("GATEX_REAL_ROWS_EXPECTED") != "1":  # set once the real bank exists
    check(real == 0, f"real LEMUR untouched ({real} moe-gate rows)")

print("VERDICT:", "PASS" if not problems else f"FAIL ({len(problems)} problem(s))")
sys.exit(0 if not problems else 1)
