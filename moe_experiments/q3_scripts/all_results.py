"""Every gate measurement of q3 and q4t, from the stored records (read-only).

Writes <out>.csv (one row per measurement) and <out>.md (tables per experiment).
    python3 all_results.py <out-prefix>
"""
import csv
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("out/gatex")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "gate_results")
WRONG_CORPUS = {f"{g}_own_r0" for g in ("router", "hw09", "hw38", "llm_a990", "llm_6412")}
LOOPS = {"nosft": "L0", "off": "L1", "frozen": "L2", "persist": "L3", "stack": "L4", "full": "L5"}
Q4T_GATES = {"router": "original router", "hw09": "hand-written 09-grouped-experts",
             "hw38": "hand-written 38-bottleneck-layernorm", "llm_2eb8": "LLM-designed 2eb83ce4",
             "llm_6412": "LLM-designed 6412e1a7", "llm_a990": "LLM-designed a9906e12"}


def f(x, d=3):
    return "" if x is None else (f"{x:.{d}f}" if isinstance(x, float) else str(x))


def gate_label(r, run):
    name = r.get("seed_name") or ""
    if name in ("00-baseline-native", "baseline") or "baseline" in str(r.get("kind")):
        return "original router"
    if name:
        return name if not name.startswith("llm_") else Q4T_GATES.get(name, name)
    return (r.get("name") or r.get("directory") or "")[:24]


rows = []
for stage in ("q3", "q4t"):
    for rec in sorted((ROOT / stage).glob("*/gate_store/*/record.json")):
        run = rec.parts[-4]
        r = json.loads(rec.read_text(encoding="utf-8"))
        if r.get("running"):
            continue
        s = r.get("score") or {}
        p = r.get("protocol") or {}
        attempted = s.get("n_attempted") or 0
        if not attempted and r.get("kind") in ("llm", "pool"):
            # a design whose gate code failed before any CV model: no accuracy
            rows.append({"experiment": stage, "run": run, "kind": r.get("kind"), "gate": gate_label(r, run),
                         "outer_cycle": r.get("outer_cycle"), "failure": (r.get("failure") or "")[:80],
                         "valid": "design failed before measurement"})
            continue
        if not attempted:
            continue
        measured = s.get("n_measured") or 0
        mean_working = s.get("mean_of_epoch_means")
        score = s.get("mean_of_epoch_yields")
        if score is None and mean_working is not None:
            score = mean_working * measured / attempted
        train = p.get("train_prompt_config")
        steps = p.get("gate_train_steps")
        lr = p.get("gate_learning_rate")
        row = {
            "experiment": stage, "run": run, "kind": r.get("kind"), "gate": gate_label(r, run),
            "outer_cycle": r.get("outer_cycle"),
            "gate_training": "none (0 steps)" if steps == 0 else f"{steps} steps, lr {lr:g}, {train}",
            "steps": steps, "lr": lr, "train_data": train, "seed": p.get("seed"),
            "cv_attempted": attempted, "cv_working": measured,
            "share_working": measured / attempted if attempted else None,
            "score": score, "mean_acc_working": mean_working, "best_cv_acc": s.get("mean_of_epoch_bests"),
            "saved_to_lemur": (r.get("lemur") or {}).get("status"),
            "valid": ("no: trained on the wrong data (own setting before the fix)" if run in WRONG_CORPUS
                      else "no: set aside, GPU fault before commit 625b96fae (" + run.split("__", 1)[1] + ")" if "__" in run
                      else "yes"),
            "created": (r.get("created_at") or "")[:16],
        }
        if stage == "q4t":
            m = re.fullmatch(r"(.+?)_(cur|lowlr|own|ownfix|untrained)_r(\d)", run)
            if m:
                row["gate"] = Q4T_GATES.get(m.group(1), m.group(1))
                row["setting"] = {"cur": "lr 1e-4", "lowlr": "lr 1e-5", "own": "own CV models",
                                  "ownfix": "own CV models", "untrained": "untrained"}[m.group(2)]
                row["repeat"] = int(m.group(3)) + 1
        m = re.fullmatch(r"loop_([a-z]+)_s(\d)", run)
        if m:
            row["condition"] = LOOPS.get(m.group(1), m.group(1))
            row["repeat"] = int(m.group(2))
        rows.append(row)

fields = ["experiment", "run", "condition", "setting", "repeat", "kind", "gate", "outer_cycle", "gate_training",
          "steps", "lr", "train_data", "seed", "cv_attempted", "cv_working", "share_working", "score",
          "mean_acc_working", "best_cv_acc", "saved_to_lemur", "valid", "created", "failure"]
with open(f"{OUT}.csv", "w", newline="", encoding="utf-8") as h:
    w = csv.DictWriter(h, fieldnames=fields, extrasaction="ignore")
    w.writeheader()
    for row in rows:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in row.items()})

measured = [r for r in rows if r.get("score") is not None]
md = []
H = ("| gate | setting | repeat | gate training | CV models working / attempted | share working | "
     "**score** (failed = 0) | mean accuracy of working CV models | best CV model |")
D = "|---|---|---|---|---|---|---|---|---|"


def line(r, setting=None, rep=None):
    return (f"| {r['gate']} | {setting or r.get('setting') or ''} | {rep or r.get('repeat') or ''} | {r['gate_training']} | "
            f"{r['cv_working']} / {r['cv_attempted']} | {f(r['share_working'], 2)} | **{f(r['score'])}** | "
            f"{f(r['mean_acc_working'])} | {f(r['best_cv_acc'])} |")


# q4t -----------------------------------------------------------------
q4 = [r for r in measured if r["experiment"] == "q4t" and r["valid"] == "yes"]
order = {"untrained": 0, "lr 1e-4": 1, "lr 1e-5": 2, "own CV models": 3}
gorder = {v: i for i, v in enumerate(Q4T_GATES.values())}
md += ["## q4t: gate-training settings (100 CV models per measurement, same CV prompts for all)", "", H, D]
for r in sorted(q4, key=lambda r: (gorder.get(r["gate"], 9), order.get(r.get("setting"), 9), r.get("repeat", 0))):
    md.append(line(r))
md += ["", "**q4t means over repeats** (n = measurements)", "",
       "| gate | untrained | lr 1e-4 | lr 1e-5 | own CV models (lr 1e-4) |", "|---|---|---|---|---|"]
cell = defaultdict(list)
for r in q4:
    cell[(r["gate"], r.get("setting"))].append(r)
for g in Q4T_GATES.values():
    parts = []
    for s in ("untrained", "lr 1e-4", "lr 1e-5", "own CV models"):
        v = cell.get((g, s), [])
        parts.append(f"{st.mean(x['score'] for x in v):.3f} (n={len(v)}; working {st.mean(x['share_working'] for x in v):.0%}, "
                     f"acc {st.mean(x['mean_acc_working'] for x in v if x['mean_acc_working'] is not None):.3f})"
                     if v else "–")
    md.append(f"| {g} | " + " | ".join(parts) + " |")
wrong = [r for r in measured if r["experiment"] == "q4t" and r["valid"] != "yes"]
if wrong:
    md += ["", "Excluded (own setting started before the fix, trained on all LEMUR networks instead of the LLM's own): "
           + ", ".join(f"{r['run']} {f(r['score'])}" for r in wrong)]

# q3 router steps --------------------------------------------------------
q3 = [r for r in measured if r["experiment"] == "q3" and r["valid"] == "yes"]
md += ["", "## q3: original router, gate-training steps (40 CV models)", "", H, D]
for r in sorted((r for r in q3 if r["run"].startswith("router_s")), key=lambda r: (r["steps"], r["run"])):
    md.append(line(r, setting=f"{r['steps']} steps", rep=r["run"][-1]))

# q3 repeats -------------------------------------------------------------
md += ["", "## q3: the same gate measured 5 times (new seeds and new CV prompts each time; 40 CV models)", "", H, D]
for r in sorted((r for r in q3 if r["run"].startswith("noise_")), key=lambda r: (r["gate"], r["run"])):
    md.append(line(r, setting="repeat measurement", rep=int(r["run"][7]) + 1))

# q3 hand-written gates -----------------------------------------------------
bank = [r for r in q3 if r["run"].startswith("bank") and r["kind"] == "seed"]
md += ["", f"## q3: the 50 hand-written gates, first measurement ({len(bank)} measurements, 40 CV models), sorted by score",
       "", H, D]
for r in sorted(bank, key=lambda r: -r["score"]):
    md.append(line(r, setting="", rep=""))

aside = [r for r in measured if r["experiment"] == "q3" and r["valid"] != "yes"]
if aside:
    md += ["", "Not used (GPU fault, re-measured above): " + ", ".join(f"{r['gate']} {f(r['score'])} ({r['run'].split('__')[1]})" for r in aside)]

# q3 outer loops -------------------------------------------------------------
loops = [r for r in rows if r["experiment"] == "q3" and r["run"].startswith("loop_") and "__" not in r["run"]]
md += ["", "## q3: outer loops L0–L5, per condition and cycle (40 CV models)", "",
       "| condition | cycle | designs | designs measured | mean score | best score | mean share working | mean accuracy of working |",
       "|---|---|---|---|---|---|---|---|"]
agg = defaultdict(list)
for r in loops:
    if r.get("kind") in ("llm", "pool"):
        cond = LOOPS.get(re.match(r"loop_([a-z]+)", r["run"]).group(1))
        agg[(cond, r.get("outer_cycle"))].append(r)
for (cond, cyc), v in sorted(agg.items(), key=lambda kv: (kv[0][0], kv[0][1] if kv[0][1] is not None else 9)):
    m = [x for x in v if x.get("score") is not None]
    md.append(f"| {cond} | {cyc} | {len(v)} | {len(m)} | {f(st.mean(x['score'] for x in m)) if m else '–'} | "
              f"{f(max(x['score'] for x in m)) if m else '–'} | {f(st.mean(x['share_working'] for x in m), 2) if m else '–'} | "
              f"{f(st.mean(x['mean_acc_working'] for x in m if x['mean_acc_working'] is not None)) if m else '–'} |")
md += ["", "**Every measured design in the outer loops** (LLM-designed gates, re-measurements and original-router measurements)", "",
       "| condition | run | cycle | kind | gate | CV models working / attempted | share working | **score** | mean accuracy of working | best CV model | saved |",
       "|---|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted((r for r in loops if r.get("score") is not None),
                key=lambda r: (r.get("condition", ""), r["run"], r.get("outer_cycle") if r.get("outer_cycle") is not None else -1, -r["score"])):
    md.append(f"| {r.get('condition','')} | {r['run']} | {r.get('outer_cycle','')} | {r['kind']} | {r['gate']} | "
              f"{r['cv_working']} / {r['cv_attempted']} | {f(r['share_working'], 2)} | **{f(r['score'])}** | "
              f"{f(r['mean_acc_working'])} | {f(r['best_cv_acc'])} | {r.get('saved_to_lemur') or ''} |")

Path(f"{OUT}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print(f"{len(rows)} records, {len(measured)} measurements -> {OUT}.csv, {OUT}.md")
end = next(i for i, x in enumerate(md) if x.startswith("## q3: original router"))
print("\n".join(md[:end]))
