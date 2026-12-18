"""q5t / q5ta: outer loop at test size, designs per condition (read-only).

Per condition: designs finished, valid gate code (generation succeeded within 8 attempts),
gates that installed and were scored (4 CV models each, so the score itself is not
informative here), the <hp> the LLM wrote with its valid designs, and failure reasons.

    python3 moe_experiments/q3_scripts/q5t_analysis.py
"""
import collections
import json
import re
from pathlib import Path

ROOT = Path("out/gatex")
for stage, label in (("q5t", "Tune target names"), ("q5ta", "all linear layers")):
    rows = collections.defaultdict(lambda: {"designs": 0, "valid": 0, "scored": 0, "hp": [], "fail": collections.Counter()})
    for run in sorted((ROOT / stage).glob("L?_c*_p*")):
        cond = run.name.split("_")[0]
        for rec in (run / "gate_store").glob("*/record.json"):
            r = json.loads(rec.read_text(encoding="utf-8"))
            if r.get("kind") != "llm" or r.get("running"):
                continue
            row = rows[cond]
            row["designs"] += 1
            failure = r.get("failure") or ""
            if failure.startswith("RuntimeError: LLM did not generate a valid gate"):
                reason = failure.split("attempts: ", 1)[-1].split(";")[0]
                row["fail"][re.sub(r"line \d+", "line N", reason)[:70]] += 1
                continue
            row["valid"] += 1
            if isinstance((r.get("score") or {}).get("accuracy"), float):
                row["scored"] += 1
            elif failure:
                row["fail"]["after generation: " + failure[:60]] += 1
            hp = r.get("gate_hparams") or {}
            if hp:
                row["hp"].append((hp.get("lr"), hp.get("momentum")))
    for cond, row in sorted(rows.items()):
        name = f"{stage} {cond}" + ("" if cond == "L0" else f" (LoRA: {label})")
        print(f"{name}: {row['designs']} designs, {row['valid']} valid gate code "
              f"({row['valid'] / max(row['designs'], 1):.0%}), {row['scored']} installed and scored")
        if row["hp"]:
            print("   <hp> of valid designs (lr, momentum):", collections.Counter(row["hp"]).most_common(6))
        for reason, n in row["fail"].most_common(4):
            print(f"   {n:3d} x {reason}")
