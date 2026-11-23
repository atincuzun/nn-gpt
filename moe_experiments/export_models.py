"""Export every measured generated CV model from the MoE router study.

One row per generated CV model that trained: which configuration (arm) and
epoch (round) produced it, and its CIFAR-10 accuracy after one training epoch.
Reads out/moex/<stage>/<arm>/experiment_result.json; prompts that produced no
trainable model have no accuracy and are left out.
"""
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "out" / "moex"
LABELS = {
    "s0/frozen": ("Untrained model (seed set A)", "untrained"),
    "s0/frozen_repeat": ("Exact repeat of epoch 0", "check"),
    "s0/noise_0.05": ("Router + small noise", "check"),
    "s0/noise_0.2": ("Router + medium noise", "check"),
    "s0/noise_1.0": ("Router + large noise", "check"),
    "s0/constant": ("Broken router", "check"),
    "s1/native": ("Original router, trained", "gate"),
    "s1/cat01": ("cat01 MLP branch (GELU)", "gate"),
    "s1/cat05": ("cat05 multiplicative modulation", "gate"),
    "s1/cat06": ("cat06 low-rank branch (GELU)", "gate"),
    "s1/cat08": ("cat08 LayerNorm-MLP branch", "gate"),
    "s1/cat12": ("cat12 SwiGLU branch", "gate"),
    "s1/cat14": ("cat14 sigmoid-gated branch", "gate"),
    "s1/native_lr1e-3": ("Original router, 10x learning rate", "gate"),
    "s1/cat01_lr1e-3": ("cat01, 10x learning rate", "gate"),
    "s2/lora": ("LoRA, original router untouched", "lora"),
    "s2/lora_native": ("LoRA + original router trained", "lora"),
    "s2/lora_best": ("LoRA + cat06", "lora"),
    "s2/lora_second": ("LoRA + cat01", "lora"),
    "s3/frozen": ("Untrained model (seed set B)", "untrained"),
    "s3/native": ("Original router, trained (seed set B)", "gate"),
    "s3/best": ("cat06 (seed set B)", "gate"),
    "s3/lora": ("LoRA (seed set B)", "lora"),
    "s3/lora_native": ("LoRA + original router (seed set B)", "lora"),
    "s3/lora_best": ("LoRA + cat06 (seed set B)", "lora"),
}

rows = []
for path in sorted(ROOT.glob("s[0-3]/*/experiment_result.json")):
    arm = f"{path.parent.parent.name}/{path.parent.name}"
    if arm not in LABELS:
        continue
    data = json.loads(path.read_text())
    label, group = LABELS[arm]
    for record in data.get("rounds", []):
        for slot in record["measurement"]["slots"]:
            if slot.get("status") != "measured" or slot.get("accuracy") is None:
                continue
            rows.append({
                "stage": arm.split("/")[0],
                "arm": arm,
                "label": label,
                "group": group,
                "epoch": record["round"],
                "prompt": slot["slot"],
                "accuracy": round(float(slot["accuracy"]), 4),
                "reference_accuracy": slot.get("baseline_accuracy"),
                "arm_complete": bool(data.get("complete")),
            })

meta = [
    {"label": "export_models.py", "value": Path(__file__).read_text(), "type": "code", "lang": "python"},
    {"label": "Input", "value": "out/moex/<stage>/<arm>/experiment_result.json on the workstation"},
    {"label": "Exported", "value": datetime.now().strftime("%Y-%m-%d %H:%M")},
]
(ROOT / "models.json").write_text(json.dumps({"rows": rows, "meta": meta}))
print(len(rows), "models from", len({r["arm"] for r in rows}), "configurations")
