"""Merge the NN-generation LoRA adapter into the bf16 backbone and save it.

QLoRA runs load the backbone 4-bit (NF4). Merging the adapter *after* that
(``--adapter`` with ``--load-in-4bit``) dequantizes, adds the LoRA delta and
re-quantizes: a delta smaller than half an NF4 step rounds back to the same
code, so most of the fine-tune vanishes (PEFT warns "Merge lora module to 4-bit
linear may get different generations due to rounding errors"). Measured: the
4-bit model then answers the generation prompt with prose reasoning instead of
``<nn>`` code, 0/8 valid.

Merging in bf16 first and quantizing the merged weights once keeps the
adapter in the weights NF4 sees. The tokenizer, chat template and generation
config are the backbone's own, so prompts render exactly as in every other run.

    PYTHONPATH=<overlay>:. .venv/bin/python moe_experiments/merge_adapter_bf16.py
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moe_experiments.dispatch import MODEL  # noqa: E402

TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                   "generation_config.json", "special_tokens_map.json")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path, default=ROOT / "out" / "lfm25_nn_gate_adapter")
    parser.add_argument("--output", type=Path, default=ROOT / "out" / "lfm25_nn_gate_merged_bf16")
    args = parser.parse_args()

    import torch
    from peft import PeftModel

    from moe_cycle.kernel_compat import ensure_device_aware_causal_conv1d

    ensure_device_aware_causal_conv1d()  # the probe forward runs on the CPU
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map={"": "cpu"},
        trust_remote_code=True, local_files_only=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    probe = tokenizer("def supported_hyperparameters():\n    return {'lr', 'momentum'}\n",
                      return_tensors="pt")
    with torch.no_grad():
        base_logits = model(**probe).logits.float()
    merged = PeftModel.from_pretrained(model, args.adapter, is_trainable=False,
                                       local_files_only=True).merge_and_unload(safe_merge=True)
    with torch.no_grad():
        merged_logits = merged(**probe).logits.float()
    args.output.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(args.output, safe_serialization=True, max_shard_size="5GB")
    for name in TOKENIZER_FILES:
        source = Path(args.model) / name
        if source.is_file():
            shutil.copyfile(source, args.output / name)
    (args.output / "MERGED_FROM.txt").write_text(
        f"base: {args.model}\nadapter: {args.adapter.resolve()}\nmerge: bf16, safe_merge=True\n",
        encoding="utf-8")
    del merged, model
    reloaded = AutoModelForCausalLM.from_pretrained(
        args.output, torch_dtype=torch.bfloat16, device_map={"": "cpu"},
        trust_remote_code=True, local_files_only=True,
    )
    with torch.no_grad():
        reloaded_logits = reloaded(**probe).logits.float()
    print(f"[MERGE] adapter effect max|merged-base| = "
          f"{(merged_logits - base_logits).abs().max().item():.4f}")
    print(f"[MERGE] reload exact: max|reloaded-merged| = "
          f"{(reloaded_logits - merged_logits).abs().max().item():.6f}")
    print(f"[MERGE] saved {args.output}")


if __name__ == "__main__":
    main()
