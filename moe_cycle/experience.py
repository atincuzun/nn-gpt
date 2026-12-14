"""On-policy experience for gate training: the LLM's own measured CV models.

Without this module every gate is trained on the fixed LEMUR corpus, rendered
with the *train* prompt config, so the CV accuracy a gate produces never
reaches its weights: it only ranks gates in the outer loop. Here every measured
slot of a round becomes a record

    exact generation prompt  ->  the evaluated <nn> code  ->  CIFAR accuracy

re-rendered from the slot's seed row with the *test* prompt config, i.e. the
prompt the generator actually answered. Records accumulate in a JSONL buffer
that persists across rounds, candidates and runs. Gate training then draws
batches from the reward-filtered buffer (optionally mixed with the corpus):
expert iteration / rejection-sampling fine-tuning on the model's own successes.

The completion is the *evaluated* code (after the pipeline's deterministic
repairs), wrapped as the ``<nn>`` block the generation prompt asks for and the
stopping criterion ends on.
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Iterable, Optional

SELECT_POLICIES = ("valid", "above_median", "improved", "top_quartile")


def _prompt_config(test_prompt_config: str | Path, conf_key: str) -> dict:
    path = Path(test_prompt_config)
    if not path.is_file():
        from ab.gpt.util.Const import conf_test_dir

        path = conf_test_dir / str(test_prompt_config)
    return json.loads(path.read_text(encoding="utf-8"))[conf_key]


def render_generation_messages(row: Any, conf: dict) -> list[dict[str, str]]:
    """The system/user messages nn_gen sends for this seed row (Tune.nn_gen)."""
    template = "".join(line + "\n" for line in conf["prompt"])
    para = {item["para"]: row[item["value"]] for item in conf["input_list"]}
    return [
        {"role": "system", "content": "\n".join(conf.get("system", []))},
        {"role": "user", "content": template.format(**para)},
    ]


def _slot_accuracy(slot: Path) -> Optional[float]:
    info = slot / "eval_info.json"
    if not info.is_file():
        return None
    try:
        results = json.loads(info.read_text(encoding="utf-8")).get("eval_results") or {}
    except (OSError, ValueError):
        return None
    accuracy = results.get("accuracy")
    return float(accuracy) if isinstance(accuracy, (int, float)) else None


def harvest_round(
    epoch_path: Path,
    conf: dict,
    *,
    origin: dict[str, Any],
) -> list[dict[str, Any]]:
    """Every measured slot under ``epoch_path/synth_nn`` as an experience record."""
    import pandas as pd

    records: list[dict[str, Any]] = []
    for slot in sorted(Path(epoch_path).glob("synth_nn/B*")):
        accuracy = _slot_accuracy(slot)
        code_file, frame = slot / "new_nn.py", slot / "dataframe.df"
        if accuracy is None or not code_file.is_file() or not frame.is_file():
            continue
        try:
            row = pd.read_pickle(frame)
            messages = render_generation_messages(row, conf)
        except Exception as exc:  # a seed row the template cannot render
            print(f"[EXPERIENCE] skip {slot}: {type(exc).__name__}: {exc}")
            continue
        code = code_file.read_text(encoding="utf-8").strip()
        code_sha1 = hashlib.sha1(code.encode("utf-8")).hexdigest()[:16]
        source_nn = str(row.get("nn", "?"))
        baseline = row.get("accuracy")
        records.append({
            "key": f"{source_nn}:{code_sha1}",
            "source_nn": source_nn,
            "messages": messages,
            "completion": f"<nn>\n{code}\n</nn>",
            "accuracy": accuracy,
            "baseline_accuracy": float(baseline) if isinstance(baseline, (int, float)) else None,
            "code_sha1": code_sha1,
            "origin": {**origin, "slot": slot.name, "path": str(slot)},
        })
    return records


class ExperienceBuffer:
    """Append-only JSONL store of experience records, deduplicated by key."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records, seen = [], set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            if record["key"] in seen:
                continue
            seen.add(record["key"])
            records.append(record)
        return records

    def add(self, records: Iterable[dict[str, Any]]) -> int:
        known = {record["key"] for record in self.load()}
        fresh = []
        for record in records:
            if record["key"] not in known:
                known.add(record["key"])
                fresh.append(record)
        if fresh:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                for record in fresh:
                    handle.write(json.dumps(record) + "\n")
        return len(fresh)


def select_experience(
    records: list[dict[str, Any]],
    policy: str,
    *,
    exclude_prompts: Optional[set[str]] = None,
    per_prompt_cap: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Reward filter. Thresholds are relative to the buffer, so they rise as it improves.

    ``per_prompt_cap`` keeps only the most accurate records of each prompt, so a
    few prompts with many near-identical successes cannot dominate training.
    """
    if policy not in SELECT_POLICIES:
        raise ValueError(f"unknown experience policy {policy!r}")
    pool = [
        record for record in records
        if not exclude_prompts or record["source_nn"] not in exclude_prompts
    ]
    if policy == "improved":
        pool = [
            record for record in pool
            if record["baseline_accuracy"] is not None
            and record["accuracy"] > record["baseline_accuracy"]
        ]
    elif policy != "valid" and pool:
        accuracies = sorted(record["accuracy"] for record in pool)
        quantile = 0.5 if policy == "above_median" else 0.75
        threshold = accuracies[int(quantile * (len(accuracies) - 1))]
        pool = [record for record in pool if record["accuracy"] >= threshold]
    if per_prompt_cap:
        by_prompt: dict[str, list[dict[str, Any]]] = {}
        for record in pool:
            by_prompt.setdefault(record["source_nn"], []).append(record)
        keep = {
            id(record)
            for group in by_prompt.values()
            for record in sorted(group, key=lambda r: -r["accuracy"])[:per_prompt_cap]
        }
        pool = [record for record in pool if id(record) in keep]
    return pool


def experience_rows(
    records: list[dict[str, Any]],
    tokenizer: Any,
    chat_bot: Any,
    *,
    context_length: int,
) -> list[dict[str, list[int]]]:
    """Tokenised rows with the prompt masked, rendered exactly as generation renders it."""
    rows = []
    for record in records:
        system, user = record["messages"][0]["content"], record["messages"][1]["content"]
        previous = chat_bot.system_prompt
        chat_bot.system_prompt = system or None
        try:
            prompt_text = chat_bot._prepare_pipeline_input(user)
        finally:
            chat_bot.system_prompt = previous
        prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
        completion_ids = tokenizer(
            record["completion"] + (tokenizer.eos_token or ""), add_special_tokens=False,
        )["input_ids"]
        if len(completion_ids) >= context_length:
            continue
        overflow = len(prompt_ids) + len(completion_ids) - context_length
        if overflow > 0:
            # Same rule as the corpus loader: trim the prompt, keep its first
            # two tokens (chat-template start) and the whole labelled completion.
            if overflow > len(prompt_ids) - 2:
                continue
            prompt_ids = prompt_ids[:2] + prompt_ids[2 + overflow:]
        input_ids = prompt_ids + completion_ids
        rows.append({
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "labels": [-100] * len(prompt_ids) + completion_ids,
        })
    return rows


def experience_loader(rows: list[dict], tokenizer: Any, *, batch_size: int, seed: int):
    from datasets import Dataset
    from torch.utils.data import DataLoader
    from transformers import DataCollatorForTokenClassification

    import torch

    collator = DataCollatorForTokenClassification(
        tokenizer=tokenizer, label_pad_token_id=-100, pad_to_multiple_of=8, return_tensors="pt",
    )
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(Dataset.from_list(rows), batch_size=batch_size, shuffle=True,
                      collate_fn=collator, generator=generator)


class MixedLoader:
    """Draw each batch from ``primary`` with probability ``mix``, else ``secondary``.

    Both training loops restart an exhausted iterator, so one pass is the
    longer of the two loaders; the draw sequence is seeded per pass.
    """

    def __init__(self, primary, secondary, mix: float, seed: int):
        self.primary, self.secondary, self.mix, self.seed = primary, secondary, mix, seed
        self._passes = 0

    def __len__(self) -> int:
        return max(len(self.primary), len(self.secondary) if self.secondary is not None else 0)

    def __iter__(self):
        rng = random.Random(self.seed + self._passes)
        self._passes += 1
        iterators = {"p": iter(self.primary), "s": iter(self.secondary) if self.secondary is not None else None}
        sources = {"p": self.primary, "s": self.secondary}
        for _ in range(len(self)):
            pick = "p" if self.secondary is None or rng.random() < self.mix else "s"
            try:
                yield next(iterators[pick])
            except StopIteration:
                iterators[pick] = iter(sources[pick])
                yield next(iterators[pick])


def build_training_loader(
    ctx: Any,
    args: Any,
    corpus_loader: Any,
    *,
    seed: int,
) -> tuple[Any, dict[str, Any]]:
    """The corpus loader, or a mix with the reward-filtered experience buffer.

    With ``--lemur-pairs`` the experience is the manifest of successful pairs
    saved to LEMUR (code read back from the database); every pair is already
    successful, so no further reward filter is applied.
    """
    pairs = getattr(args, "lemur_pairs", None)
    path = pairs if pairs is not None else getattr(args, "experience_file", None)
    mix = float(getattr(args, "experience_mix", 0.0) or 0.0)
    if path is None or mix <= 0.0:
        return corpus_loader, {"experience": False}
    if pairs is not None:
        from .lemur_pairs import load_tuning_records

        records = load_tuning_records(pairs)
        policy = "valid"
    else:
        records = ExperienceBuffer(path).load()
        policy = args.experience_select
    excluded = set(getattr(args, "experience_exclude_prompts", None) or [])
    selected = select_experience(records, policy, exclude_prompts=excluded,
                                 per_prompt_cap=getattr(args, "experience_per_prompt_cap", None))
    rows = experience_rows(selected, ctx.tokenizer, ctx.chat_bot, context_length=args.max_length)
    if not rows:
        if mix >= 1.0:
            # Pairs-only training without pairs would silently become corpus
            # training; the round trains nothing instead.
            print(f"[EXPERIENCE] no usable records in {path} (policy {policy}); "
                  "mix is 1.0, so this round trains nothing")
            return None, {"experience": False, "buffer_records": len(records),
                          "skipped": "no usable records"}
        print(f"[EXPERIENCE] no usable records in {path} (policy {policy}); "
              "training on the corpus only")
        return corpus_loader, {"experience": False, "buffer_records": len(records)}
    loader = experience_loader(rows, ctx.tokenizer, batch_size=args.batch_size, seed=seed)
    accuracies = [record["accuracy"] for record in selected]
    info = {
        "experience": True,
        "buffer_records": len(records),
        "selected_records": len(selected),
        "rows": len(rows),
        "policy": policy,
        "source": "lemur_pairs" if pairs is not None else "experience_file",
        "per_prompt_cap": getattr(args, "experience_per_prompt_cap", None),
        "mix": mix,
        "excluded_prompts": len(excluded),
        "selected_mean_accuracy": sum(accuracies) / len(accuracies),
        "selected_min_accuracy": min(accuracies),
        "distinct_prompts": len({record["source_nn"] for record in selected}),
    }
    print(f"[EXPERIENCE] training mix {mix:.2f}: {info['rows']} rows from {info['selected_records']}/"
          f"{info['buffer_records']} records ({info['source']}, {policy}, mean acc "
          f"{info['selected_mean_accuracy']:.3f}, {info['distinct_prompts']} prompts)")
    passes = getattr(args, "experience_max_passes", None)
    if passes and mix >= 1.0:
        import math

        per_step = max(1, int(args.batch_size) * int(getattr(args, "grad_accum", 1) or 1))
        info["max_steps"] = max(1, math.ceil(float(passes) * len(rows) / per_step))
        info["max_passes"] = float(passes)
    if mix >= 1.0:
        return MixedLoader(loader, None, 1.0, seed), info
    return MixedLoader(loader, corpus_loader, mix, seed), info


def harvest_into_buffer(ctx: Any, args: Any, epoch_path: Path, origin: dict[str, Any]) -> int:
    """Append a measured round to the experience buffer when harvesting is on."""
    path = getattr(args, "experience_file", None)
    if path is None or not getattr(args, "experience_harvest", False):
        return 0
    conf = _prompt_config(args.test_prompt_config, args.conf_keys[0])
    added = ExperienceBuffer(path).add(harvest_round(epoch_path, conf, origin=origin))
    print(f"[EXPERIENCE] harvested {added} new record(s) from {epoch_path} into {path}")
    return added


def add_experience_arguments(parser: Any) -> None:
    group = parser.add_argument_group("on-policy experience")
    group.add_argument("--experience-file", type=Path,
                       help="JSONL buffer of the LLM's own measured CV models (persists across runs)")
    group.add_argument("--experience-mix", type=float, default=0.0,
                       help="Fraction of gate-training batches drawn from the buffer (0 = corpus only, "
                       "1 = buffer only)")
    group.add_argument("--experience-select", choices=SELECT_POLICIES, default="above_median",
                       help="Reward filter applied to the buffer before training")
    group.add_argument("--experience-per-prompt-cap", type=int, default=None,
                       help="Keep at most this many (most accurate) records per prompt")
    group.add_argument("--experience-max-passes", type=float, default=None,
                       help="With --experience-mix 1.0: cap a round's optimizer steps at this many "
                       "passes over the selected records (a small pair set is not repeated "
                       "--gate-train-steps times)")
    group.add_argument("--experience-harvest", action="store_true",
                       help="Append every measured round's own CV models to the buffer")
    group.add_argument("--experience-exclude-prompts", nargs="*", default=None,
                       help="Seed model names whose records never enter training (held-out prompts)")
