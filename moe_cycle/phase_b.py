"""Outer-loop SFT: train the gate proposer itself on measured gate outcomes.

Reuses ``ab.gpt.util.llm.LoRA`` for adapter attachment and training. Phase B
supplies pre-tokenized rows with the prompt labels already masked, so
``LoRA.train`` pads them for the standard Trainer without re-tokenizing.

Deliberate deviations, each required by the gate cycle:
- Router modules stay adapter-free: ``find_all_linear_names`` results exclude
  ``gate`` for the same reason LoRA.py itself excludes ``lm_head`` — the
  routing head is what candidate gates replace and must never be adapted.
- Cross-run continuation follows the Tune.py pattern (L1139-1142): the newest
  adapter persisted under ``--gate-store/proposer`` is merged into the base
  before a fresh adapter is attached, so proposer weights compound across runs.
- SFT examples are LEMUR-CV style: the lower-scoring gate's code + accuracy
  are the prompt context, the higher-scoring gate is the completion.
- DPO mode (opt-in, ``--gate-sft-mode dpo``) keeps a manual contrastive loop:
  it needs pairwise policy/reference log-probabilities that SFTTrainer does
  not expose.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Attention projections only. The MoE router ("gate") and expert MLPs must
# never receive adapters: routers are replaced by the candidate gates and
# adapters there would confound the measurement.
PROPOSER_LORA_TARGETS = (
    "in_proj",
    "q_proj",
    "k_proj",
    "v_proj",
    "q_a_proj",
    "q_b_proj",
    "kv_a_proj_with_mqa",
    "kv_b_proj",
    "o_proj",
    "out_proj",
)


def _is_kbit_loaded(model: Any) -> bool:
    """True for a bitsandbytes 4-/8-bit loaded backbone (QLoRA territory)."""
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        return True
    return any(type(module).__name__ in ("Linear4bit", "Linear8bitLt") for module in model.modules())


def wrap_proposer_with_lora(session: Any, args: Any, merge_from: Path | None = None) -> Any:
    """Attach the proposer LoRA using the original LoRA path machinery.

    When ``merge_from`` points at a previously saved proposer adapter, it is
    merged into the base model first (Tune.py L1139-1142 pattern) so weights
    compound across runs; a fresh adapter is then attached for this run.
    Must run before the ChatBot is constructed. Returns the PEFT-wrapped
    model, which becomes ``session.model``; the tuner is stashed on
    ``session.proposer_tuner`` for the SFT batches.
    """
    import torch
    from ab.gpt.util.llm.LoRA import LoRA as ProposerTuner, find_all_linear_names
    from trl import SFTConfig

    model = session.model
    if merge_from is not None:
        from peft import PeftModel

        print(f"[GATE SEARCH] outer-loop SFT: merging persisted proposer adapter {merge_from}")
        model = PeftModel.from_pretrained(model, merge_from, is_trainable=True).merge_and_unload()

    # nn-gpt's Tune target modules (attention + MLP projections), in LFM2's names
    # (--gate-sft-target-modules); names the model does not have are dropped.
    present = set(find_all_linear_names(model))
    wanted = list(getattr(args, "gate_sft_target_modules", None) or sorted(present - {"gate", "module"}))
    targets = [name for name in wanted if name.split(".")[-1] in present]
    if not targets:
        raise RuntimeError(f"None of the proposer LoRA target modules {wanted} exist in the model")
    print(f"[GATE SEARCH] outer-loop SFT: LoRA targets {targets} (routers excluded)")
    # Plain LoRA, not the DoRA of create_peft_config: DoRA on LFM2's short-conv
    # in_proj makes every logit NaN at attach time (reproduced; plain LoRA on
    # the same modules is exact), which crashed the moex s4/sft arms.
    from peft import LoraConfig

    rank = int(getattr(args, "gate_sft_rank", 32))
    peft_config = LoraConfig(
        r=rank,
        lora_alpha=float(getattr(args, "gate_sft_alpha", 32.0)),
        target_modules=targets,
        lora_dropout=float(getattr(args, "gate_sft_dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        use_dora=False,
    )
    steps = getattr(args, "gate_sft_steps", None)
    training_args = SFTConfig(
        output_dir="proposer_sft_tmp",
        **({"max_steps": int(steps)} if steps else {"num_train_epochs": float(getattr(args, "gate_sft_epochs", 3.0))}),
        learning_rate=args.gate_sft_lr,
        weight_decay=float(getattr(args, "gate_sft_weight_decay", 0.01)),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=int(getattr(args, "gate_sft_grad_accum", 8)),
        warmup_steps=int(getattr(args, "gate_sft_warmup_steps", 5)),
        lr_scheduler_type=getattr(args, "gate_sft_scheduler", "cosine"),
        optim=getattr(args, "gate_sft_optim", "paged_adamw_8bit"),
        max_grad_norm=float(getattr(args, "gate_sft_max_grad_norm", 1.0)),
        gradient_checkpointing=True,
        bf16=True,
        use_cpu=model.device.type == "cpu" and not torch.cuda.is_available(),
        save_strategy="no",
        logging_steps=5,
        report_to=[],
        seed=args.seed,
    )
    import ab.gpt.util.llm.LoRA as lora_module

    if _is_kbit_loaded(model):
        # QLoRA: a bitsandbytes 4-bit (or 8-bit) base with plain LoRA adapters.
        # LoRA.__init__ runs the standard prepare_model_for_kbit_training, as
        # every nn-gpt QLoRA tuning run does.
        print("[GATE SEARCH] outer-loop SFT: QLoRA (k-bit base, plain LoRA adapters)")
        base_dtypes = {id(p): p.dtype for p in model.parameters()}
        tuner = ProposerTuner(
            model,
            session.tokenizer,
            training_args=training_args,
            peft_config=peft_config,
            use_unsloth=False,
        )
        # prepare_model_for_kbit_training upcast every non-quantized bf16
        # parameter (embeddings, norms, routers, conv) to float32. The custom
        # NF4 expert stacks still dequantize to bf16, so float32 hidden states
        # crash their batched matmul at generation time ("expected scalar type
        # BFloat16 but found Float", q2 keepbest_sft 2026-12-13), and the
        # upcast costs VRAM and changes routing precision versus every other
        # arm. Restore the frozen base to its load dtype; the LoRA adapters are
        # new parameters and stay float32 (PEFT casts around them).
        restored = 0
        for parameter in tuner.peft_model.parameters():
            original = base_dtypes.get(id(parameter))
            if original is not None and original != parameter.dtype and parameter.dtype.is_floating_point:
                parameter.data = parameter.data.to(original)
                restored += 1
        print(f"[GATE SEARCH] outer-loop SFT: restored {restored} base parameter(s) to their load dtype")
    else:
        # LoRA.__init__ runs prepare_model_for_kbit_training, which upcasts
        # every bf16 parameter to float32. A backbone that is not
        # bitsandbytes-loaded (experts are int8 parametrizations, everything
        # else bf16) gains nothing from it but VRAM use and a different
        # precision than every other arm. Skip it for this construction only.
        original_prepare = lora_module.prepare_model_for_kbit_training
        lora_module.prepare_model_for_kbit_training = lambda m, *a, **k: m
        try:
            tuner = ProposerTuner(
                model,
                session.tokenizer,
                training_args=training_args,
                peft_config=peft_config,
                use_unsloth=False,
            )
        finally:
            lora_module.prepare_model_for_kbit_training = original_prepare
    # The skipped preparation also made embedding outputs require grad, which
    # reentrant gradient checkpointing needs for the adapters to get gradients.
    if hasattr(tuner.peft_model, "enable_input_require_grads"):
        tuner.peft_model.enable_input_require_grads()
    for parameter in tuner.peft_model.parameters():
        parameter.requires_grad_(False)
    session.model = tuner.peft_model
    session.proposer_tuner = tuner
    return tuner.peft_model


def strip_training_wrappers(model: Any) -> int:
    """Undo the forward wrapper the trainer's Accelerate leaves on the model.

    For mixed-precision training Accelerate replaces ``model.forward`` with an
    autocast wrapper (keeping ``model._original_forward``) and never restores
    it. Every later call through the outer model then runs under autocast,
    which flips MoE expert choices: measured 2026-12-14, the adapter-disabled
    LLM differed from its pre-SFT output by 3.28 logits after 4 SFT steps, and
    by 0.0 once the wrapper was removed. Returns the number of modules fixed.
    """
    fixed = 0
    candidates = [model]
    get_base = getattr(model, "get_base_model", None)
    if callable(get_base):
        candidates.append(get_base())
    for module in candidates:
        if not hasattr(module, "__dict__"):
            continue
        original = module.__dict__.pop("_original_forward", None)
        if original is None:
            continue
        if getattr(original, "__func__", None) is type(module).forward:
            module.__dict__.pop("forward", None)
        else:
            module.forward = original
        fixed += 1
    return fixed


class ScorerChangedError(RuntimeError):
    """The gate scorer (adapter-disabled LLM) no longer reproduces its setup output."""


def load_proposer_adapter(model: Any, adapter_dir: Path) -> dict:
    """Load a persisted proposer adapter into the freshly attached one (no merge).

    Used under ``--gate-scoring-adapters off``: merging would change the
    backbone, i.e. the gate scorer; loading keeps the proposer's training in
    the (disableable) adapter. Ranks/targets must match the fresh adapter.
    """
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights

    state = load_peft_weights(str(adapter_dir), device="cpu")
    result = set_peft_model_state_dict(model, state)
    unexpected = list(getattr(result, "unexpected_keys", []) or [])
    if unexpected:
        raise RuntimeError(
            f"persisted proposer adapter {adapter_dir} does not match the attached adapter "
            f"({len(unexpected)} unexpected keys, e.g. {unexpected[:3]})"
        )
    print(f"[GATE SEARCH] outer-loop SFT: loaded persisted proposer adapter {adapter_dir} "
          f"({len(state)} tensors, not merged: the gate scorer stays the base model)")
    return {"tensors": len(state)}


def llm_version(model: Any, args: Any, merged_from: str | None = None) -> str:
    """Fingerprint of the proposer state that authored/measured gates.

    Covers the base model identity, the lineage it continues from, and the
    current adapter weights, so every training batch produces a new version
    even though the backbone is frozen. Without an adapter it reduces to the
    model identity plus merge lineage.
    """
    digest = hashlib.sha256()
    digest.update(str(getattr(args, "model", "")).encode("utf-8"))
    if merged_from:
        digest.update(f"continued-from:{merged_from}".encode("utf-8"))
    if getattr(model, "peft_config", None) is not None:
        for name, parameter in sorted(model.named_parameters()):
            if ".lora_" in name:
                digest.update(name.encode("utf-8"))
                digest.update(parameter.detach().float().cpu().numpy().tobytes())
        return f"lora-{digest.hexdigest()[:16]}"
    return f"base-{digest.hexdigest()[:16]}"


@dataclass
class PairBatch:
    """Tokenised (lower, higher) pair with completion labels masked to -100."""

    lower_ids: list[int]
    higher_ids: list[int]
    lower_labels: list[int]
    higher_labels: list[int]


def _tokenise_pair(
    pair: dict[str, Any], tokenizer: Any, shapes: Any, *, include_lower: bool = True,
    inherit_reference: bool = False, with_hparams: bool = False,
) -> PairBatch:
    from .gate_prompt import gate_sft_examples

    example = gate_sft_examples([pair], shapes, inherit_reference=inherit_reference,
                                with_hparams=with_hparams)[0]
    messages = example["messages"]
    prompt_text = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True,
    )
    completion = messages[-1]["content"]
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]

    def build(completion_ids: list[int]) -> tuple[list[int], list[int]]:
        ids = list(prompt_ids) + list(completion_ids)
        labels = [-100] * len(prompt_ids) + list(completion_ids)
        return ids, labels

    # The lower side is only needed for the DPO contrast; SFT imitates the
    # winner alone (the loser text is embedded in the shared prompt), so
    # tokenising it there would be dead work.
    if include_lower:
        lower_ids, lower_labels = build(
            tokenizer(pair["lower_source"], add_special_tokens=False)["input_ids"]
        )
    else:
        lower_ids, lower_labels = [], []
    higher_ids, higher_labels = build(
        tokenizer(completion + tokenizer.eos_token, add_special_tokens=False)["input_ids"]
    )
    return PairBatch(lower_ids, higher_ids, lower_labels, higher_labels)


def build_pair_batches(
    pairs: list[dict[str, Any]], tokenizer: Any, shapes: Any, *,
    include_lower: bool = True, inherit_reference: bool = False,
    with_hparams: bool = False,
) -> list[PairBatch]:
    return [
        _tokenise_pair(
            pair, tokenizer, shapes,
            include_lower=include_lower, inherit_reference=inherit_reference,
            with_hparams=with_hparams,
        )
        for pair in pairs
    ]


def _completion_logprob_tensor(model: Any, input_ids: list[int], labels: list[int]):
    """Sum (as a tensor) of token log-probabilities on unmasked labels."""
    import torch

    device = next(model.parameters()).device
    ids = torch.tensor([input_ids], device=device)
    logits = model(input_ids=ids).logits[0, :-1].float()
    targets = torch.tensor([labels], device=device)[0, 1:]
    mask = targets != -100
    if not mask.any():
        return torch.zeros((), device=device, requires_grad=True)
    log_probs = torch.log_softmax(logits[mask], dim=-1)
    picked = targets[mask]
    return log_probs.gather(1, picked.unsqueeze(1)).sum()


def train_proposer(
    session: Any,
    tokenizer: Any,
    pairs: list[dict[str, Any]],
    args: Any,
    shapes: Any,
    output_dir: Path,
) -> dict[str, Any]:
    """One outer-loop SFT batch on the accumulated gate pairs.

    SFT mode (default) delegates to ``ab.gpt.util.llm.LoRA.LoRA.train`` with
    pre-tokenized completion labels. DPO mode keeps the manual contrastive
    loop (policy vs adapter-disabled reference).
    Only LoRA parameters ever train; the backbone stays frozen.
    """
    import torch
    import torch.nn.functional as F

    model = session.model
    inherit_reference = getattr(args, "gate_carry_forward", None) is not None
    from .gate_hparams import hparams_mode

    batches = build_pair_batches(
        pairs, tokenizer, shapes, include_lower=(args.gate_sft_mode == "dpo"),
        inherit_reference=inherit_reference,
        # as train/NN_gen.json: reference prm in the prompt, <hp>{addon_prm}</hp> in the target
        with_hparams=hparams_mode(args) == "llm",
    )
    if not batches:
        raise RuntimeError("Outer-loop SFT received no tokenisable gate pairs")

    lora_parameters = [
        parameter for name, parameter in model.named_parameters() if ".lora_" in name
    ]
    if not lora_parameters:
        raise RuntimeError("Proposer model has no LoRA parameters to train")
    for parameter in lora_parameters:
        parameter.requires_grad_(True)

    if args.gate_sft_mode == "dpo":
        import math

        dpo_steps = args.gate_sft_steps or max(1, math.ceil(float(getattr(args, "gate_sft_epochs", 3.0)) * len(batches)))
        optimizer = torch.optim.AdamW(lora_parameters, lr=args.gate_sft_lr)
        model.train()
        model.config.use_cache = False
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

        beta = 0.1
        losses: list[float] = []
        preferences_correct = 0
        for step in range(1, dpo_steps + 1):
            batch = batches[(step - 1) % len(batches)]
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), model.disable_adapter():
                ref_higher = _completion_logprob_tensor(
                    model, batch.higher_ids, batch.higher_labels
                ).item()
                ref_lower = _completion_logprob_tensor(
                    model, batch.lower_ids, batch.lower_labels
                ).item()
            policy_higher = _completion_logprob_tensor(
                model, batch.higher_ids, batch.higher_labels
            )
            policy_lower = _completion_logprob_tensor(
                model, batch.lower_ids, batch.lower_labels
            )
            margin = beta * (
                (policy_higher - ref_higher) - (policy_lower - ref_lower)
            )
            loss = -F.logsigmoid(margin)
            if policy_higher.item() > policy_lower.item():
                preferences_correct += 1
            losses.append(float(loss.item()))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_parameters, 1.0)
            optimizer.step()
            if step % 5 == 0 or step == dpo_steps:
                recent = sum(losses[-5:]) / len(losses[-5:])
                print(
                    f"[GATE SEARCH] outer-loop SFT (dpo) step {step}/{dpo_steps} "
                    f"loss={recent:.6f} pair_accuracy={preferences_correct / step:.3f}"
                )
        summary = {
            "mode": "dpo",
            "steps": dpo_steps,
            "pairs": len(batches),
            "mean_loss": sum(losses) / len(losses),
            "pair_accuracy": preferences_correct / dpo_steps,
        }
    else:
        tuner = getattr(session, "proposer_tuner", None)
        if tuner is None:
            raise RuntimeError(
                "Outer-loop SFT needs session.proposer_tuner (attach it with "
                "wrap_proposer_with_lora before training)"
            )
        from datasets import Dataset as HFDataset

        # The chat template and loss mask are already applied; LoRA.train
        # only pads these rows, rather than rendering and masking them again.
        rows = []
        max_length = int(getattr(args, "max_length", 0) or 0)
        for pair_batch in batches:
            ids, labels = pair_batch.higher_ids, pair_batch.higher_labels
            if max_length and len(ids) > max_length:
                # Keep the tail: the completion is the supervision target and
                # prompts are the long part (they embed the reference gate).
                ids, labels = ids[-max_length:], labels[-max_length:]
            rows.append({"input_ids": ids, "labels": labels})
        tuner.train(
            HFDataset.from_list(rows),
            tokenizer,
            str(Path(output_dir)),
            train_on_completions_only=True,
        )
        summary = {
            "mode": "sft",
            "steps": args.gate_sft_steps or f"{getattr(args, 'gate_sft_epochs', 3.0)} epochs",
            "pairs": len(rows),
            "trainer": "ab.gpt.util.llm.LoRA.LoRA.train (plain Trainer on pre-tokenized rows)",
        }

    for parameter in lora_parameters:
        parameter.requires_grad_(False)
    model.eval()
    model.config.use_cache = True

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    summary["output_dir"] = str(output_dir)
    (output_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[GATE SEARCH] outer-loop SFT: adapter saved {output_dir}")
    return summary
