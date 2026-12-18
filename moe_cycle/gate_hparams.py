"""Gate training hyperparameters, handled as nn-gpt handles a CV model's ``prm``.

In nn-gpt a CV model's training hyperparameters are part of the model, not of
the experiment:

* the generation prompt shows the reference model with its hyperparameters
  (``test/NN_gen.json``: ``<hp>{prm}</hp>``),
* the LLM answers with its own hyperparameters next to the code
  (``<hp>...</hp>``; obligatory keys = the model's ``supported_hyperparameters()``),
* the model is trained with them and the run is stored in LEMUR with them
  (the stat row's ``prm``),
* training pairs show the lower model's ``prm`` and teach the higher model's
  ``<hp>{addon_prm}</hp>`` with its code (``train/NN_gen.json``),
* a network is represented by its best stat row (``lemur.data(only_best_accuracy=True)``),
  so a network trained once with a poor setting is not judged by that run.

This module applies the same to replacement gates (``--gate-hparams llm``). A
gate's hyperparameters are ``lr`` (AdamW learning rate of the gate parameters)
and ``momentum`` (AdamW's first beta, its momentum term; 0.9 = AdamW's default,
what every gate measured before this change was trained with). Gates that have
no LLM answer (the original router, hand-written gates, gate files) are trained
with the run's defaults ``--gate-learning-rate`` / ``--gate-momentum``. With
``--gate-hparams fixed`` every gate uses the run's defaults (behaviour before).
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

#: hyperparameters the gate trainer can apply
GATE_HP_KEYS = ("lr", "momentum")
#: AdamW's default first beta; the momentum of every gate trained before ``prm`` hyperparameters
DEFAULT_MOMENTUM = 0.9
LR_RANGE = (0.0, 1.0)          # exclusive, inclusive
MOMENTUM_RANGE = (0.0, 1.0)    # inclusive, exclusive

_HP_RE = re.compile(r"<hp\b[^>]*>([\s\S]*?)</hp\s*>", re.IGNORECASE)


def hparams_mode(args: Any) -> str:
    """'llm' or 'fixed'. The CLI default is 'llm'; an argument namespace without the
    option (older callers, tests) keeps the behaviour from before: 'fixed'."""
    return getattr(args, "gate_hparams", None) or "fixed"


def default_hparams(args: Any) -> dict:
    """The run's default gate hyperparameters (gates without an LLM answer)."""
    return {"lr": float(getattr(args, "gate_learning_rate", 1e-4)),
            "momentum": float(getattr(args, "gate_momentum", DEFAULT_MOMENTUM))}


def parse_hparams(raw: str) -> dict | None:
    """The first ``<hp>{json}</hp>`` block of an LLM answer, or None when absent."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw or "", flags=re.IGNORECASE)
    match = _HP_RE.search(cleaned)
    if match is None:
        return None
    text = match.group(1).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).strip()
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise ValueError(f"<hp> is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("<hp> must be a JSON object")
    return value


def declared_hparams(source: str) -> set:
    """The set returned by the gate's module-level ``supported_hyperparameters()``."""
    namespace: dict[str, Any] = {"__name__": "_gate_hparams_probe"}
    exec(compile(source, "<gate-hparams>", "exec"), namespace)
    supported = namespace.get("supported_hyperparameters")
    if not callable(supported):
        raise ValueError("gate defines no supported_hyperparameters()")
    value = supported()
    if not isinstance(value, set):
        raise ValueError("supported_hyperparameters() must return a set")
    return {str(key) for key in value}


def validate_hparams(hp: dict | None, supported: set) -> dict:
    """nn-gpt's <hp> rule for a gate: exactly the declared keys, usable values.

    Raises ValueError (the proposal is then retried, as an unusable CV-model
    <hp> fails in nn-gpt) and returns the normalized ``{"lr", "momentum"}`` dict.
    """
    if hp is None:
        raise ValueError("missing <hp>{...}</hp> with the gate's training hyperparameters")
    unknown = set(supported) - set(GATE_HP_KEYS)
    if unknown:
        raise ValueError(f"supported_hyperparameters() declares {sorted(unknown)}; the gate trainer "
                         f"only applies {list(GATE_HP_KEYS)}")
    if "lr" not in supported:
        raise ValueError("supported_hyperparameters() must include 'lr'")
    keys = set(hp)
    if keys != set(supported):
        raise ValueError(f"<hp> keys {sorted(keys)} must be exactly supported_hyperparameters() "
                         f"{sorted(supported)}")
    out = {}
    for key in supported:
        try:
            out[key] = float(hp[key])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"<hp> {key} must be a number, got {hp[key]!r}") from exc
        if not math.isfinite(out[key]):
            raise ValueError(f"<hp> {key} must be finite")
    if not (LR_RANGE[0] < out["lr"] <= LR_RANGE[1]):
        raise ValueError(f"<hp> lr must be in ({LR_RANGE[0]}, {LR_RANGE[1]}], got {out['lr']}")
    out.setdefault("momentum", DEFAULT_MOMENTUM)
    if not (MOMENTUM_RANGE[0] <= out["momentum"] < MOMENTUM_RANGE[1]):
        raise ValueError(f"<hp> momentum must be in [{MOMENTUM_RANGE[0]}, {MOMENTUM_RANGE[1]}), "
                         f"got {out['momentum']}")
    return {"lr": out["lr"], "momentum": out["momentum"]}


def hparams_from_prm(prm: dict | None) -> dict | None:
    """The gate hyperparameters of a LEMUR stat row's prm (None when it has no lr).

    Rows saved before this change store ``lr`` only; they were trained with
    AdamW's default first beta, so their momentum is 0.9.
    """
    if not isinstance(prm, dict) or prm.get("lr") is None:
        return None
    try:
        return {"lr": float(prm["lr"]), "momentum": float(prm.get("momentum", DEFAULT_MOMENTUM))}
    except (TypeError, ValueError):
        return None


def hparams_from_record(record: dict | None) -> dict | None:
    """The hyperparameters a stored gate record was trained with."""
    if not isinstance(record, dict):
        return None
    hp = record.get("gate_hparams")
    if isinstance(hp, dict) and hp.get("lr") is not None:
        return {"lr": float(hp["lr"]), "momentum": float(hp.get("momentum", DEFAULT_MOMENTUM))}
    lr = (record.get("protocol") or {}).get("gate_learning_rate")
    return {"lr": float(lr), "momentum": DEFAULT_MOMENTUM} if lr is not None else None


def format_hparams(hp: dict | None) -> str:
    """The JSON shown between <hp> and </hp> (stable key order)."""
    if not hp:
        return ""
    return json.dumps({key: hp[key] for key in GATE_HP_KEYS if key in hp})


def gate_optimizer(installs, hp: dict, *, weight_decay: float = 0.01,
                   master_weights: bool = True):
    """AdamW over the replacement-gate parameters with the gate's own lr and momentum.

    ``master_weights`` (``--gate-master-weights fp32``, the default): AdamW updates
    float32 master copies of the gate's bf16 parameters (``MasterWeightAdamW``),
    so updates smaller than bf16's resolution accumulate instead of being rounded
    away. ``False`` = AdamW directly on the bf16 parameters (every gate measured
    before 18 Dec 2026).
    """
    import torch

    from moe_gate_only.training import MasterWeightAdamW, gate_parameters

    parameters = gate_parameters(installs)
    if not parameters:
        raise ValueError("No trainable replacement-gate parameters were found")
    optimizer_class = MasterWeightAdamW if master_weights else torch.optim.AdamW
    return optimizer_class(parameters, lr=float(hp["lr"]),
                           betas=(float(hp.get("momentum", DEFAULT_MOMENTUM)), 0.999),
                           weight_decay=weight_decay)
