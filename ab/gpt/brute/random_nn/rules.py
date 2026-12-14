"""Deterministic knowledge used to match and correct operation settings.

Three kinds of settings matter to the resolver:

- **Input-derived** settings are read from an input tensor (``in_features``
  is the last axis of the input). They are never sampled. They are recomputed
  every time the graph is replayed, so a change upstream propagates to every
  consumer automatically.
- **Width** settings choose the size of one output axis (``out_features``
  sets the last axis). The resolver edits these on a producer when a consumer
  needs a different size: this is the backward correction.
- **Free** settings (kernel size, stride, dim, ...) are sampled from small
  candidate sets. When the first sample fails, the resolver brute-forces the
  candidate space.

The nn-dataset contract adds a few fixed rules: axis 0 is the batch axis, so
no setting may reduce, flatten, or concatenate over it, and recurrent layers
run batch-first. Nothing is in-place, because a value can feed several nodes.
"""

from __future__ import annotations

import dataclasses
import itertools
import random
from typing import Any

import torch

# name -> (tensor input index, axis of that input, wrap)
INPUT_DERIVED: dict[str, tuple[int, int, str]] = {
    "in_features": (0, -1, "int"),
    "in1_features": (0, -1, "int"),
    "in2_features": (1, -1, "int"),
    "input_size": (0, -1, "int"),
    "input_dim": (0, -1, "int"),
    "embed_dim": (0, -1, "int"),
    "d_model": (0, -1, "int"),
    "in_channels": (0, 1, "int"),
    "num_features": (0, 1, "int"),
    "num_channels": (0, 1, "int"),
    "normalized_shape": (0, -1, "list"),
}

# name -> output axis whose size the setting chooses
WIDTH_SETTINGS: dict[str, int] = {
    "out_features": -1,
    "out_channels": 1,
    "hidden_size": -1,
    "embedding_dim": -1,
}

# Fixed by the nn-dataset contract, not sampled.
CONTRACT_FIXED: dict[str, Any] = {
    "batch_first": True,
    "inplace": False,
    "start_dim": 1,
}

FREE_CHOICES: dict[str, list[Any]] = {
    "kernel_size": [1, 2, 3, 5],
    "stride": [1, 2],
    "padding": [0, 1, 2],
    "dilation": [1, 2],
    "p": [0.0, 0.1, 0.25, 0.5],
    "num_heads": [1, 2, 4, 8],
    "nhead": [1, 2, 4, 8],
    "num_layers": [1, 2],
    "num_groups": [1, 2, 4, 8],
    "groups": [1, 2, 4],
    "output_size": [1, 2, 4],
    "bias": [True, False],
    "end_dim": [-1],
}

# Settings whose value is an axis index of the first tensor input.
AXIS_SETTINGS = {"dim", "axis"}


def dim_choices(rank: int) -> list[int]:
    """Axis candidates that never touch the batch axis."""

    if rank <= 1:
        return [-1]
    return sorted(set(range(1, rank)) | {-1})


@dataclasses.dataclass
class SettingPlan:
    """Concrete settings for one node plus where each came from."""

    values: dict[str, Any]
    provenance: dict[str, dict[str, Any]]
    free_space: dict[str, list[Any]]


def _tensor_inputs(inputs: list[Any]) -> list[torch.Tensor]:
    tensors: list[torch.Tensor] = []
    for item in inputs:
        if isinstance(item, torch.Tensor):
            tensors.append(item)
        elif isinstance(item, (list, tuple)):
            tensors.extend(t for t in item if isinstance(t, torch.Tensor))
    return tensors


def derive(name: str, tensors: list[torch.Tensor]) -> tuple[Any, dict[str, Any]] | None:
    rule = INPUT_DERIVED.get(name)
    if rule is None:
        return None
    index, axis, wrap = rule
    if index >= len(tensors):
        return None
    tensor = tensors[index]
    if tensor.dim() == 0:
        return None
    resolved_axis = axis if axis >= 0 else tensor.dim() + axis
    if resolved_axis < 0 or resolved_axis >= tensor.dim():
        return None
    size = int(tensor.shape[resolved_axis])
    value: Any = [size] if wrap == "list" else size
    return value, {"kind": "input", "tensor_index": index, "axis": resolved_axis, "wrap": wrap}


def _fallback(spec: dict[str, Any]) -> Any:
    kind = str(spec.get("type", "")).lower()
    domain = str(spec.get("domain", "")).lower()
    if "true or false" in domain or kind in {"bool", "boolean"}:
        return False
    if "none" in kind and "float" in kind:
        return None
    if kind in {"int", "integer"}:
        return 1
    if kind in {"float", "number"}:
        return 0.0
    if kind in {"str", "string"}:
        return "nearest"
    if kind in {"tuple", "list"}:
        return [1]
    return None


def plan_settings(
    form_settings: dict[str, Any],
    inputs: list[Any],
    *,
    rng: random.Random,
    widths: list[int],
    vocab: int | None,
    fixed: dict[str, Any] | None = None,
) -> SettingPlan:
    """Choose one concrete setting for every declared setting of a form.

    ``fixed`` values win over everything (the resolver uses this to pin a
    width it is correcting). Input-derived values come next, then contract
    rules, then a random choice from the candidate space, then the declared
    default, then a type-based fallback.
    """

    tensors = _tensor_inputs(inputs)
    rank = tensors[0].dim() if tensors else 0
    values: dict[str, Any] = {}
    provenance: dict[str, dict[str, Any]] = {}
    free_space: dict[str, list[Any]] = {}
    fixed = fixed or {}

    for name, spec in form_settings.items():
        spec = spec if isinstance(spec, dict) else {}
        if name in fixed:
            values[name] = fixed[name]
            provenance[name] = {"kind": "fixed"}
            continue
        derived = derive(name, tensors)
        if derived is not None:
            values[name], provenance[name] = derived
            continue
        if name == "num_embeddings" and vocab is not None:
            values[name] = int(vocab)
            provenance[name] = {"kind": "vocab"}
            continue
        if name in CONTRACT_FIXED:
            values[name] = CONTRACT_FIXED[name]
            provenance[name] = {"kind": "contract"}
            continue
        candidates: list[Any] | None = None
        if name in WIDTH_SETTINGS:
            candidates = list(widths)
        elif name in AXIS_SETTINGS:
            candidates = dim_choices(rank)
        elif name in FREE_CHOICES:
            candidates = list(FREE_CHOICES[name])
        if candidates:
            values[name] = rng.choice(candidates)
            provenance[name] = {"kind": "free"}
            if len(candidates) > 1:
                free_space[name] = candidates
            continue
        if "default" in spec:
            values[name] = spec["default"]
            provenance[name] = {"kind": "default"}
            continue
        values[name] = _fallback(spec)
        provenance[name] = {"kind": "fallback"}

    return SettingPlan(values=values, provenance=provenance, free_space=free_space)


def setting_variants(plan: SettingPlan, rng: random.Random, limit: int) -> list[dict[str, Any]]:
    """Brute-force the free setting space in random order, up to ``limit``."""

    if not plan.free_space or limit <= 0:
        return []
    names = sorted(plan.free_space)
    total = 1
    for name in names:
        total *= len(plan.free_space[name])
    if total <= limit * 4:
        combos = list(itertools.product(*(plan.free_space[n] for n in names)))
        rng.shuffle(combos)
    else:
        seen: set[tuple[Any, ...]] = set()
        combos = []
        while len(combos) < limit * 4 and len(seen) < total:
            combo = tuple(rng.choice(plan.free_space[n]) for n in names)
            if combo not in seen:
                seen.add(combo)
                combos.append(combo)
    variants: list[dict[str, Any]] = []
    current = tuple(plan.values[n] for n in names)
    for combo in combos:
        if combo == current:
            continue
        variant = dict(plan.values)
        variant.update(dict(zip(names, combo)))
        variants.append(variant)
        if len(variants) >= limit:
            break
    return variants


def rederive(
    values: dict[str, Any],
    provenance: dict[str, dict[str, Any]],
    inputs: list[Any],
) -> dict[str, Any]:
    """Recompute input-derived settings from new inputs (used during replay)."""

    tensors = _tensor_inputs(inputs)
    updated = dict(values)
    for name, source in provenance.items():
        if source.get("kind") != "input":
            continue
        derived = derive(name, tensors)
        if derived is not None:
            updated[name] = derived[0]
    return updated
