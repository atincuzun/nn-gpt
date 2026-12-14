"""Probe operation forms against real PyTorch calls.

The probe uses PyTorch as the shape and dtype oracle. It does not decide
whether an operation is globally allowed. It only reports whether a concrete
form could be constructed and called with the supplied tensors.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import time
from typing import Any

import torch
import torch.nn as nn

from .registry import FormSpec


class ProbeError(RuntimeError):
    """A concrete form could not be constructed or called."""


@dataclasses.dataclass
class ProbeOutput:
    tensor: Any
    path: tuple[Any, ...] = ()


@dataclasses.dataclass
class ProbeResult:
    outputs: list[ProbeOutput]
    elapsed: float
    module: nn.Module | None = None
    settings: dict[str, Any] | None = None
    is_module: bool = False


def resolve_operation(name: str) -> Any:
    """Resolve a catalog name such as ``torch.add`` or ``torch.nn.Linear``."""

    if name.startswith("torch.nn.functional."):
        module = importlib.import_module("torch.nn.functional")
        return getattr(module, name.rsplit(".", 1)[1])
    if name.startswith("torch.nn."):
        module = importlib.import_module("torch.nn")
        return getattr(module, name.rsplit(".", 1)[1])
    if name.startswith("torch.linalg."):
        module = importlib.import_module("torch.linalg")
        return getattr(module, name.rsplit(".", 1)[1])
    if name.startswith("torch.fft."):
        module = importlib.import_module("torch.fft")
        return getattr(module, name.rsplit(".", 1)[1])
    if name.startswith("torch."):
        module = importlib.import_module("torch")
        return getattr(module, name.rsplit(".", 1)[1])
    raise ProbeError(f"unsupported namespace: {name}")


def _first_tensor(inputs: list[Any]) -> torch.Tensor | None:
    for item in inputs:
        if isinstance(item, torch.Tensor):
            return item
        if isinstance(item, (list, tuple)) and item and isinstance(item[0], torch.Tensor):
            return item[0]
    return None


def _first_float_tensor(inputs: list[Any]) -> torch.Tensor | None:
    value = _first_tensor(inputs)
    if value is not None and value.is_floating_point():
        return value
    return None


def _derive(name: str, spec: dict[str, Any], inputs: list[Any], config: dict[str, Any]) -> Any:
    """Derive a setting from the input signature when possible."""

    tensor = _first_tensor(inputs)
    float_tensor = _first_float_tensor(inputs)
    input_cfg = config.get("input", {})
    contract = config.get("contract", {})

    if name in {"num_embeddings", "vocab_size", "vocabulary_size"}:
        return int(input_cfg.get("vocab", 257))
    if name == "embedding_dim":
        return int(contract.get("embedding_dim_default", 16))
    if tensor is None:
        return None
    shape = list(tensor.shape)
    if name in {"in_features", "input_size", "input_dim"}:
        return int(shape[-1]) if shape else 1
    if name in {"out_features", "output_size"}:
        return 8
    if name in {"in_channels", "num_features", "num_channels"}:
        if len(shape) >= 2:
            return int(shape[1])
        return int(shape[0]) if shape else 1
    if name == "normalized_shape":
        return [int(shape[-1])] if shape else [1]
    if name in {"out_channels"}:
        return 8
    if name == "kernel_size":
        return 1
    if name == "stride":
        return 1
    if name == "padding":
        return 0
    if name in {"num_heads", "nhead"}:
        return 1
    if name in {"num_layers"}:
        return 1
    if name == "hidden_size":
        return 8
    if name == "eps":
        return 1e-5
    if name == "dim":
        if float_tensor is not None and float_tensor.dim() >= 2:
            return float_tensor.dim() - 1
        return -1
    if name in {"p", "dropout", "dropout_p"}:
        return 0.0
    if name == "alpha":
        return 1.0
    if name == "beta":
        return 1.0
    return None


def sample_setting(
    name: str,
    spec: dict[str, Any],
    inputs: list[Any],
    config: dict[str, Any],
) -> Any:
    if "default" in spec:
        return spec["default"]

    derived = _derive(name, spec, inputs, config)
    if derived is not None:
        return derived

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


def _is_module_class(obj: Any) -> bool:
    return isinstance(obj, type) and issubclass(obj, nn.Module)


def probe_form(
    form: FormSpec,
    inputs: list[Any],
    config: dict[str, Any],
    settings_override: dict[str, Any] | None = None,
) -> ProbeResult:
    """Construct and call one concrete form.

    Module forms receive settings in their constructor. Functional and tensor
    forms receive settings as keyword arguments in the call.
    """

    started = time.monotonic()
    try:
        obj = resolve_operation(form.operation)
    except Exception as exc:  # noqa: BLE001
        raise ProbeError(f"resolve: {exc}") from exc

    settings: dict[str, Any] = {}
    for name, spec in form.settings.items():
        if not isinstance(spec, dict):
            spec = {}
        settings[name] = sample_setting(name, spec, inputs, config)
    if settings_override:
        settings.update(settings_override)

    module: nn.Module | None = None
    try:
        if _is_module_class(obj):
            module = obj(**settings)
            raw = module(*inputs)
        else:
            raw = obj(*inputs, **settings)
    except Exception as exc:  # noqa: BLE001 - this is the failure signal
        raise ProbeError(f"call: {type(exc).__name__}: {exc}") from exc

    outputs: list[ProbeOutput] = []
    if isinstance(raw, (tuple, list)):
        for index, item in enumerate(raw):
            if isinstance(item, torch.Tensor):
                outputs.append(ProbeOutput(item, (index,)))
            elif item is None:
                continue
    elif isinstance(raw, torch.Tensor):
        outputs.append(ProbeOutput(raw))
    else:
        # A scalar or metadata result is not a wireable tensor.
        raise ProbeError(f"non-tensor output: {type(raw).__name__}")

    if not outputs:
        raise ProbeError("no tensor outputs")
    return ProbeResult(
        outputs=outputs,
        elapsed=time.monotonic() - started,
        module=module,
        settings=settings,
        is_module=module is not None,
    )
