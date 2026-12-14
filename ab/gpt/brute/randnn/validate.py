"""Import a generated network and check it actually runs and trains.

The probe verifies each connection in isolation; this verifies the rendered
module end to end: two batches of different length, correct score shape,
finite outputs, and one optimizer step that produces finite gradients.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import torch


def _load_module(path: pathlib.Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _shapes_for(input_spec: dict[str, Any] | None, vocab: int) -> list[tuple[int, ...]]:
    if input_spec and input_spec.get("kind") == "features":
        feature_shape = tuple(int(dim) for dim in input_spec.get("shape", []))
        return [(batch,) + feature_shape for batch in (2, 3, 4, 2)]
    return [(2, 8), (3, 5), (4, 37), (2, 512)]


def validate_net(
    path: pathlib.Path,
    output_size: int,
    vocab: int = 257,
    device: str = "cpu",
    input_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"ok": False, "path": str(path)}
    try:
        module = _load_module(pathlib.Path(path), f"randnn_generated_{pathlib.Path(path).stem}")
        net = module.Net((vocab,), (output_size,), {}, device)
        net.to(device)
    except Exception as exc:  # noqa: BLE001 - the report is the product here
        result["reason"] = f"instantiation:{type(exc).__name__}: {exc}"[:200]
        return result

    shapes = _shapes_for(input_spec, vocab)
    feature_inputs = bool(input_spec and input_spec.get("kind") == "features")
    try:
        outputs = []
        for shape in shapes:
            if feature_inputs:
                inputs = torch.randn(shape, device=device)
            else:
                inputs = torch.randint(0, vocab, shape, device=device)
            batch = shape[0]
            out = net(inputs)
            if not isinstance(out, torch.Tensor):
                result["reason"] = "forward_returned_non_tensor"
                return result
            if tuple(out.shape) != (batch, output_size):
                result["reason"] = f"bad_output_shape:{tuple(out.shape)}"
                return result
            if not out.dtype.is_floating_point:
                result["reason"] = f"non_float_output:{out.dtype}"
                return result
            if not torch.isfinite(out.detach()).all():
                result["reason"] = "non_finite_output"
                return result
            outputs.append(out)
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"forward:{type(exc).__name__}: {exc}"[:200]
        return result

    try:
        net.train_setup({"lr": 0.01, "momentum": 0.9})
        if feature_inputs:
            feature_shape = tuple(int(dim) for dim in (input_spec or {}).get("shape", []))
            sample = torch.randn((4,) + feature_shape, device=device)
        else:
            sample = torch.randint(0, vocab, (4, 7), device=device)
        batch = [(sample, torch.randint(0, output_size, (4,), device=device))]
        _, loss = net.learn(batch)
        if not torch.isfinite(torch.tensor(float(loss))):
            result["reason"] = "non_finite_loss"
            return result
        grads = [param.grad for param in net.parameters() if param.grad is not None]
        if not grads:
            result["reason"] = "no_parameter_gradients"
            return result
        if not all(torch.isfinite(grad).all() for grad in grads):
            result["reason"] = "non_finite_gradients"
            return result
    except Exception as exc:  # noqa: BLE001
        result["reason"] = f"train:{type(exc).__name__}: {exc}"[:200]
        return result

    result.update(
        {
            "ok": True,
            "parameters": sum(param.numel() for param in net.parameters()),
            "trainable_parameters": sum(param.numel() for param in net.parameters() if param.requires_grad),
            "output_shapes": [[shape[0], output_size] for shape in shapes],
            "loss": float(loss),
        }
    )
    return result
