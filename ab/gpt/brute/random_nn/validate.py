"""Tiny runtime validation for a rendered Net source file."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import torch


def load_net(path: pathlib.Path, class_name: str = "Net") -> type:
    name = f"random_nn_generated_{abs(hash(path))}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return getattr(module, class_name)


def validate_net(
    path: pathlib.Path,
    out_size: int,
    class_name: str = "Net",
    vocab: int = 257,
    batch: int = 2,
    length: int = 7,
) -> dict[str, Any]:
    try:
        net_cls = load_net(path, class_name)
        net = net_cls((batch, length), (out_size,), {}, torch.device("cpu"))
        net.eval()
        x = torch.randint(0, vocab, (batch, length), dtype=torch.long)
        with torch.no_grad():
            output = net(x)
        if not isinstance(output, torch.Tensor):
            return {"ok": False, "reason": f"non-tensor output: {type(output).__name__}"}
        if tuple(output.shape) != (batch, out_size):
            return {
                "ok": False,
                "reason": f"shape {tuple(output.shape)} != {(batch, out_size)}",
            }
        if not torch.isfinite(output).all():
            return {"ok": False, "reason": "non-finite output"}
        return {"ok": True, "output_shape": list(output.shape)}
    except Exception as exc:  # noqa: BLE001 - validation reports, it does not crash the run
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
