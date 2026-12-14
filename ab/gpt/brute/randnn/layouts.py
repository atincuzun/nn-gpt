"""Layout adaptation for modules that expect channel-first or sequence layouts.

Most convolution, recurrent and transformer modules assume a specific tensor
layout that a randomly grown chain rarely has. Instead of rejecting them, the
sampler rewrites the incoming value into the layout the module expects and
derives the constructor numbers from the resulting shape:

    Conv1d wants [B, C, L];  [B, S, F] becomes [B, F, S] via permute
    Conv2d wants [B, C, H, W];  [B, S, F] becomes [B, 1, S, F] via unsqueeze
    LSTM wants [B, S, F] with batch_first=True;  [B, F] becomes [B, 1, F]

The adaptation is recorded on the form, executed by the probe, and emitted by
the renderer, so the verified network and the rendered network take the same
path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

PreOp = tuple[str, tuple[int, ...]]

CONV1D = ("conv1d", "convtranspose1d", "lazyconv1d")
CONV2D = ("conv2d", "convtranspose2d", "lazyconv2d")
CONV3D = ("conv3d", "convtranspose3d", "lazyconv3d")
RECURRENT = ("rnn", "lstm", "gru")
TRANSFORMER = ("transformerencoderlayer", "transformerdecoderlayer", "transformer")
ATTENTION = ("multiheadattention",)

SAME_SHAPE_AUX = {"key", "value", "query", "memory", "tgt", "src", "k", "v", "q"}


@dataclass(frozen=True)
class LayoutPlan:
    family: str
    pre: tuple[PreOp, ...]

    @property
    def needs_channels(self) -> bool:
        return self.family in {"conv1d", "conv2d", "conv3d"}


def _family(op_id: str) -> str | None:
    name = op_id.rsplit(".", 1)[-1].lower()
    if name in {"transformerencoder", "transformerdecoder"}:
        return "stack"
    if name in CONV1D:
        return "conv1d"
    if name in CONV2D:
        return "conv2d"
    if name in CONV3D:
        return "conv3d"
    if name in RECURRENT:
        return "sequence"
    if name in TRANSFORMER:
        return "sequence"
    if name in ATTENTION:
        return "sequence"
    return None


def plan_layout(op_id: str, rank: int) -> LayoutPlan | None:
    """Rewrite rule that brings an upstream rank into the layout the operation expects."""
    family = _family(op_id)
    if family is None:
        return None
    if family == "conv1d":
        if rank == 2:
            return LayoutPlan(family, (("unsqueeze", (1,)),))
        if rank == 3:
            return LayoutPlan(family, (("permute", (0, 2, 1)),))
        return None
    if family == "conv2d":
        if rank == 2:
            return LayoutPlan(family, (("unsqueeze", (1,)), ("unsqueeze", (2,))))
        if rank == 3:
            return LayoutPlan(family, (("unsqueeze", (1,)),))
        if rank == 4:
            return LayoutPlan(family, ())
        return None
    if family == "conv3d":
        if rank == 2:
            return LayoutPlan(family, (("unsqueeze", (1,)), ("unsqueeze", (2,)), ("unsqueeze", (3,))))
        if rank == 3:
            return LayoutPlan(family, (("unsqueeze", (1,)), ("unsqueeze", (2,))))
        if rank == 4:
            return LayoutPlan(family, (("unsqueeze", (1,)),))
        if rank == 5:
            return LayoutPlan(family, ())
        return None
    if rank == 2:
        return LayoutPlan(family, (("unsqueeze", (1,)),))
    if rank == 3:
        return LayoutPlan(family, ())
    return None


def apply_pre(value: torch.Tensor, pre: tuple[PreOp, ...]) -> torch.Tensor:
    for op, args in pre:
        if op == "permute":
            value = value.permute(*args)
        elif op == "unsqueeze":
            value = value.unsqueeze(args[0])
        else:
            raise ValueError(f"unknown pre operation {op}")
    return value


def apply_pre_shape(shape: tuple[int, ...], pre: tuple[PreOp, ...]) -> tuple[int, ...]:
    dims = list(shape)
    for op, args in pre:
        if op == "permute":
            dims = [dims[index] for index in args]
        elif op == "unsqueeze":
            position = args[0] if args[0] >= 0 else len(dims) + 1 + args[0]
            dims.insert(position, 1)
        else:
            raise ValueError(f"unknown pre operation {op}")
    return tuple(int(dim) for dim in dims)


def _divisor_head(width: int) -> int:
    for candidate in (8, 4, 2, 1):
        if width % candidate == 0:
            return candidate
    return 1


def _kernel(spatial: tuple[int, ...]) -> int:
    limit = min(spatial) if spatial else 1
    for candidate in (3, 2, 1):
        if candidate <= limit:
            return candidate
    return 1


def derive_ctor(plan: LayoutPlan, adapted_shape: tuple[int, ...], widths: tuple[int, ...], rng: Any) -> dict[str, Any]:
    """Constructor values implied by the adapted shape and layout."""
    width = int(widths[rng.randrange(len(widths))])
    family = plan.family
    last = int(adapted_shape[-1]) if adapted_shape else 1
    channels = int(adapted_shape[1]) if len(adapted_shape) > 1 else 1
    spatial = tuple(int(dim) for dim in adapted_shape[2:])

    if family in {"conv1d", "conv2d", "conv3d"}:
        kernel = _kernel(spatial)
        overrides: dict[str, Any] = {
            "out_channels": width,
            "kernel_size": kernel,
            "stride": 1,
            "padding": 0,
            "dilation": 1,
            "groups": 1,
            "bias": True,
        }
        if not any(token in family for token in ("lazy",)):
            overrides["in_channels"] = channels
        return overrides

    if family == "stack":
        return {
            "d_model": last,
            "nhead": _divisor_head(last),
            "num_layers": 1,
        }

    if family == "sequence":
        return {
            "input_size": last,
            "hidden_size": width,
            "num_layers": 1 + rng.randrange(2),
            "batch_first": True,
            "dropout": 0.0,
            "d_model": last,
            "nhead": _divisor_head(last),
            "dim_feedforward": max(width, last),
            "num_encoder_layers": 1,
            "num_decoder_layers": 1,
            "embed_dim": last,
            "num_heads": _divisor_head(last),
            "bidirectional": False,
            "proj_size": 0,
        }
    return {}


def normalize_ctor_names(op_id: str) -> str:
    return op_id.rsplit(".", 1)[-1].lower()


def is_lazy_conv(op_id: str) -> bool:
    return normalize_ctor_names(op_id).startswith("lazyconv")
