"""Sample concrete settings and synthesized tensor arguments for an operation.

Each parameter of an operation carries candidate kinds (see ``opscan``). This
module turns a parameter into concrete candidate values that are plausible for
the upstream value it will consume: dimensions that must match the upstream
tensor are derived from its shape, free widths come from the configured width
candidates, and structural sizes stay small.

Nothing here decides correctness. Every sampled form is executed and verified by
``probe``; a form that fails is recorded and another is sampled.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from .layouts import (
    SAME_SHAPE_AUX,
    apply_pre_shape,
    derive_ctor,
    plan_layout,
)
from .opscan import OpSpec, Param

DEFAULT_WIDTHS = (8, 16, 32, 64, 128)

FLOAT_POOLS: dict[str, tuple[float, ...]] = {
    "p": (0.0, 0.1, 0.25, 0.5),
    "dropout": (0.0, 0.1, 0.25, 0.5),
    "eps": (1e-5, 1e-3),
    "momentum": (0.1, 0.5, 0.9),
    "alpha": (0.1, 0.5, 1.0, 2.0),
    "beta": (0.1, 0.5, 1.0, 2.0),
    "gamma": (0.1, 0.5, 1.0, 2.0),
    "delta": (0.1, 0.5, 1.0),
    "theta": (0.1, 0.5, 1.0),
    "scale": (0.5, 1.0, 2.0),
    "gain": (0.5, 1.0, 2.0),
    "negative_slope": (0.01, 0.1, 0.2),
    "threshold": (0.0, 0.5),
    "max_norm": (1.0, 2.0),
    "norm_type": (1.0, 2.0),
    "weight_decay": (0.0, 1e-4),
    "temperature": (0.5, 1.0, 2.0),
    "ratio": (0.25, 0.5),
    "fill_value": (0.0, 1.0),
    "value": (0.0, 1.0),
    "lower": (0.0, 0.1),
    "upper": (0.5, 1.0),
    "power": (1.0, 2.0),
    "tol": (1e-5, 1e-3),
    "lr": (1e-3, 1e-2),
}

STR_POOLS: dict[str, tuple[str, ...]] = {
    "mode": ("nearest", "linear", "bilinear", "bicubic", "trilinear", "area", "constant",
             "reflect", "replicate", "circular", "max", "mean", "sum"),
    "padding_mode": ("zeros", "reflect", "replicate", "circular"),
    "padding": ("same", "valid"),
    "reduction": ("none", "mean", "sum"),
    "nonlinearity": ("relu", "tanh"),
    "algorithm": ("brute", "auto"),
    "method": ("qr", "svd", "eigh"),
    "order": ("C", "F"),
    "side": ("left", "right"),
    "size_average": ("mean", "sum"),
    "memory_format": ("contiguous_format",),
    "layout": ("strided",),
    "format": ("NCHW",),
    "scheme": ("linear",),
}

GENERIC_STR_POOL = ("mean", "sum", "max", "nearest", "linear", "same", "valid", "zeros", "reflect", "none")

SKIP_PARAMS = {"out", "device", "dtype", "dtype_", "out_dtype", "layout", "memory_format", "pin_memory", "non_blocking"}

COUNT_PARAMS = {
    "num_heads", "nhead", "heads", "groups", "num_groups", "num_layers", "num_blocks",
    "steps", "num_steps", "num_chunks", "chunks", "num_splits", "split_size", "num_samples",
}

STRUCTURAL_PARAMS = {
    "kernel_size", "stride", "padding", "dilation", "output_padding", "pad", "window_size",
}

UPSTREAM_MATCH_PARAMS = {
    "in_features", "in_channels", "num_features", "embed_dim", "input_size", "kdim", "vdim",
    "head_dim", "features", "hidden_size",
}

FREE_WIDTH_PARAMS = {
    "out_features", "out_channels", "embedding_dim", "hidden_size", "proj_size", "num_classes",
    "output_size", "num_embeddings", "size", "features",
}

DIM_PARAMS = {"dim", "axis", "start_dim", "end_dim", "reduce_dim"}

TENSOR_SEQ_PARAMS = {"tensors", "inputs", "seq"}

AUX_DTYPE_BY_ROLE = {
    "index": "int64",
    "indices": "int64",
    "offsets": "int64",
    "mask": "float32",
    "attn_mask": "float32",
    "src_mask": "float32",
    "tgt_mask": "float32",
    "memory_mask": "float32",
    "key_padding_mask": "float32",
    "src_key_padding_mask": "float32",
    "tgt_key_padding_mask": "float32",
    "memory_key_padding_mask": "float32",
    "attention_mask": "float32",
}


def _item_to_dict(item: tuple) -> list:
    return list(item)


def _item_from_dict(item: list) -> tuple:
    return tuple(item)


def eval_shape(expr: tuple, up_shape: tuple[int, ...]) -> tuple[int, ...] | None:
    """Evaluate a shape expression against an upstream shape."""
    dims: list[int] = []
    for item in expr:
        tag = item[0]
        if tag == "const":
            dims.append(int(item[1]))
        elif tag == "dim":
            index = int(item[1])
            if -len(up_shape) <= index < len(up_shape):
                dims.append(int(up_shape[index]))
            else:
                return None
        elif tag == "batch":
            dims.append(int(up_shape[0]))
        elif tag == "mul":
            left = eval_shape((item[1],), up_shape)
            right = eval_shape((item[2],), up_shape)
            if left is None or right is None:
                return None
            dims.append(left[0] * right[0])
        elif tag == "div":
            inner = eval_shape((item[1],), up_shape)
            divisor = int(item[2])
            if inner is None or divisor <= 0 or inner[0] % divisor:
                return None
            dims.append(inner[0] // divisor)
        else:
            return None
    return tuple(dims)


def render_shape(expr: tuple, var: str) -> str:
    parts: list[str] = []
    for item in expr:
        tag = item[0]
        if tag == "const":
            parts.append(str(int(item[1])))
        elif tag == "dim":
            parts.append(f"{var}.shape[{int(item[1])}]")
        elif tag == "batch":
            parts.append(f"{var}.shape[0]")
        elif tag == "mul":
            left = render_shape((item[1],), var)
            right = render_shape((item[2],), var)
            parts.append(f"({left} * {right})")
        elif tag == "div":
            inner = render_shape((item[1],), var)
            parts.append(f"({inner} // {int(item[2])})")
        else:
            raise ValueError(f"unknown shape item {item!r}")
    return "(" + ", ".join(parts) + ",)"


def expr_is_static(expr: tuple, varying_dims: frozenset[int]) -> bool:
    for item in expr:
        tag = item[0]
        if tag == "const":
            continue
        if tag == "batch":
            return False
        if tag == "dim":
            index = int(item[1])
            normalized = index if index >= 0 else None
            if normalized is None or normalized in varying_dims:
                return False
        elif tag in {"mul", "div"}:
            if not expr_is_static((item[1],), varying_dims):
                return False
            if tag == "mul" and not expr_is_static((item[2],), varying_dims):
                return False
    return True


@dataclass(frozen=True)
class AuxSpec:
    """A synthesized tensor argument for an operation."""

    param: str
    shape: tuple[tuple, ...]
    dtype: str = "float32"
    init: str = "randn"
    as_sequence: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "param": self.param,
            "shape": [_item_to_dict(item) for item in self.shape],
            "dtype": self.dtype,
            "init": self.init,
            "as_sequence": self.as_sequence,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "AuxSpec":
        return AuxSpec(
            param=data["param"],
            shape=tuple(_item_from_dict(item) for item in data["shape"]),
            dtype=data.get("dtype", "float32"),
            init=data.get("init", "randn"),
            as_sequence=bool(data.get("as_sequence", False)),
        )


@dataclass(frozen=True)
class Form:
    """A concrete operation instance: operation plus settings and aux tensors."""

    op_id: str
    ctor: dict[str, Any] = field(default_factory=dict)
    call: dict[str, Any] = field(default_factory=dict)
    aux: tuple[AuxSpec, ...] = ()
    out_index: int | None = None
    pre: tuple[tuple[str, tuple[int, ...]], ...] = ()
    nested: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "ctor": {key: _encode(value) for key, value in sorted(self.ctor.items())},
            "call": {key: _encode(value) for key, value in sorted(self.call.items())},
            "aux": [spec.to_dict() for spec in self.aux],
            "out_index": self.out_index,
            "pre": [[op, list(args)] for op, args in self.pre],
            "nested": self.nested,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Form":
        return Form(
            op_id=data["op_id"],
            ctor={key: _decode(value) for key, value in data.get("ctor", {}).items()},
            call={key: _decode(value) for key, value in data.get("call", {}).items()},
            aux=tuple(AuxSpec.from_dict(item) for item in data.get("aux", [])),
            out_index=data.get("out_index"),
            pre=tuple((op, tuple(args)) for op, args in data.get("pre", [])),
            nested=dict(data.get("nested", {})),
        )


def _encode(value: Any) -> Any:
    if isinstance(value, tuple):
        return {"__tuple__": [_encode(item) for item in value]}
    if isinstance(value, list):
        return {"__list__": [_encode(item) for item in value]}
    if isinstance(value, AuxSpec):
        return {"__aux__": value.to_dict()}
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, dict):
        if "__tuple__" in value:
            return tuple(_decode(item) for item in value["__tuple__"])
        if "__list__" in value:
            return [_decode(item) for item in value["__list__"]]
        if "__aux__" in value:
            return AuxSpec.from_dict(value["__aux__"])
    return value


def form_key(op_id: str, form: "Form") -> str:
    """Canonical identity of one concrete form, used to exclude crashing forms."""
    return json.dumps({"op": op_id, "form": form.to_dict()}, sort_keys=True)


@dataclass(frozen=True)
class Context:
    """What the sampler knows about the value an operation will consume."""

    up_shape: tuple[int, ...]
    up_dtype: str
    varying_dims: frozenset[int] = frozenset()
    widths: tuple[int, ...] = DEFAULT_WIDTHS
    classes: int | None = None
    vocab: int | None = None

    @property
    def rank(self) -> int:
        return len(self.up_shape)

    @property
    def spatial(self) -> int:
        return max(len(self.up_shape) - 2, 1)


def _pick(rng: Any, values: tuple | list) -> Any:
    return values[rng.randrange(len(values))]


def _last_dim(ctx: "Context") -> int:
    return int(ctx.up_shape[-1]) if ctx.rank else 1


def _second_dim(ctx: "Context") -> int:
    return int(ctx.up_shape[1]) if ctx.rank > 1 else _last_dim(ctx)


def _int_candidates(name: str, ctx: Context, rng: Any, settings: dict[str, Any]) -> list[int]:
    rank = ctx.rank
    if name in DIM_PARAMS:
        return list(range(-rank, rank))
    if name in UPSTREAM_MATCH_PARAMS:
        if name in {"in_channels", "num_features"} and rank > 1:
            return [_second_dim(ctx), _last_dim(ctx)]
        return [_last_dim(ctx)]
    if name in {"num_embeddings"}:
        return [ctx.vocab or 257, 512]
    if name in {"padding_idx"}:
        return [0]
    if name in FREE_WIDTH_PARAMS:
        widths = list(ctx.widths)
        if ctx.classes is not None and name in {"out_features", "num_classes"}:
            widths.append(ctx.classes)
        return widths
    if name in COUNT_PARAMS:
        return [1, 2, 3, 4, 8]
    if name in STRUCTURAL_PARAMS:
        limit = max(min(ctx.up_shape[2:], default=1), 1) if rank > 2 else 1
        return [value for value in (1, 2, 3) if value <= limit or value == 1]
    if name in {"rank", "bins", "k", "topk", "count", "n", "correction", "divisor_override"}:
        return [1, 2, 3, 4]
    return [0, 1, 2, 3, 4, 8, 16, 32]


def _float_candidates(name: str, ctx: Context) -> list[float]:
    return list(FLOAT_POOLS.get(name, (0.1, 0.5, 1.0)))


def _str_candidates(name: str) -> list[str]:
    return list(STR_POOLS.get(name, GENERIC_STR_POOL))


def _tuple_candidates(name: str, ctx: Context) -> list[tuple]:
    rank = ctx.rank
    spatial = ctx.spatial
    if name == "normalized_shape":
        options = [(_last_dim(ctx),)]
        if rank >= 3:
            options.append((int(ctx.up_shape[-2]), _last_dim(ctx)))
        return options
    if name in {"dims", "dim"}:
        return [(0,), (-1,), (0, 1) if rank > 1 else (0,), (1,) if rank > 1 else (0,)]
    if name in {"kernel_size", "stride", "padding", "dilation", "output_padding"}:
        return [(1,) * spatial, (2,) * spatial, (3,) * spatial, (1,), (2,), (3,)]
    if name in {"size", "sizes", "shape", "output_size"}:
        width = ctx.classes or ctx.widths[0]
        options: list[tuple] = [
            (_last_dim(ctx),),
            (width,),
            (("batch",), ("const", width)),
            (("dim", -1), ("const", width)),
        ]
        if rank >= 2:
            options.append((int(ctx.up_shape[-2]), width))
        return options
    if name == "pad":
        return [(1, 1), (1, 1, 1, 1), (2, 2)]
    if name == "scale_factor":
        return [(2.0,), (2.0, 2.0), (0.5,)]
    if name == "window_size":
        return [(3,), (2, 2)]
    if name == "sections":
        return [(1,), (2,)]
    return [(1,), (2,), (_last_dim(ctx),), (1, 1), (2, 2)]


def _normalize_int_like(value: Any) -> int:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return max(int(value), 1)
    if isinstance(value, (tuple, list)) and value:
        first = value[0]
        if isinstance(first, (int, float)):
            return max(int(first), 1)
    return 3


def _setting_int(settings: dict[str, Any], name: str) -> int | None:
    value = settings.get(name)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    return None


def _weight_exprs(op_id: str, ctx: Context, settings: dict[str, Any], rng: Any) -> list[tuple]:
    name = op_id.rsplit(".", 1)[-1]
    width = _pick(rng, ctx.widths)
    kernel = _normalize_int_like(settings.get("kernel_size", 3))
    groups = _normalize_int_like(settings.get("groups", 1))
    in_expr: tuple = ("div", ("dim", 1), groups) if groups > 1 else ("dim", 1)

    # When the operation declares the shape itself, follow it instead of
    # inventing a width that would contradict the settings.
    declared_out = _setting_int(settings, "out_features") or _setting_int(settings, "out_channels")
    declared_in = _setting_int(settings, "in_features") or _setting_int(settings, "in_channels")
    declared_rows = _setting_int(settings, "num_embeddings")
    declared_dim = _setting_int(settings, "embedding_dim")
    if name.startswith("conv_transpose"):
        out_expr: tuple = ("div", ("const", width), groups) if groups > 1 else ("const", width)
        if "1d" in name:
            return [(in_expr, out_expr, ("const", kernel))]
        if "2d" in name:
            return [(in_expr, out_expr, ("const", kernel), ("const", kernel))]
        if "3d" in name:
            return [(in_expr, out_expr, ("const", kernel), ("const", kernel), ("const", kernel))]
    out_channels: tuple = ("const", declared_out) if declared_out else ("const", width)
    channels: tuple = ("const", declared_in) if declared_in else in_expr
    if "conv1d" in name:
        return [(out_channels, channels, ("const", kernel))]
    if "conv2d" in name:
        return [(out_channels, channels, ("const", kernel), ("const", kernel))]
    if "conv3d" in name:
        return [(out_channels, channels, ("const", kernel), ("const", kernel), ("const", kernel))]
    if name in {"linear"}:
        out_expr: tuple = ("const", declared_out) if declared_out else ("const", width)
        in_expr_linear: tuple = ("const", declared_in) if declared_in else ("dim", -1)
        return [(out_expr, in_expr_linear)]
    if "bilinear" in name:
        return [(("const", width), ("dim", -1), ("dim", -1))]
    if "embedding" in name:
        rows = declared_rows or (ctx.vocab or 257)
        dim = declared_dim or width
        return [(("const", rows), ("const", dim))]
    if "norm" in name:
        return [(("dim", -1),), (("dim", -2), ("dim", -1)) if ctx.rank >= 3 else (("dim", -1),)]
    return [
        tuple(("dim", index) for index in range(ctx.rank)),
        (("const", width), ("dim", -1)),
        (("dim", -1), ("const", width)),
    ]


def _aux_candidates(op_id: str, param: Param, ctx: Context, settings: dict[str, Any], rng: Any) -> list[AuxSpec]:
    name = param.name.lower()
    op_name = op_id.rsplit(".", 1)[-1]
    same_shape = tuple(("dim", index) for index in range(ctx.rank))
    dtype = AUX_DTYPE_BY_ROLE.get(name, "float32")
    specs: list[AuxSpec] = []

    if name in TENSOR_SEQ_PARAMS:
        specs.append(AuxSpec(param.name, same_shape, "float32", "randn", as_sequence=True))
        specs.append(AuxSpec(param.name, (("const", 1),), "float32", "randn", as_sequence=True))
        return specs

    if name == "weight":
        for expr in _weight_exprs(op_id, ctx, settings, rng):
            specs.append(AuxSpec(param.name, expr, "float32", "randn"))
        return specs

    if name == "bias":
        if "conv" in op_name or op_name in {"linear"}:
            width_expr: tuple = ("const", _pick(rng, ctx.widths))
            specs.append(AuxSpec(param.name, (width_expr,), "float32", "randn"))
        specs.append(AuxSpec(param.name, (("dim", -1),), "float32", "randn"))
        specs.append(AuxSpec(param.name, same_shape, "float32", "randn"))
        return specs

    if name in {"indices", "index", "offsets"}:
        specs.append(AuxSpec(param.name, same_shape, "int64", "randint"))
        specs.append(AuxSpec(param.name, (("dim", -1),), "int64", "randint"))
        specs.append(AuxSpec(param.name, (("dim", 0),), "int64", "randint"))
        return specs

    if "mask" in name:
        specs.append(AuxSpec(param.name, same_shape, "float32", "randn"))
        specs.append(AuxSpec(param.name, same_shape, "bool", "bool_rand"))
        specs.append(AuxSpec(param.name, (("dim", 0), ("dim", -1)), "float32", "randn"))
        return specs

    if name in {"other", "mat2", "b", "x2", "input2", "value", "key", "tgt", "src", "query", "sample", "samples", "condition", "base", "exponent", "window", "kernel", "signal", "data", "values", "tensor1", "tensor2", "input1"}:
        width = _pick(rng, ctx.widths)
        specs.append(AuxSpec(param.name, (("dim", -1), ("const", width)), "float32", "randn"))
        specs.append(AuxSpec(param.name, same_shape, "float32", "randn"))
        specs.append(AuxSpec(param.name, (("const", width), ("dim", -1)), "float32", "randn"))
        specs.append(AuxSpec(param.name, (("const", 1),), "float32", "randn"))
        specs.append(AuxSpec(param.name, (("dim", -1),), "float32", "randn"))
        return specs

    if name == "hx":
        width = _pick(rng, ctx.widths)
        layers = _normalize_int_like(settings.get("num_layers", 1))
        directions = 2 if settings.get("bidirectional") else 1
        shape = (("const", layers * directions), ("batch",), ("const", width))
        return [AuxSpec(param.name, shape, "float32", "randn", as_sequence=True)]

    if name == "per_sample_weights":
        return [AuxSpec(param.name, same_shape, "float32", "randn")]

    if name == "running_mean" or name == "running_var":
        return [AuxSpec(param.name, (("dim", 1),), "float32", "zeros")]

    specs.append(AuxSpec(param.name, same_shape, dtype, "randn" if dtype == "float32" else "randint"))
    specs.append(AuxSpec(param.name, (("dim", -1),), dtype, "randn" if dtype == "float32" else "randint"))
    return specs


def _sample_value(op_id: str, param: Param, kind: str, ctx: Context, rng: Any, settings: dict[str, Any]) -> Any:
    name = param.name.lower()
    if kind in {"tensor", "tensor_seq"}:
        candidates = _aux_candidates(op_id, param, ctx, settings, rng)
        return candidates[rng.randrange(len(candidates))]
    if kind == "int":
        candidates = _int_candidates(name, ctx, rng, settings)
        return candidates[rng.randrange(len(candidates))]
    if kind == "float":
        candidates = _float_candidates(name, ctx)
        return candidates[rng.randrange(len(candidates))]
    if kind == "bool":
        return bool(rng.randrange(2))
    if kind == "str":
        candidates = _str_candidates(name)
        return candidates[rng.randrange(len(candidates))]
    if kind == "tuple":
        candidates = _tuple_candidates(name, ctx)
        return candidates[rng.randrange(len(candidates))]
    if kind == "dtype":
        return "float32"
    fallback = _pick(rng, ("int", "float", "bool", "str", "tuple"))
    return _sample_value(op_id, param, fallback, ctx, rng, settings)


def sample_form(spec: OpSpec, ctx: Context, rng: Any, optional_probability: float = 0.35) -> Form:
    """Sample one concrete form of ``spec`` for the value described by ``ctx``.

    Operations with a fixed layout expectation get a rewrite plan plus
    constructor numbers derived from the adapted shape, so the sampled form is
    already in the layout the operation assumes.
    """
    ctor: dict[str, Any] = {}
    call: dict[str, Any] = {}
    aux: list[AuxSpec] = []

    plan = plan_layout(spec.op_id, ctx.rank)
    pre: tuple[tuple[str, tuple[int, ...]], ...] = plan.pre if plan else ()
    adapted_shape = apply_pre_shape(ctx.up_shape, pre) if plan else ctx.up_shape
    adapted = Context(
        up_shape=adapted_shape,
        up_dtype=ctx.up_dtype,
        varying_dims=ctx.varying_dims,
        widths=ctx.widths,
        classes=ctx.classes,
        vocab=ctx.vocab,
    )
    overrides = derive_ctor(plan, adapted_shape, ctx.widths, rng) if plan else {}
    nested: dict[str, Any] = {}
    if plan is not None and plan.family == "stack":
        is_encoder = "encoder" in spec.op_id.lower()
        layer_op = "torch.nn.TransformerEncoderLayer" if is_encoder else "torch.nn.TransformerDecoderLayer"
        layer_param = "encoder_layer" if is_encoder else "decoder_layer"
        nested[layer_param] = {
            "op": layer_op,
            "ctor": {
                "d_model": int(adapted_shape[-1]),
                "nhead": overrides["nhead"],
                "batch_first": True,
                "dim_feedforward": overrides["d_model"],
                "dropout": 0.0,
            },
        }

    if plan is not None:
        # Layout families get deterministic constructors: every number is derived
        # from the adapted shape, so document-derived or module-valued arguments
        # cannot leak in.
        for param in spec.ctor:
            if param.name in overrides and param.name not in nested:
                ctor[param.name] = overrides[param.name]
    else:
        for param in spec.ctor:
            if param.star or param.name.lower() in SKIP_PARAMS:
                continue
            if not param.required and rng.random() > optional_probability:
                continue
            kind = _choose_kind(param, rng)
            value = _sample_value(spec.op_id, param, kind, adapted, rng, ctor)
            if isinstance(value, AuxSpec):
                aux.append(value)
            else:
                ctor[param.name] = value

    for index, param in enumerate(spec.call):
        if param.star or param.name.lower() in SKIP_PARAMS or not param.name.isidentifier():
            continue
        if index == 0:
            # The first argument receives the upstream value; sampling a tensor
            # for it would leave an unused auxiliary in the form.
            continue
        if plan is not None and param.name.lower() == "hx":
            # Hidden state defaults to zeros, which always matches the module.
            continue
        if plan is not None and plan.family in {"sequence", "stack"}:
            if param.name.lower() in SAME_SHAPE_AUX:
                aux.append(
                    AuxSpec(
                        param.name,
                        tuple(("dim", dim) for dim in range(len(adapted_shape))),
                        "float32",
                        "randn",
                    )
                )
            # Sequence modules take their optional arguments as defaults; the
            # document-derived extras and mask tensors only cause shape errors.
            continue
        if not param.required and rng.random() > optional_probability:
            continue
        kind = _choose_kind(param, rng)
        value = _sample_value(spec.op_id, param, kind, adapted, rng, {**ctor, **call})
        if isinstance(value, AuxSpec):
            aux.append(value)
        else:
            call[param.name] = value

    return Form(op_id=spec.op_id, ctor=ctor, call=call, aux=tuple(aux), pre=pre, nested=nested)


def _choose_kind(param: Param, rng: Any) -> str:
    kinds = param.kinds
    if len(kinds) == 1:
        return kinds[0]
    weights = [1.0 / (index + 1) for index in range(len(kinds))]
    total = sum(weights)
    draw = rng.random() * total
    for kind, weight in zip(kinds, weights):
        draw -= weight
        if draw <= 0:
            return kind
    return kinds[0]
