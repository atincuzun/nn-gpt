"""Execute a candidate operation and verify the connection it would create.

A form is accepted only when it runs on every probe input, keeps the batch
dimension, returns a finite floating-point tensor, does not mutate the value it
consumed, produces the same rank on inputs of different batch and sequence
length, and keeps a gradient path back to the parameters of the prefix.

Failures are recorded with a reason and are specific to one form in one
context. Nothing is banned globally: the builder simply samples another form.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import signal
import warnings
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn

from .layouts import apply_pre, apply_pre_shape
from .opscan import OpSpec
from .plan import plan_args, plan_ctor
from .settings import AuxSpec, Form, eval_shape, expr_is_static

MAX_AUX_ELEMENTS = 2_000_000
MAX_OUT_ELEMENTS = 4_000_000
CACHE_VERSION = 1


@dataclass
class Outcome:
    ok: bool
    reason: str = ""
    shapes: tuple[tuple[int, ...], ...] = ()
    dtype: str = ""
    rank: int = 0
    out_index: int | None = None
    n_params: int = 0
    aux_params: int = 0
    static_aux: bool = True
    mutates_input: bool = False
    grad_ok: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "reason": self.reason,
            "shapes": [list(shape) for shape in self.shapes],
            "dtype": self.dtype,
            "rank": self.rank,
            "out_index": self.out_index,
            "n_params": self.n_params,
            "aux_params": self.aux_params,
            "static_aux": self.static_aux,
            "mutates_input": self.mutates_input,
            "grad_ok": self.grad_ok,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Outcome":
        return Outcome(
            ok=bool(data["ok"]),
            reason=data.get("reason", ""),
            shapes=tuple(tuple(shape) for shape in data.get("shapes", [])),
            dtype=data.get("dtype", ""),
            rank=int(data.get("rank", 0)),
            out_index=data.get("out_index"),
            n_params=int(data.get("n_params", 0)),
            aux_params=int(data.get("aux_params", 0)),
            static_aux=bool(data.get("static_aux", True)),
            mutates_input=bool(data.get("mutates_input", False)),
            grad_ok=bool(data.get("grad_ok", False)),
        )


class ProbeTimeout(Exception):
    pass


def _alarm_handler(signum: int, frame: Any) -> None:
    raise ProbeTimeout("probe timed out")


class _Deadline:
    def __init__(self, seconds: float) -> None:
        self.seconds = max(float(seconds), 0.0)

    def __enter__(self) -> "_Deadline":
        self.previous = signal.signal(signal.SIGALRM, _alarm_handler)
        signal.setitimer(signal.ITIMER_REAL, self.seconds)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, self.previous)


def _dtype_of(name: str) -> torch.dtype:
    return {"float32": torch.float32, "float64": torch.float64, "int64": torch.int64, "bool": torch.bool}[name]


def _make_aux(
    spec: AuxSpec,
    up_shape: tuple[int, ...],
    generator: torch.Generator,
    varying_dims: frozenset[int] | None = None,
) -> torch.Tensor | None:
    shape = eval_shape(spec.shape, up_shape)
    if shape is None:
        return None
    elements = 1
    for dim in shape:
        elements *= max(int(dim), 0)
    if elements > MAX_AUX_ELEMENTS or elements == 0:
        return None
    dtype = _dtype_of(spec.dtype)
    if spec.init == "randint":
        high = max(int(up_shape[-1]), 1) if up_shape else 1
        return torch.randint(0, high, shape, generator=generator, dtype=torch.int64)
    if spec.init == "bool_rand":
        return torch.rand(shape, generator=generator) > 0.5
    if spec.init == "ones":
        tensor = torch.ones(shape, dtype=dtype)
    elif spec.init == "zeros":
        tensor = torch.zeros(shape, dtype=dtype)
    else:
        tensor = torch.randn(shape, generator=generator, dtype=dtype)
    if varying_dims is not None and dtype.is_floating_point and expr_is_static(spec.shape, varying_dims):
        tensor.requires_grad_(True)
    return tensor


def _stable_seed(*parts: str) -> int:
    digest = hashlib.sha256("|".join(parts).encode()).hexdigest()
    return int(digest[:8], 16)


def _resolve_module(op_id: str) -> Any:
    target: Any = torch
    for part in op_id.split(".")[1:]:
        target = getattr(target, part)
    return target


def build_module(
    spec: OpSpec,
    obj: Any,
    form: Form,
    up_shape: tuple[int, ...],
    generator: torch.Generator,
    varying_dims: frozenset[int] | None = None,
) -> nn.Module:
    kwargs: dict[str, Any] = {}
    for name, nested in form.nested.items():
        kwargs[name] = _resolve_module(nested["op"])(**nested["ctor"])
    for name, ref in plan_ctor(spec, form).items():
        if ref.kind == "setting":
            kwargs[name] = form.ctor[name]
        else:
            tensor = _make_aux(ref.aux, up_shape, generator, varying_dims)
            if tensor is None:
                raise ValueError(f"aux_unavailable:{name}")
            kwargs[name] = tensor
    return obj(**kwargs)


def call_form(
    spec: OpSpec,
    obj: Any,
    form: Form,
    value: torch.Tensor,
    module: nn.Module | None,
    generator: torch.Generator,
    varying_dims: frozenset[int] | None = None,
) -> Any:
    """Materialize the argument plan and call the operation."""
    value = apply_pre(value, form.pre)
    up_shape = tuple(value.shape)
    plan = plan_args(spec, form)
    positional: list[Any] = []
    kwargs: dict[str, Any] = {}

    for ref in plan.positional:
        positional.append(_materialize(ref, form, value, up_shape, spec, generator, varying_dims))
    for name, ref in plan.kwargs:
        kwargs[name] = _materialize(ref, form, value, up_shape, spec, generator, varying_dims)

    if spec.kind == "method":
        target = getattr(value, spec.op_id.rsplit(".", 1)[-1])
    else:
        target = module if module is not None else obj
    return target(*positional, **kwargs)


def _materialize(
    ref: Any,
    form: Form,
    value: torch.Tensor,
    up_shape: tuple[int, ...],
    spec: OpSpec,
    generator: torch.Generator,
    varying_dims: frozenset[int] | None,
) -> Any:
    if ref.kind == "value":
        return value
    if ref.kind == "setting":
        return form.call[ref.name]
    tensor = _make_aux(ref.aux, up_shape, generator, varying_dims)
    if tensor is None:
        raise ValueError(f"aux_unavailable:{ref.name}")
    if ref.kind == "hx":
        return _hx_sequence(spec, tensor)
    if ref.kind == "seq":
        return [value, tensor]
    return tensor


def _hx_sequence(spec: OpSpec, tensor: torch.Tensor) -> Any:
    if "lstm" in spec.op_id.lower():
        return (tensor, tensor.clone())
    return tensor


def _select_tensor(result: Any, out_index: int | None) -> tuple[torch.Tensor | None, int | None]:
    if isinstance(result, torch.Tensor):
        return result, out_index
    if isinstance(result, (tuple, list)):
        tensors = [(index, item) for index, item in enumerate(result) if isinstance(item, torch.Tensor)]
        if not tensors:
            return None, out_index
        if out_index is not None:
            for index, item in tensors:
                if index == out_index:
                    return item, out_index
        index, item = tensors[0]
        return item, index
    return None, out_index


def _varying_dims(inputs: list[torch.Tensor]) -> frozenset[int]:
    """Dimensions whose size differs between any two probe inputs."""
    if len(inputs) < 2:
        return frozenset()
    shapes = [tuple(value.shape) for value in inputs]
    width = min(len(shape) for shape in shapes)
    return frozenset(
        index
        for index in range(width)
        if len({shape[index] for shape in shapes}) > 1
    )


def probe_form(
    spec: OpSpec,
    obj: Any,
    form: Form,
    inputs: list[torch.Tensor],
    timeout: float = 5.0,
    require_grad: bool = True,
    require_float: bool = True,
    require_input_grad: bool = False,
) -> Outcome:
    """Run ``form`` on every probe input and verify the resulting connection."""
    if not inputs:
        return Outcome(False, "no_probe_inputs")
    generator = torch.Generator().manual_seed(_stable_seed(spec.op_id, json.dumps(form.to_dict(), sort_keys=True)))
    module: nn.Module | None = None
    shapes: list[tuple[int, ...]] = []
    out_index = form.out_index
    dtype_name = ""

    varying = _varying_dims([apply_pre(value, form.pre) for value in inputs])
    adapted_shape = apply_pre_shape(tuple(inputs[0].shape), form.pre)
    if spec.kind == "module":
        ctor_names = {param.name for param in spec.ctor}
        for aux in form.aux:
            if aux.param not in ctor_names:
                continue
            if not expr_is_static(aux.shape, varying):
                return Outcome(False, "ctor_aux_varies")
            if aux.dtype != "float32":
                return Outcome(False, "ctor_aux_dtype_unsupported")
    try:
        with warnings.catch_warnings(), _Deadline(timeout):
            warnings.simplefilter("ignore")
            if spec.kind == "module":
                module = build_module(spec, obj, form, adapted_shape, generator, varying)
                module.eval()
            for value in inputs:
                before = value.detach().clone()
                result = call_form(spec, obj, form, value, module, generator, varying)
                tensor, chosen = _select_tensor(result, out_index)
                if tensor is None:
                    return Outcome(False, "no_tensor_output")
                out_index = chosen
                if require_float and tensor.dtype not in {torch.float32, torch.float64, torch.bfloat16, torch.float16}:
                    return Outcome(False, f"non_float_output:{tensor.dtype}")
                if tensor.numel() > MAX_OUT_ELEMENTS:
                    return Outcome(False, "output_too_large")
                if tensor.numel() == 0:
                    return Outcome(False, "empty_output")
                if tensor.dtype.is_floating_point and not torch.isfinite(tensor.detach()).all():
                    return Outcome(False, "non_finite_output")
                if tensor.shape[0] != value.shape[0]:
                    return Outcome(False, "batch_dim_lost")
                if not torch.equal(before, value.detach()):
                    return Outcome(False, "mutates_input")
                shapes.append(tuple(int(dim) for dim in tensor.shape))
                dtype_name = str(tensor.dtype).replace("torch.", "")
    except ProbeTimeout:
        return Outcome(False, "timeout")
    except (ValueError, TypeError, RuntimeError, IndexError, AttributeError, NotImplementedError, ArithmeticError) as exc:
        return Outcome(False, f"{type(exc).__name__}: {exc}"[:200])
    except Exception as exc:  # noqa: BLE001 - an operation may raise anything
        return Outcome(False, f"{type(exc).__name__}: {exc}"[:200])

    ranks = {len(shape) for shape in shapes}
    if len(ranks) != 1:
        return Outcome(False, "rank_unstable")

    n_params = (
        sum(param.numel() for param in module.parameters() if param.requires_grad)
        if module is not None
        else 0
    )
    static_aux = all(expr_is_static(aux.shape, varying) for aux in form.aux)
    aux_params = 0
    for aux in form.aux:
        if aux.dtype != "float32" or not expr_is_static(aux.shape, varying):
            continue
        shape = eval_shape(aux.shape, tuple(inputs[0].shape))
        if shape is None:
            continue
        elements = 1
        for dim in shape:
            elements *= max(int(dim), 0)
        aux_params += elements

    grad_ok = False
    if require_grad:
        grad_ok, reason = _check_grad(spec, obj, form, inputs[0], module, require_input_grad, varying)
        if not grad_ok:
            return Outcome(False, reason)

    return Outcome(
        ok=True,
        shapes=tuple(shapes),
        dtype=dtype_name,
        rank=shapes[0].__len__(),
        out_index=out_index,
        n_params=n_params,
        aux_params=aux_params,
        static_aux=static_aux,
        grad_ok=grad_ok,
    )


def _check_grad(
    spec: OpSpec,
    obj: Any,
    form: Form,
    value: torch.Tensor,
    module: nn.Module | None,
    require_input_grad: bool,
    varying_dims: frozenset[int] | None = None,
) -> tuple[bool, str]:
    """Verify the connection keeps a usable gradient path.

    ``require_input_grad`` demands that gradient reaches the consumed value, so
    a node cannot silently cut the prefix off from training.
    """
    generator = torch.Generator().manual_seed(1234)
    try:
        with warnings.catch_warnings(), _Deadline(5.0):
            warnings.simplefilter("ignore")
            probe_value = value.detach().clone().requires_grad_(value.dtype.is_floating_point)
            if module is not None:
                module.zero_grad(set_to_none=True)
            result = call_form(spec, obj, form, probe_value, module, generator, varying_dims)
            tensor, _ = _select_tensor(result, form.out_index)
            if tensor is None:
                return False, "no_tensor_output"
            if not tensor.requires_grad:
                return False, "no_gradient_path"
            tensor.float().sum().backward()
            param_grads = [param.grad for param in module.parameters()] if module is not None else []
            param_grads = [grad for grad in param_grads if grad is not None]
            if require_input_grad and probe_value.grad is None:
                return False, "no_input_gradient"
            grads = list(param_grads)
            if probe_value.grad is not None:
                grads.append(probe_value.grad)
            if not grads:
                return False, "no_gradient_path"
            if not all(torch.isfinite(grad).all() for grad in grads):
                return False, "non_finite_gradient"
            return True, ""
    except Exception as exc:  # noqa: BLE001 - any failure means the connection is not trainable
        return False, f"grad_{type(exc).__name__}: {exc}"[:160]


class ProbeCache:
    """Persistent record of verified and rejected forms."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = pathlib.Path(path)
        self.entries: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            try:
                payload = json.loads(self.path.read_text())
                if payload.get("version") == CACHE_VERSION:
                    self.entries = payload.get("entries", {})
            except json.JSONDecodeError:
                self.entries = {}

    @staticmethod
    def key(spec: OpSpec, form: Form, inputs: list[torch.Tensor]) -> str:
        return json.dumps(
            {
                "op": spec.op_id,
                "form": form.to_dict(),
                "inputs": [[list(value.shape), str(value.dtype)] for value in inputs],
                "torch": torch.__version__,
            },
            sort_keys=True,
        )

    def get(self, key: str) -> Outcome | None:
        entry = self.entries.get(key)
        return Outcome.from_dict(entry) if entry else None

    def put(self, key: str, outcome: Outcome) -> None:
        self.entries[key] = outcome.to_dict()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({"version": CACHE_VERSION, "entries": self.entries}, sort_keys=True))


@dataclass
class FailureLog:
    records: list[dict[str, Any]] = field(default_factory=list)

    def add(self, op_id: str, reason: str, context: dict[str, Any]) -> None:
        self.records.append({"op": op_id, "reason": reason, "context": context})

    def counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for record in self.records:
            counts[record["op"]] = counts.get(record["op"], 0) + 1
        return counts
