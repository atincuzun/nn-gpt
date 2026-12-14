"""Extract the composable operation space from the installed torch build.

Every candidate is discovered from the live torch module objects: ``torch.nn``
module classes, ``torch.nn.functional`` callables, and top-level ``torch``
functions. Nothing comes from a checked-in plan or catalogue, so the space
tracks the installed build.

Parameter kinds are candidates, not verdicts. A parameter such as ``bias`` may
be a bool in one signature and a tensor in another, and ``padding`` may be an
int, a tuple, or a mode string, so each parameter carries an ordered tuple of
candidate kinds. The probe decides which candidate actually works.

Items that cannot serve as an operation inside a network composition are
excluded structurally and recorded in the scan report: containers, global-state
and IO entry points, compilation and autograd bookkeeping, and modules whose
forward needs a supervised target.
"""

from __future__ import annotations

import ast
import inspect
import json
import pathlib
import re
import types
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

KINDS = ("tensor", "tensor_seq", "int", "float", "bool", "str", "tuple", "dtype", "any")

NAME_KIND_HINTS: dict[str, tuple[str, ...]] = {
    "input": ("tensor",),
    "inputs": ("tensor_seq", "tensor"),
    "x": ("tensor",),
    "tensor": ("tensor",),
    "tensors": ("tensor_seq", "tensor"),
    "seq": ("tensor_seq", "tensor"),
    "weight": ("tensor",),
    "bias": ("bool", "tensor"),
    "other": ("tensor",),
    "mat1": ("tensor",),
    "mat2": ("tensor",),
    "a": ("tensor",),
    "b": ("tensor",),
    "c": ("tensor",),
    "q": ("tensor",),
    "k": ("int", "tensor"),
    "v": ("tensor",),
    "query": ("tensor",),
    "key": ("tensor",),
    "value": ("tensor", "float", "int"),
    "src": ("tensor",),
    "tgt": ("tensor",),
    "hx": ("tensor", "tensor_seq"),
    "indices": ("tensor",),
    "index": ("tensor",),
    "mask": ("tensor",),
    "src_mask": ("tensor",),
    "tgt_mask": ("tensor",),
    "memory_mask": ("tensor",),
    "attn_mask": ("tensor",),
    "attention_mask": ("tensor",),
    "key_padding_mask": ("tensor",),
    "src_key_padding_mask": ("tensor",),
    "tgt_key_padding_mask": ("tensor",),
    "memory_key_padding_mask": ("tensor",),
    "running_mean": ("tensor",),
    "running_var": ("tensor",),
    "sample": ("tensor",),
    "samples": ("tensor",),
    "input1": ("tensor",),
    "input2": ("tensor",),
    "data": ("tensor",),
    "values": ("tensor",),
    "condition": ("tensor",),
    "base": ("tensor", "float", "int"),
    "exponent": ("tensor", "float", "int"),
    "window": ("tensor",),
    "kernel": ("tensor",),
    "signal": ("tensor",),
    "x1": ("tensor",),
    "x2": ("tensor",),
    "dim": ("int", "tuple"),
    "dims": ("tuple", "int"),
    "axis": ("int", "tuple"),
    "size": ("int", "tuple"),
    "sizes": ("tuple", "int"),
    "shape": ("tuple",),
    "normalized_shape": ("tuple", "int"),
    "output_size": ("int", "tuple"),
    "kernel_size": ("int", "tuple"),
    "stride": ("int", "tuple"),
    "padding": ("int", "tuple", "str"),
    "dilation": ("int", "tuple"),
    "output_padding": ("int", "tuple"),
    "pad": ("int", "tuple", "str"),
    "scale_factor": ("float", "tuple"),
    "window_size": ("int", "tuple"),
    "grid": ("tuple",),
    "num_features": ("int",),
    "in_features": ("int",),
    "out_features": ("int",),
    "in_channels": ("int",),
    "out_channels": ("int",),
    "features": ("int",),
    "embedding_dim": ("int",),
    "embed_dim": ("int",),
    "hidden_size": ("int",),
    "input_size": ("int",),
    "proj_size": ("int",),
    "num_embeddings": ("int",),
    "num_heads": ("int",),
    "nhead": ("int",),
    "heads": ("int",),
    "head_dim": ("int",),
    "groups": ("int",),
    "num_groups": ("int",),
    "num_layers": ("int",),
    "num_blocks": ("int",),
    "num_classes": ("int",),
    "num_chunks": ("int",),
    "chunks": ("int",),
    "chunk": ("int",),
    "split_size": ("int",),
    "sections": ("int", "tuple"),
    "num_splits": ("int",),
    "start_dim": ("int",),
    "end_dim": ("int",),
    "steps": ("int",),
    "num_steps": ("int",),
    "count": ("int",),
    "topk": ("int",),
    "n": ("int", "float"),
    "rank": ("int",),
    "bins": ("int",),
    "num_samples": ("int",),
    "max_norm": ("float",),
    "norm_type": ("float", "int"),
    "p": ("float", "int"),
    "eps": ("float",),
    "momentum": ("float",),
    "lr": ("float",),
    "alpha": ("float",),
    "beta": ("float",),
    "gamma": ("float",),
    "delta": ("float",),
    "theta": ("float",),
    "scale": ("float",),
    "fill_value": ("float", "int"),
    "ratio": ("float",),
    "dropout": ("float",),
    "temperature": ("float",),
    "gain": ("float",),
    "threshold": ("float",),
    "negative_slope": ("float",),
    "weight_decay": ("float",),
    "lower": ("float",),
    "upper": ("float",),
    "power": ("float", "int"),
    "std": ("float", "tensor"),
    "mean": ("float", "tensor"),
    "var": ("float", "tensor"),
    "tol": ("float",),
    "inplace": ("bool",),
    "keepdim": ("bool",),
    "train": ("bool",),
    "training": ("bool",),
    "center": ("bool",),
    "elementwise_affine": ("bool",),
    "affine": ("bool",),
    "track_running_stats": ("bool",),
    "batch_first": ("bool",),
    "bidirectional": ("bool",),
    "residual": ("bool",),
    "append": ("bool",),
    "deterministic": ("bool",),
    "requires_grad": ("bool",),
    "sorted": ("bool",),
    "descending": ("bool",),
    "stable": ("bool",),
    "as_tuple": ("bool",),
    "average": ("bool",),
    "ceil_mode": ("bool",),
    "count_include_pad": ("bool",),
    "divisor_override": ("int",),
    "return_indices": ("bool",),
    "return_inverse": ("bool",),
    "return_counts": ("bool",),
    "normed": ("bool",),
    "unbiased": ("bool",),
    "correction": ("int",),
    "full_matrices": ("bool",),
    "symmetric": ("bool",),
    "unitriangular": ("bool",),
    "compute_uv": ("bool",),
    "reuse_input": ("bool",),
    "validate_args": ("bool",),
    "check_errors": ("bool",),
    "same": ("bool",),
    "reverse": ("bool",),
    "need_weights": ("bool",),
    "average_attn_weights": ("bool",),
    "is_causal": ("bool",),
    "mode": ("str",),
    "padding_mode": ("str",),
    "reduction": ("str",),
    "nonlinearity": ("str",),
    "memory_format": ("str",),
    "layout": ("str",),
    "device": ("str", "any"),
    "algorithm": ("str",),
    "method": ("str",),
    "scheme": ("str",),
    "format": ("str",),
    "order": ("str",),
    "side": ("str",),
    "size_average": ("str", "bool"),
    "dtype": ("dtype",),
    "dtype_": ("dtype",),
    "out_dtype": ("dtype",),
    "out": ("tensor",),
}

NON_OP_TORCH_NAMES = {
    "save", "load", "manual_seed", "seed", "initial_seed", "get_rng_state", "set_rng_state",
    "default_generator", "set_num_threads", "get_num_threads", "set_num_interop_threads",
    "get_num_interop_threads", "set_flush_denormal", "get_default_dtype", "set_default_dtype",
    "get_default_device", "set_default_device", "compile", "jit", "use_deterministic_algorithms",
    "are_deterministic_algorithms_enabled", "set_warn_always", "is_warn_always_enabled",
    "set_printoptions", "get_printoptions", "set_grad_enabled", "is_grad_enabled",
    "enable_grad", "no_grad", "inference_mode", "is_inference_mode_enabled",
    "autocast", "set_autocast_enabled", "is_autocast_enabled", "autograd", "ops", "nn",
    "functional", "linalg", "fft", "special", "distributions", "optim", "utils", "testing",
    "hub", "export", "onnx", "backends", "cuda", "mps", "xpu", "cpu", "serialization",
    "storage", "library", "profiler", "futures", "multiprocessing", "random", "version",
    "sym_float", "sym_int", "sym_max", "sym_min", "sym_not", "sym_sqrt", "sym_constrain_range",
    "sym_constrain_size", "sym_constrain_size_for", "sym_sum", "generator", "Stream",
    "Event", "UntypedStorage", "TypedStorage", "Storage", "device", "dtype", "layout",
    "memory_format", "finfo", "iinfo", "Size", "Tensor", "Generator", "DefaultDType",
    "set_anomaly_enabled", "is_anomaly_enabled", "set_anomaly_mode", "nested_tensor",
    "assert_close", "assert_allclose", "from_numpy", "frombuffer", "from_file", "from_dlpack",
    "set_float32_matmul_precision", "get_float32_matmul_precision", "add_module", "nan",
    "inf", "e", "pi", "euler_constant", "newaxis", "from_blob", "load_library",
    "is_tensor", "is_storage", "is_nonzero", "isclose", "typename", "result_type",
    "promote_types", "can_cast", "empty_strided", "from_dlpack",
}

NON_OP_TORCH_PREFIXES = (
    "set_", "get_", "is_", "use_", "register_", "unregister_", "assert_", "compile",
    "import_", "export_", "jit_", "autograd_", "distributed_", "cuda_", "mps_", "xpu_",
    "onnx_", "profiler_", "storage_", "library_", "testing_", "utils_", "optim_", "nn_",
    "linalg_", "fft_", "special_", "distributions_", "random_", "hub_", "backends_",
    "multiprocessing_", "futures_", "serialization_", "func_", "nested_", "sym_",
)

NON_OP_METHOD_NAMES = {
    "backward", "numpy", "item", "tolist", "data_ptr", "storage", "storage_offset",
    "record_stream", "pin_memory", "share_memory_", "apply_", "map_", "requires_grad_",
    "retain_grad", "register_hook", "register_post_accumulate_grad_hook", "hash_tensor",
    "type", "is_coalesced", "coalesce", "to_sparse", "to_dense", "to_mkldnn", "cpu", "cuda",
    "xpu", "mps", "ipu", "hpu", "meta", "is_inference", "is_quantized", "is_sparse",
    "is_sparse_csr", "is_nested", "is_mkldnn", "is_shared", "is_pinned", "is_distributed",
    "is_nonzero", "has_names", "names", "dim", "size", "stride", "element_size",
    "numel", "ndimension", "is_contiguous", "is_floating_point", "is_complex",
    "is_signed", "is_set_to", "get_device", "type_as", "as_subclass", "data",
    "dense_dim", "sparse_dim", "sparse_resize_", "sparse_resize_and_clear_",
    "scatter_reduce_", "index_put_", "put_", "set_", "fill_", "zero_", "resize_",
    "resize_as_", "set_", "untyped_storage", "typed_storage", "_reduce_ex_internal",
}

NON_OP_METHOD_PREFIXES = ("is_", "has_", "to_", "register_", "untyped_", "typed_")

NON_OP_FUNCTIONAL_NAMES = {
    "torch", "nn", "math", "warnings", "handle_torch_function", "has_torch_function",
    "is_tensor", "is_grad_enabled", "no_grad", "set_grad_enabled", "enable_grad",
    "inference_mode", "assert_allclose", "torch_function", "pairwise_distance",
}

CONTAINER_MODULES = (nn.Sequential, nn.ModuleList, nn.ModuleDict, nn.ParameterList, nn.ParameterDict)

_DOC_SIG = re.compile(r"^\s*([A-Za-z_][\w.]*)\s*\((.*?)\)\s*(?:->.*)?\s*$", re.M | re.S)
_DOC_ARG = re.compile(r"^(\s+)(\w+)\s*(?:\(([^)]{0,160})\))?\s*:")


@dataclass(frozen=True)
class Param:
    name: str
    kinds: tuple[str, ...]
    required: bool
    has_default: bool
    default: Any
    annotation: str
    star: str = ""

    @property
    def kind(self) -> str:
        return self.kinds[0]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kinds": list(self.kinds),
            "required": self.required,
            "has_default": self.has_default,
            "default": repr(self.default) if self.has_default else None,
            "annotation": self.annotation,
            "star": self.star,
        }


@dataclass(frozen=True)
class OpSpec:
    op_id: str
    kind: str
    ctor: tuple[Param, ...] = ()
    call: tuple[Param, ...] = ()
    sig_source: str = "inspect"
    doc_sig: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_id": self.op_id,
            "kind": self.kind,
            "sig_source": self.sig_source,
            "doc_sig": self.doc_sig,
            "ctor": [param.to_dict() for param in self.ctor],
            "call": [param.to_dict() for param in self.call],
        }


@dataclass
class ScanReport:
    torch_version: str
    included: dict[str, int] = field(default_factory=dict)
    excluded: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "torch_version": self.torch_version,
            "included": self.included,
            "excluded": self.excluded,
        }


def _split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    current: list[str] = []
    for char in text:
        if char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
        if char == "," and depth == 0:
            parts.append("".join(current).strip())
            current = []
            continue
        current.append(char)
    tail = "".join(current).strip()
    if tail:
        parts.append(tail)
    return parts


def _literal(text: str) -> tuple[bool, Any]:
    try:
        return True, ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return False, text


def _kinds_from_annotation(annotation: str) -> tuple[str, ...]:
    text = (annotation or "").replace(" ", "")
    found: list[str] = []
    if "Tensor" in text:
        found.append("tensor")
    sequence_of_tensors = "Tensor" in text and any(
        token in text for token in ("sequence", "Sequence", "list", "List", "tuple", "Tuple")
    )
    if sequence_of_tensors:
        found.insert(0, "tensor_seq")
    if "dtype" in text:
        found.append("dtype")
    if "bool" in text:
        found.append("bool")
    if "int" in text and "print" not in text:
        found.append("int")
    if "float" in text or "Number" in text:
        found.append("float")
    if any(token in text for token in ("Tuple", "tuple", "List", "list", "Sequence", "Size")):
        found.append("tuple")
    if "str" in text:
        found.append("str")
    if "None" in text:
        found.append("any")
    return tuple(found)


def _kinds_from_default(default: Any) -> tuple[str, ...]:
    if isinstance(default, bool):
        return ("bool",)
    if isinstance(default, int):
        return ("int",)
    if isinstance(default, float):
        return ("float",)
    if isinstance(default, str):
        return ("str",)
    if isinstance(default, (tuple, list)):
        return ("tuple",)
    if isinstance(default, torch.dtype):
        return ("dtype",)
    return ()


def _kind_candidates(name: str, annotation: str, has_default: bool, default: Any) -> tuple[str, ...]:
    ordered: list[str] = []
    for source in (
        _kinds_from_annotation(annotation),
        _kinds_from_default(default) if has_default else (),
        NAME_KIND_HINTS.get(name.lower(), ()),
    ):
        for kind in source:
            if kind not in ordered:
                ordered.append(kind)
    if not ordered:
        ordered.append("any")
    return tuple(ordered)


def _params_from_signature(signature: inspect.Signature, drop_self: bool = True) -> tuple[Param, ...]:
    params: list[Param] = []
    for name, param in signature.parameters.items():
        if drop_self and name in {"self", "cls"}:
            continue
        if param.kind is inspect.Parameter.VAR_POSITIONAL:
            params.append(Param(name, ("any",), False, False, None, "", "*"))
            continue
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            params.append(Param(name, ("any",), False, False, None, "", "**"))
            continue
        annotation = "" if param.annotation is inspect.Parameter.empty else str(param.annotation)
        has_default = param.default is not inspect.Parameter.empty
        default = param.default if has_default else None
        required = not has_default and param.kind is not inspect.Parameter.KEYWORD_ONLY
        kinds = _kind_candidates(name, annotation, has_default, default)
        params.append(Param(name, kinds, required, has_default, default, annotation))
    return tuple(params)


def _doc_arg_types(doc: str) -> dict[str, str]:
    """Recover per-argument types from the ``Args:`` block of a docstring."""
    types_by_name: dict[str, str] = {}
    if not isinstance(doc, str):
        return types_by_name
    lines = doc.splitlines()
    for index, line in enumerate(lines):
        if line.strip() not in {"Args:", "Arguments:", "Keyword args:", "Keyword Args:"}:
            continue
        base_indent: int | None = None
        for candidate in lines[index + 1:]:
            if candidate.strip() and not candidate.startswith((" ", "\t")):
                break
            match = _DOC_ARG.match(candidate)
            if not match:
                continue
            indent = len(match.group(1))
            if base_indent is None:
                base_indent = indent
            if indent != base_indent:
                continue
            types_by_name.setdefault(match.group(2), (match.group(3) or "").strip())
    return types_by_name


def _params_from_doc(obj: Any) -> tuple[str, tuple[Param, ...]] | None:
    doc = getattr(obj, "__doc__", None)
    if not isinstance(doc, str):
        return None
    match = _DOC_SIG.search(doc)
    if not match:
        return None
    raw_sig = match.group(0).strip()
    arg_types = _doc_arg_types(doc)
    params: list[Param] = []
    for chunk in _split_top_level(match.group(2)):
        chunk = chunk.strip()
        if not chunk or chunk == "*":
            continue
        star = ""
        while chunk.startswith("*"):
            star += "*"
            chunk = chunk[1:].strip()
        if not chunk:
            continue
        annotation = ""
        default_text: str | None = None
        if ":" in chunk and "=" in chunk and chunk.index(":") < chunk.index("="):
            name_part, rest = chunk.split(":", 1)
            annotation, default_text = rest.split("=", 1)
            name = name_part.strip()
        elif ":" in chunk and "=" not in chunk:
            name_part, annotation = chunk.split(":", 1)
            name = name_part.strip()
        elif "=" in chunk:
            name, default_text = chunk.split("=", 1)
            name = name.strip()
        else:
            name = chunk
        annotation = annotation.strip()
        if not annotation:
            annotation = arg_types.get(name, "")
        has_default = default_text is not None
        default: Any = None
        if has_default:
            parsed, value = _literal(default_text.strip())
            default = value if parsed else default_text.strip()
        if star:
            params.append(Param(name, ("any",), False, False, None, annotation, star))
            continue
        if not name.isidentifier():
            # The docstring line was not a real signature; a partially parsed
            # signature would invent arguments the operation does not have.
            return None
        kinds = _kind_candidates(name, annotation, has_default, default)
        params.append(Param(name, kinds, not has_default, has_default, default, annotation))
    return raw_sig, tuple(params)


def _params_from_class_doc(cls: type) -> tuple[Param, ...]:
    """Build constructor parameters from a class docstring ``Args:`` block.

    Modules such as ``nn.LSTM`` declare ``__init__(*args, **kwargs)``, so the
    constructor arguments are only documented.
    """
    arg_types = _doc_arg_types(getattr(cls, "__doc__", "") or "")
    params: list[Param] = []
    for name, annotation in arg_types.items():
        if name in {"self", "cls"}:
            continue
        kinds = _kind_candidates(name, annotation, False, None)
        params.append(Param(name, kinds, True, False, None, annotation))
    return tuple(params)


def _signature_params(obj: Any, drop_self: bool = True) -> tuple[str, str, tuple[Param, ...]]:
    try:
        signature = inspect.signature(obj)
    except (TypeError, ValueError):
        signature = None
    if signature is not None:
        params = _params_from_signature(signature, drop_self=drop_self)
        if params and not all(param.star for param in params):
            return "inspect", str(signature), params
    doc_parsed = _params_from_doc(obj)
    if doc_parsed is not None:
        raw_sig, params = doc_parsed
        if params:
            return "doc", raw_sig, params
    if signature is not None and params:
        return "inspect", str(signature), params
    return "none", "", (Param("input", ("tensor",), True, False, None, ""),)


def _is_op_callable(obj: Any) -> bool:
    if inspect.isclass(obj) or inspect.ismodule(obj):
        return False
    if isinstance(obj, (types.BuiltinFunctionType, types.FunctionType)):
        return True
    if inspect.ismethoddescriptor(obj) or inspect.isbuiltin(obj):
        return True
    return type(obj).__name__ in {"builtin_function_or_method", "cython_function_or_method", "function"}


def _module_needs_target(forward_params: tuple[Param, ...]) -> bool:
    names = {param.name.lower() for param in forward_params}
    return bool(names & {"target", "targets", "label", "labels", "y"})


def scan(
    include_torch: bool = True,
    include_functional: bool = True,
    include_modules: bool = True,
    include_methods: bool = True,
) -> tuple[dict[str, OpSpec], dict[str, Any], ScanReport]:
    """Return (specs, objects, report) for the installed torch build."""
    specs: dict[str, OpSpec] = {}
    objects: dict[str, Any] = {}
    report = ScanReport(torch_version=torch.__version__)

    if include_modules:
        for name, obj in vars(nn).items():
            if name.startswith("_"):
                continue
            if not (isinstance(obj, type) and issubclass(obj, nn.Module)):
                continue
            op_id = f"torch.nn.{name}"
            if obj is nn.Module:
                report.excluded[op_id] = "base module, not an operation"
                continue
            if issubclass(obj, CONTAINER_MODULES):
                report.excluded[op_id] = "container, holds other operations"
                continue
            ctor_source, ctor_doc, ctor_params = _signature_params(obj.__init__, drop_self=True)
            if all(param.star for param in ctor_params):
                doc_params = _params_from_class_doc(obj)
                if doc_params:
                    ctor_params = doc_params
                    ctor_source = "class_doc"
            call_source, call_doc, call_params = _signature_params(obj.forward, drop_self=True)
            if _module_needs_target(call_params):
                report.excluded[op_id] = "forward requires a supervised target"
                continue
            specs[op_id] = OpSpec(
                op_id=op_id,
                kind="module",
                ctor=ctor_params,
                call=call_params,
                sig_source=f"ctor:{ctor_source}/call:{call_source}",
                doc_sig=f"{ctor_doc} | {call_doc}",
            )
            objects[op_id] = obj
        report.included["module"] = sum(1 for spec in specs.values() if spec.kind == "module")

    if include_functional:
        before = len(specs)
        for name, obj in vars(F).items():
            if name.startswith("_") or name in NON_OP_FUNCTIONAL_NAMES:
                continue
            if not _is_op_callable(obj):
                continue
            op_id = f"torch.nn.functional.{name}"
            source, doc_sig, params = _signature_params(obj, drop_self=False)
            specs[op_id] = OpSpec(op_id=op_id, kind="functional", call=params, sig_source=source, doc_sig=doc_sig)
            objects[op_id] = obj
        report.included["functional"] = len(specs) - before

    if include_torch:
        before = len(specs)
        for name, obj in vars(torch).items():
            if name.startswith("_"):
                continue
            op_id = f"torch.{name}"
            if name in NON_OP_TORCH_NAMES or name.startswith(NON_OP_TORCH_PREFIXES):
                report.excluded[op_id] = "global state, IO, compilation, or namespace entry point"
                continue
            if not _is_op_callable(obj):
                report.excluded[op_id] = "not a plain callable operation"
                continue
            source, doc_sig, params = _signature_params(obj, drop_self=False)
            specs[op_id] = OpSpec(op_id=op_id, kind="torch_fn", call=params, sig_source=source, doc_sig=doc_sig)
            objects[op_id] = obj
        report.included["torch_fn"] = len(specs) - before

    if include_methods:
        before = len(specs)
        for name in dir(torch.Tensor):
            if name.startswith("_"):
                continue
            op_id = f"torch.Tensor.{name}"
            if name in NON_OP_METHOD_NAMES or name.startswith(NON_OP_METHOD_PREFIXES):
                report.excluded[op_id] = "shape query, device move, or state mutation, not an operation"
                continue
            obj = getattr(torch.Tensor, name, None)
            if obj is None or not callable(obj):
                report.excluded[op_id] = "not a callable operation"
                continue
            source, doc_sig, params = _signature_params(obj, drop_self=True)
            if not params:
                source, doc_sig, params = "none", "", ()
            specs[op_id] = OpSpec(op_id=op_id, kind="method", call=params, sig_source=source, doc_sig=doc_sig)
            objects[op_id] = obj
        report.included["method"] = len(specs) - before

    return specs, objects, report


def save_scan(specs: dict[str, OpSpec], report: ScanReport, path: Any) -> None:
    payload = {
        "report": report.to_dict(),
        "ops": [specs[op_id].to_dict() for op_id in sorted(specs)],
    }
    pathlib.Path(path).write_text(json.dumps(payload, indent=2, sort_keys=True))
