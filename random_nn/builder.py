"""Contract-driven random graph construction.

The only fixed points are the external input (token IDs) and the required
output (one score per class). Encoder, body, bridge, and head operations are
all sampled from the registry and probed against PyTorch. A failed probe is
recorded for that concrete form and context. It is never a global ban.
"""

from __future__ import annotations

import dataclasses
import random
import time
from typing import Any

import torch

from .graph import Graph, Node, ValueInfo, dtype_name, shape_list
from .probe import ProbeError, ProbeResult, probe_form
from .registry import FormSpec, OperationRegistry


@dataclasses.dataclass
class Value:
    id: str
    info: ValueInfo
    tensor: torch.Tensor


@dataclasses.dataclass
class Failure:
    form_id: str
    operation: str
    reason: str
    context: dict[str, Any]


@dataclasses.dataclass
class Candidate:
    form: FormSpec
    input_values: list[Value | Any]
    bindings: dict[str, Any]
    settings: dict[str, Any]
    result: ProbeResult
    width: int | None = None


@dataclasses.dataclass
class BuildResult:
    status: str
    graph: Graph | None
    failures: list[Failure]
    meta: dict[str, Any]
    reason: str = ""


def _kind(port: dict[str, Any]) -> str:
    return str(port.get("kind", "tensor")).lower()


def _is_tensor_kind(kind: str) -> bool:
    return "tensor" in kind or kind in {"value", "mask", "index"}


def _port_accepts_token(port: dict[str, Any]) -> bool:
    dtype = str(port.get("dtype", "")).lower()
    if "float" in dtype or "floating" in dtype:
        return False
    return "int" in dtype or "index" in dtype or "token" in dtype

def _is_sequence_kind(kind: str) -> bool:
    return "sequence" in kind or kind in {"list"}


class Builder:
    def __init__(
        self,
        config: dict[str, Any],
        registry: OperationRegistry,
        seed: int | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        configured_seed = int(config.get("seed", 0))
        self.seed = configured_seed if seed is None else int(seed)
        self.rng = random.Random(self.seed)
        self.values: dict[str, Value] = {}
        self.nodes: list[Node] = []
        self.failures: list[Failure] = []
        self.value_counter = 0
        self.probe_seconds = 0.0
        self.search_stats: dict[str, int] = {
            "encoder_probed": 0,
            "encoder_found": 0,
            "head_probed": 0,
            "head_found": 0,
            "adapter_probed": 0,
            "adapter_found": 0,
            "reducer_probed": 0,
            "reducer_found": 0,
        }
        self._encoders: list[Candidate] | None = None
        self._heads: list[Candidate] | None = None
        self._adapters: dict[tuple[Any, int], Candidate | None] = {}
        self._reducers: dict[tuple[Any, int], Candidate | None] = {}

    # ------------------------------------------------------------------
    # Value and node helpers
    # ------------------------------------------------------------------
    def _new_value(self, tensor: torch.Tensor, source: str, path: tuple[Any, ...] = ()) -> Value:
        value_id = f"v{self.value_counter}"
        self.value_counter += 1
        info = ValueInfo(
            id=value_id,
            kind="tensor",
            dtype=dtype_name(tensor.dtype),
            shape=shape_list(tensor.shape),
            path=list(path) if path else None,
            source=source,
        )
        value = Value(value_id, info, tensor)
        self.values[value_id] = value
        return value

    def _raw(self, item: Value | Any) -> Any:
        if isinstance(item, Value):
            return item.tensor
        if isinstance(item, list) and item and isinstance(item[0], Value):
            return [v.tensor for v in item]
        return item

    def _add_node(
        self,
        form: FormSpec,
        input_values: list[Value | Any],
        bindings: dict[str, Any],
        settings_override: dict[str, Any] | None = None,
    ) -> tuple[Node, list[Value]]:
        raw_inputs = [self._raw(item) for item in input_values]
        result = probe_form(form, raw_inputs, self.config, settings_override)
        self.probe_seconds += result.elapsed
        node_id = f"n{len(self.nodes)}"
        outputs: list[Value] = []
        for output in result.outputs:
            outputs.append(self._new_value(output.tensor, node_id, output.path))
        node = Node(
            id=node_id,
            op=form.operation,
            form_id=form.form_id,
            kind="module" if result.is_module else "function",
            ctor_settings=result.settings or {} if result.is_module else {},
            call_settings=result.settings or {} if not result.is_module else {},
            inputs=bindings,
            outputs=[v.id for v in outputs],
            output_count=len(outputs),
        )
        self.nodes.append(node)
        return node, outputs

    def _probe(
        self,
        form: FormSpec,
        input_values: list[Value | Any],
        bindings: dict[str, Any],
        settings_override: dict[str, Any] | None = None,
    ) -> Candidate | None:
        try:
            result = probe_form(form, [self._raw(item) for item in input_values], self.config, settings_override)
        except ProbeError:
            return None
        return Candidate(
            form=form,
            input_values=input_values,
            bindings=bindings,
            settings=result.settings or {},
            result=result,
        )

    def _add_candidate(self, candidate: Candidate) -> tuple[Node, list[Value]]:
        return self._add_node(
            candidate.form,
            candidate.input_values,
            candidate.bindings,
            candidate.settings,
        )

    # ------------------------------------------------------------------
    # Contract search: encoder
    # ------------------------------------------------------------------
    def _single_tensor_port(self, form: FormSpec) -> dict[str, Any] | None:
        required = []
        for port in form.inputs:
            if _kind(port) == "tensor_sequence" or _is_sequence_kind(_kind(port)):
                return None
            if bool(port.get("required", True)):
                if _is_tensor_kind(_kind(port)):
                    required.append(port)
                else:
                    return None
        if len(required) != 1:
            return None
        return required[0]

    def _search_encoders(self, input_value: Value) -> list[Candidate]:
        if self._encoders is not None:
            return self._encoders
        candidates: list[Candidate] = []
        forms = sorted(
            self.registry.forward_forms,
            key=lambda f: (len(f.inputs), f.operation),
        )
        for form in forms:
            port = self._single_tensor_port(form)
            if port is None or not _port_accepts_token(port):
                continue
            self.search_stats["encoder_probed"] += 1
            port_name = str(port.get("name") or "input")
            candidate = self._probe(
                form,
                [input_value],
                {port_name: input_value.id},
            )
            if candidate is None:
                continue
            if not any(out.tensor.is_floating_point() for out in candidate.result.outputs):
                continue
            candidates.append(candidate)
            self.search_stats["encoder_found"] += 1
            if len(candidates) >= int(self.config.get("search", {}).get("max_encoder_candidates", 32)):
                break
        self._encoders = candidates
        return candidates

    # ------------------------------------------------------------------
    # Contract search: head
    # ------------------------------------------------------------------
    def _head_settings(self, form: FormSpec, width: int) -> dict[str, Any]:
        out_size = int(self.config.get("output", {}).get("size", 11))
        overrides: dict[str, Any] = {}
        if "in_features" in form.settings:
            overrides["in_features"] = width
        if "out_features" in form.settings:
            overrides["out_features"] = out_size
        if "num_classes" in form.settings:
            overrides["num_classes"] = out_size
        if "out_channels" in form.settings:
            overrides["out_channels"] = out_size
        return overrides

    def _search_heads(self) -> list[Candidate]:
        if self._heads is not None:
            return self._heads
        probe_cfg = self.config.get("probe", {})
        batch = int(probe_cfg.get("batch", 1))
        out_size = int(self.config.get("output", {}).get("size", 11))
        widths = self.config.get("contract", {}).get("head_widths", [8, 16, 32, 64, 128, 257])
        forms = sorted(
            self.registry.forward_forms,
            key=lambda f: (len(f.inputs), f.operation),
        )
        candidates: list[Candidate] = []
        for width in widths:
            dummy = torch.rand(batch, int(width), dtype=torch.float32)
            for form in forms:
                port = self._single_tensor_port(form)
                if port is None:
                    continue
                self.search_stats["head_probed"] += 1
                port_name = str(port.get("name") or "input")
                candidate = self._probe(
                    form,
                    [dummy],
                    {port_name: f"dummy{width}"},
                    self._head_settings(form, int(width)),
                )
                if candidate is None:
                    continue
                if not any(
                    out.tensor.shape == (batch, out_size) and out.tensor.is_floating_point()
                    for out in candidate.result.outputs
                ):
                    continue
                candidate.width = int(width)
                candidates.append(candidate)
                self.search_stats["head_found"] += 1
                if len(candidates) >= int(self.config.get("search", {}).get("max_head_candidates", 32)):
                    break
            if len(candidates) >= int(self.config.get("search", {}).get("max_head_candidates", 32)):
                break
        self._heads = candidates
        return candidates

    # ------------------------------------------------------------------
    # Contract search: bridge operations
    # ------------------------------------------------------------------
    def _find_adapter(self, value: Value, width: int, out_size: int) -> Candidate | None:
        key = (tuple(value.tensor.shape), width)
        if key in self._adapters:
            return self._adapters[key]
        forms = sorted(
            self.registry.forward_forms,
            key=lambda f: (len(f.inputs), f.operation),
        )
        found: list[Candidate] = []
        for form in forms:
            port = self._single_tensor_port(form)
            if port is None:
                continue
            overrides: dict[str, Any] = {}
            if "in_features" in form.settings:
                overrides["in_features"] = int(value.tensor.shape[-1])
            if "out_features" in form.settings:
                overrides["out_features"] = int(width)
            if "out_channels" in form.settings:
                overrides["out_channels"] = int(width)
            self.search_stats["adapter_probed"] += 1
            port_name = str(port.get("name") or "input")
            candidate = self._probe(form, [value], {port_name: value.id}, overrides)
            if candidate is None:
                continue
            target_shape = tuple(value.tensor.shape[:-1]) + (int(width),)
            if any(out.tensor.shape == target_shape and out.tensor.is_floating_point() for out in candidate.result.outputs):
                found.append(candidate)
                self.search_stats["adapter_found"] += 1
                if len(found) >= int(self.config.get("search", {}).get("max_adapter_candidates", 16)):
                    break
        result = self.rng.choice(found) if found else None
        self._adapters[key] = result
        return result

    def _find_reducer(self, value: Value, width: int) -> Candidate | None:
        key = (tuple(value.tensor.shape), width)
        if key in self._reducers:
            return self._reducers[key]
        forms = sorted(
            self.registry.forward_forms,
            key=lambda f: (len(f.inputs), f.operation),
        )
        batch = int(value.tensor.shape[0])
        found: list[Candidate] = []
        for form in forms:
            port = self._single_tensor_port(form)
            if port is None:
                continue
            self.search_stats["reducer_probed"] += 1
            port_name = str(port.get("name") or "input")
            candidate = self._probe(form, [value], {port_name: value.id}, {"dim": 1})
            if candidate is None:
                continue
            if any(out.tensor.shape == (batch, int(width)) and out.tensor.is_floating_point() for out in candidate.result.outputs):
                found.append(candidate)
                self.search_stats["reducer_found"] += 1
                if len(found) >= int(self.config.get("search", {}).get("max_reducer_candidates", 16)):
                    break
        result = self.rng.choice(found) if found else None
        self._reducers[key] = result
        return result

    def _adapt_value(self, value: Value, width: int, out_size: int) -> Value | None:
        shape = tuple(value.tensor.shape)
        if len(shape) not in (2, 3):
            return None
        if len(shape) == 2 and shape[-1] == width:
            return value
        if len(shape) == 3 and shape[-1] == width:
            reducer = self._find_reducer(value, width)
            if reducer is None:
                return None
            _node, outputs = self._add_candidate(reducer)
            return outputs[0]
        if shape[-1] != width:
            adapter = self._find_adapter(value, width, out_size)
            if adapter is None:
                return None
            _node, outputs = self._add_candidate(adapter)
            value = outputs[0]
            shape = tuple(value.tensor.shape)
        if len(shape) == 3 and shape[-1] == width:
            reducer = self._find_reducer(value, width)
            if reducer is None:
                return None
            _node, outputs = self._add_candidate(reducer)
            return outputs[0]
        if len(shape) == 2 and shape[-1] == width:
            return value
        return None

    # ------------------------------------------------------------------
    # Random body
    # ------------------------------------------------------------------
    def _bind_port(self, port: dict[str, Any], pool: list[Value]) -> tuple[Any, Any, str] | None:
        kind = _kind(port)
        required = bool(port.get("required", True))
        if not required:
            return None
        if _is_sequence_kind(kind):
            candidates = [v for v in pool if isinstance(v.tensor, torch.Tensor)]
            if len(candidates) < 2:
                return None
            chosen = self.rng.sample(candidates, 2)
            return chosen, [v.id for v in chosen], "sequence"
        if _is_tensor_kind(kind) or kind == "tensor":
            candidates = [v for v in pool if isinstance(v.tensor, torch.Tensor)]
            if not candidates:
                return None
            chosen = self.rng.choice(candidates)
            return chosen, chosen.id, "tensor"
        if kind in {"int", "integer"}:
            return 1, 1, "literal"
        if kind in {"float", "number"}:
            return 1.0, 1.0, "literal"
        if kind in {"bool", "boolean"}:
            return False, False, "literal"
        if kind in {"str", "string"}:
            return "nearest", "nearest", "literal"
        if "none" in kind:
            return None, None, "literal"
        candidates = [v for v in pool if isinstance(v.tensor, torch.Tensor)]
        if candidates:
            chosen = self.rng.choice(candidates)
            return chosen, chosen.id, "tensor"
        return None

    def _attempt_form(self, form: FormSpec, pool: list[Value]) -> tuple[Node, list[Value]] | None:
        input_values: list[Value | Any] = []
        bindings: dict[str, Any] = {}
        for index, port in enumerate(form.inputs):
            port_name = str(port.get("name") or f"in{index}")
            bound = self._bind_port(port, pool)
            if bound is None:
                if bool(port.get("required", True)):
                    return None
                continue
            value, binding, _ = bound
            input_values.append(value)
            bindings[port_name] = binding
        try:
            return self._add_node(form, input_values, bindings)
        except ProbeError as exc:
            self.failures.append(
                Failure(
                    form_id=form.form_id,
                    operation=form.operation,
                    reason=str(exc),
                    context={"inputs": [v.id if isinstance(v, Value) else type(v).__name__ for v in input_values]},
                )
            )
            return None
        except Exception as exc:  # noqa: BLE001
            self.failures.append(
                Failure(
                    form_id=form.form_id,
                    operation=form.operation,
                    reason=f"{type(exc).__name__}: {exc}",
                    context={},
                )
            )
            return None

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------
    def build(self) -> BuildResult:
        started = time.monotonic()
        input_cfg = self.config.get("input", {})
        probe_cfg = self.config.get("probe", {})
        batch = int(probe_cfg.get("batch", 1))
        length = int(probe_cfg.get("length", 8))
        vocab = int(input_cfg.get("vocab", 257))
        out_size = int(self.config.get("output", {}).get("size", 11))

        input_tensor = torch.randint(0, vocab, (batch, length), dtype=torch.long)
        input_value = self._new_value(input_tensor, "input")
        input_id = input_value.id

        encoders = self._search_encoders(input_value)
        if not encoders:
            return BuildResult("failed", None, self.failures, dict(self.search_stats), "no encoder candidate")
        encoder = self.rng.choice(encoders)
        enc_node, enc_outputs = self._add_candidate(encoder)
        # Only the encoder may consume raw token IDs. The random body starts
        # from the encoded values, so no elementwise op turns the sequence
        # length into a fixed feature width.
        pool: list[Value] = list(enc_outputs)

        body_forms = list(self.registry.forward_forms)
        max_body = int(self.config.get("search", {}).get("max_body_ops", 4))
        added = 0
        attempts = 0
        while added < max_body and body_forms:
            form = self.rng.choice(body_forms)
            attempts += 1
            if attempts > max_body * 20:
                break
            built = self._attempt_form(form, pool)
            if built is None:
                continue
            _node, outputs = built
            added += 1
            pool.extend(outputs)

        heads = self._search_heads()
        if not heads:
            return BuildResult("failed", None, self.failures, dict(self.search_stats), "no head candidate")
        self.rng.shuffle(heads)
        float_values = [v for v in pool if v.tensor.is_floating_point()]
        self.rng.shuffle(float_values)
        for head in heads:
            width = int(head.width or 0)
            for value in float_values:
                adapted = self._adapt_value(value, width, out_size)
                if adapted is None:
                    continue
                port = self._single_tensor_port(head.form)
                if port is None:
                    continue
                port_name = str(port.get("name") or "input")
                try:
                    head_node, head_outputs = self._add_node(
                        head.form,
                        [adapted],
                        {port_name: adapted.id},
                        head.settings,
                    )
                except ProbeError:
                    continue
                output = head_outputs[0]
                if tuple(output.tensor.shape) != (batch, out_size):
                    continue
                graph = self._make_graph(input_id, output.id, input_tensor, out_size)
                elapsed = time.monotonic() - started
                meta = {
                    "seed": self.seed,
                    "encoder_op": encoder.form.operation,
                    "encoder_form": encoder.form.form_id,
                    "head_op": head.form.operation,
                    "head_form": head.form.form_id,
                    "head_width": width,
                    "body_ops_added": added,
                    "attempts": attempts,
                    "probe_seconds": round(self.probe_seconds, 4),
                    "build_seconds": round(elapsed, 4),
                    "failures": len(self.failures),
                    "contract": {
                        "input": "token_ids",
                        "vocab": vocab,
                        "pad": int(input_cfg.get("pad", 0)),
                        "output_size": out_size,
                    },
                    "search": dict(self.search_stats),
                }
                graph.meta.update(meta)
                return BuildResult("ok", graph, self.failures, meta)

        return BuildResult("failed", None, self.failures, dict(self.search_stats), "no compatible head/bridge")

    def _make_graph(self, input_id: str, output_id: str, input_tensor: torch.Tensor, out_size: int) -> Graph:
        needed_nodes: set[str] = set()
        needed_values: set[str] = {output_id}

        def visit_value(value_id: str) -> None:
            value = self.values.get(value_id)
            if value is None:
                return
            source = value.info.source
            if source.startswith("n"):
                visit_node(source)

        def visit_node(node_id: str) -> None:
            if node_id in needed_nodes:
                return
            needed_nodes.add(node_id)
            node = next((n for n in self.nodes if n.id == node_id), None)
            if node is None:
                return
            for binding in node.inputs.values():
                if isinstance(binding, str) and binding.startswith("v"):
                    needed_values.add(binding)
                    visit_value(binding)
                elif isinstance(binding, list):
                    for item in binding:
                        if isinstance(item, str) and item.startswith("v"):
                            needed_values.add(item)
                            visit_value(item)

        visit_value(output_id)
        kept_values = {
            vid: info
            for vid, info in ((v.id, v.info) for v in self.values.values())
            if vid in needed_values or vid == input_id
        }
        kept_nodes = [n for n in self.nodes if n.id in needed_nodes]
        meta = {
            "output_size": out_size,
            "input_dtype": dtype_name(input_tensor.dtype),
            "input_shape": shape_list(input_tensor.shape),
        }
        return Graph(
            input_id=input_id,
            output_id=output_id,
            values=kept_values,
            nodes=kept_nodes,
            seed=self.seed,
            meta=meta,
        )
