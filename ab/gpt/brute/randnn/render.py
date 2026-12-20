"""Emit a self-contained ``Net`` class from a verified graph.

The rendered module follows the nn-dataset contract: ``Net(in_shape,
out_shape, prm, device)``, ``forward``, ``train_setup``, ``learn`` and a
module-level ``supported_hyperparameters``. Arguments are emitted from the same
plan the probe executed, so the rendered network is the network that was
verified.

Synthesized float tensors whose shape does not depend on the input length
become trainable parameters, matching how the probe treated them. Everything
else is created inside ``forward`` from the live shape of the value it
accompanies. Settings shown to track the class count are rendered as
``self.out_size``, so one graph trains for any number of classes.
"""

from __future__ import annotations

from typing import Any

from .graph import Graph, Node
from .opscan import OpSpec
from .plan import ArgRef, plan_args, plan_ctor
from .settings import AuxSpec, render_shape

DTYPE_LITERALS = {
    "float32": "torch.float32",
    "float64": "torch.float64",
    "int64": "torch.int64",
    "bool": "torch.bool",
}


def _literal(value: Any) -> str:
    if isinstance(value, str):
        if value in DTYPE_LITERALS:
            return DTYPE_LITERALS[value]
        return repr(value)
    if isinstance(value, (tuple, list)):
        inner = ", ".join(_literal(item) for item in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    return repr(value)


def _callable_expression(op_id: str, kind: str) -> str:
    if kind == "functional":
        return "F." + op_id.rsplit(".", 1)[-1]
    return op_id


def _tensor_creation(spec: AuxSpec, shape: str, device: str | None, high: str | None) -> str:
    dtype = DTYPE_LITERALS.get(spec.dtype, "torch.float32")
    device_arg = f", device={device}" if device else ""
    if spec.init == "randint":
        bound = high or "8"
        return f"torch.randint(0, max(int({bound}), 1), {shape}, dtype={dtype}{device_arg})"
    if spec.init == "bool_rand":
        return f"(torch.rand({shape}{device_arg}) > 0.5)"
    if spec.init == "ones":
        return f"torch.ones({shape}, dtype={dtype}{device_arg})"
    if spec.init == "zeros":
        return f"torch.zeros({shape}, dtype={dtype}{device_arg})"
    return f"torch.randn({shape}, dtype={dtype}{device_arg})"


class _Emitter:
    def __init__(self, graph: Graph, specs: dict[str, OpSpec]) -> None:
        self.graph = graph
        self.specs = specs
        self.init_lines: list[str] = []
        self.forward_lines: list[str] = []
        self.static_flags: dict[tuple[int, str], bool] = {}
        self.aux_shapes: dict[tuple[int, str], tuple[int, ...]] = {}

    def _is_static(self, index: int, aux: AuxSpec) -> bool:
        return self.static_flags.get((index, aux.param), False)

    def _prepare(self, index: int, node: Node) -> None:
        for position, aux in enumerate(node.form.aux):
            static = (
                position < len(node.aux_static)
                and node.aux_static[position]
                and aux.dtype == "float32"
            )
            self.static_flags[(index, aux.param)] = static
            shape = node.aux_shapes[position] if position < len(node.aux_shapes) else ()
            self.aux_shapes[(index, aux.param)] = tuple(shape)
            if not static:
                continue
            literal_shape = "(" + ", ".join(str(int(dim)) for dim in shape) + ",)"
            creation = _tensor_creation(aux, literal_shape, None, None)
            self.init_lines.append(f"        self.aux{index}_{aux.param} = nn.Parameter({creation})")

    def _aux_expression(self, index: int, aux: AuxSpec, prev: str) -> str:
        if self._is_static(index, aux):
            return f"self.aux{index}_{aux.param}"
        shape = render_shape(aux.shape, prev)
        return _tensor_creation(aux, shape, f"{prev}.device", f"{prev}.shape[-1]")

    def _argument(self, index: int, node: Node, ref: ArgRef, prev: str) -> str:
        if ref.kind == "value":
            return prev
        if ref.kind == "setting":
            if ref.name in node.width_params:
                return "self.out_size"
            return _literal(node.form.call[ref.name])
        aux = ref.aux
        expression = self._aux_expression(index, aux, prev)
        if ref.kind == "hx":
            if "lstm" in node.form.op_id.lower():
                return f"({expression}, {expression}.clone())"
            return expression
        if ref.kind == "seq":
            return f"[{prev}, {expression}]"
        return expression

    def _pre_line(self, index: int, node: Node, prev: str) -> tuple[str, str]:
        """Emit the rewrite plan for one node and return (new var, code)."""
        lines: list[str] = []
        current = prev
        for step, (op, args) in enumerate(node.form.pre):
            target = f"p{index}_{step}"
            rendered = ", ".join(str(int(arg)) for arg in args)
            lines.append(f"        {target} = {current}.{op}({rendered})")
            current = target
        return current, "\n".join(lines)

    def emit(self) -> str:
        for index, node in enumerate(self.graph.nodes):
            spec = self.specs[node.form.op_id]
            self._prepare(index, node)
            prev = "x" if index == 0 else f"v{index}"
            out = f"v{index + 1}"
            adapted, pre_code = self._pre_line(index, node, prev)
            if pre_code:
                self.forward_lines.append(pre_code)
                prev = adapted
            plan = plan_args(spec, node.form)
            positional = [self._argument(index, node, ref, prev) for ref in plan.positional]
            keywords = [f"{name}={self._argument(index, node, ref, prev)}" for name, ref in plan.kwargs]
            arguments = ", ".join(positional + keywords)

            if spec.kind == "module":
                for name, nested in node.form.nested.items():
                    nested_args = ", ".join(f"{key}={_literal(value)}" for key, value in nested["ctor"].items())
                    self.init_lines.append(f"        self.nested{index}_{name} = {nested['op']}({nested_args})")
                ctor_arguments = []
                for name, ref in plan_ctor(spec, node.form).items():
                    if ref.kind == "setting":
                        value = "self.out_size" if name in node.width_params else _literal(node.form.ctor[name])
                        ctor_arguments.append(f"{name}={value}")
                    else:
                        ctor_arguments.append(f"{name}={self._aux_expression(index, ref.aux, prev)}")
                for name in node.form.nested:
                    ctor_arguments.append(f"{name}=self.nested{index}_{name}")
                self.init_lines.append(f"        self.m{index} = {spec.op_id}({', '.join(ctor_arguments)})")
                call = f"self.m{index}({arguments})"
            elif spec.kind == "method":
                call = f"{prev}.{node.form.op_id.rsplit('.', 1)[-1]}({arguments})"
            else:
                call = f"{_callable_expression(node.form.op_id, spec.kind)}({arguments})"

            if node.form.out_index is None:
                self.forward_lines.append(f"        {out} = {call}")
            else:
                self.forward_lines.append(f"        {out} = ({call})[{node.form.out_index}]")

        return _assemble(self.graph, self.init_lines, self.forward_lines, f"v{len(self.graph.nodes)}")


def _assemble(graph: Graph, init_lines: list[str], forward_lines: list[str], last: str) -> str:
    prepare = "        x = x.long()\n" if graph.input.get("kind") == "token_ids" else ""
    canonical = graph.canonical_json()
    graph_hash = graph.hash()
    architecture_hash = graph.architecture_hash()
    init = "\n".join(init_lines)
    forward = "\n".join(forward_lines)
    return f'''"""Generated by ab.gpt.brute.randnn.

The graph JSON is embedded for provenance; PyTorch builds its own runtime graph
during forward and backward.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

NET_ID = "{graph_hash}"
GRAPH_SHA256 = "{graph_hash}"
ARCHITECTURE_SHA256 = "{architecture_hash}"
GRAPH_JSON = {canonical!r}


def supported_hyperparameters():
    return {{"lr", "momentum"}}


class Net(nn.Module):
    NET_ID = NET_ID
    GRAPH_SHA256 = GRAPH_SHA256
    ARCHITECTURE_SHA256 = ARCHITECTURE_SHA256

    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        # Global RNG untouched on purpose; seed the caller (torch.manual_seed({graph.seed})) to reproduce this init.
        self.device = device
        self.loss_fn = nn.CrossEntropyLoss()
        self.out_size = int(out_shape[0]) if hasattr(out_shape, "__len__") else int(out_shape)
{init}

    def forward(self, x):
{prepare}{forward}
        return {last}

    def train_setup(self, prm):
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=float(prm.get("lr", 0.01)),
            momentum=float(prm.get("momentum", 0.9)),
        )
        self.loss_fn = nn.CrossEntropyLoss()

    def learn(self, train_data):
        self.train()
        total_loss = 0.0
        total_count = 0
        for batch in train_data:
            x = batch[0].to(self.device)
            y = batch[1].to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self(x)
            loss = self.loss_fn(logits, y)
            loss.backward()
            self.optimizer.step()
            batch_size = int(x.shape[0])
            total_loss += float(loss.detach().item()) * batch_size
            total_count += batch_size
        return 0.0, total_loss / max(total_count, 1)
'''


def render_net(graph: Graph, specs: dict[str, OpSpec]) -> str:
    return _Emitter(graph, specs).emit()
