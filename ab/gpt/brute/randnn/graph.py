"""The architecture graph produced by the generator.

A graph is a verified chain of operations from token ids to class scores. Every
node records the form that was probed, the output shapes observed on both probe
inputs, and which settings track the class count, so the renderer can rebuild
the same network for any output size.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

from .settings import Form

SCHEMA = "nngpt.randnn/1"


@dataclass(frozen=True)
class Node:
    id: str
    form: Form
    kind: str
    out_shapes: tuple[tuple[int, ...], ...]
    n_params: int
    static_aux: bool
    aux_params: int = 0
    aux_static: tuple[bool, ...] = ()
    aux_shapes: tuple[tuple[int, ...], ...] = ()
    width_params: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "op": self.form.op_id,
            "kind": self.kind,
            "form": self.form.to_dict(),
            "out_shapes": [list(shape) for shape in self.out_shapes],
            "n_params": self.n_params,
            "aux_params": self.aux_params,
            "static_aux": self.static_aux,
            "aux_static": list(self.aux_static),
            "aux_shapes": [list(shape) for shape in self.aux_shapes],
            "width_params": list(self.width_params),
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Node":
        return Node(
            id=data["id"],
            form=Form.from_dict(data["form"]),
            kind=data["kind"],
            out_shapes=tuple(tuple(shape) for shape in data.get("out_shapes", [])),
            n_params=int(data.get("n_params", 0)),
            aux_params=int(data.get("aux_params", 0)),
            static_aux=bool(data.get("static_aux", True)),
            aux_static=tuple(bool(flag) for flag in data.get("aux_static", [])),
            aux_shapes=tuple(tuple(shape) for shape in data.get("aux_shapes", [])),
            width_params=tuple(data.get("width_params", [])),
        )


@dataclass
class Graph:
    nodes: list[Node]
    input: dict[str, Any]
    output_size: int
    seed: int
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA,
            "seed": self.seed,
            "input": self.input,
            "output_size": self.output_size,
            "meta": self.meta,
            "nodes": [node.to_dict() for node in self.nodes],
            "output": self.nodes[-1].id if self.nodes else None,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "Graph":
        return Graph(
            nodes=[Node.from_dict(item) for item in data["nodes"]],
            input=data["input"],
            output_size=int(data["output_size"]),
            seed=int(data.get("seed", 0)),
            meta=data.get("meta", {}),
        )

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()

    def architecture_dict(self) -> dict[str, Any]:
        """Structural identity of the network, excluding seed and run metadata."""
        return {
            "schema": SCHEMA,
            "input": self.input,
            "output_size": self.output_size,
            "nodes": [node.to_dict() for node in self.nodes],
        }

    def architecture_canonical_json(self) -> str:
        return json.dumps(self.architecture_dict(), sort_keys=True, separators=(",", ":"))

    def architecture_hash(self) -> str:
        return hashlib.sha256(self.architecture_canonical_json().encode()).hexdigest()

    @property
    def total_params(self) -> int:
        return sum(node.n_params + node.aux_params for node in self.nodes)
