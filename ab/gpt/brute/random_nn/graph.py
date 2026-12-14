"""Graph data model for generated networks.

The graph is the source of truth. It is serializable to JSON and is rendered
into a plain ``nn.Module`` by ``render.py``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from typing import Any


@dataclasses.dataclass
class ValueInfo:
    id: str
    kind: str
    dtype: str
    shape: list[int | None]
    path: list[Any] | None = None
    source: str = ""

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Node:
    id: str
    op: str
    form_id: str
    kind: str
    ctor_settings: dict[str, Any]
    call_settings: dict[str, Any]
    inputs: dict[str, Any]
    outputs: list[str]
    output_count: int = 1

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass
class Graph:
    input_id: str
    output_id: str
    values: dict[str, ValueInfo]
    nodes: list[Node]
    seed: int
    meta: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "nngpt.random_nn/1",
            "input_id": self.input_id,
            "output_id": self.output_id,
            "seed": self.seed,
            "meta": self.meta,
            "values": {k: v.to_dict() for k, v in self.values.items()},
            "nodes": [n.to_dict() for n in self.nodes],
        }

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()


def dtype_name(dtype: Any) -> str:
    return str(dtype).replace("torch.", "")


def shape_list(shape: Any) -> list[int | None]:
    return [None if isinstance(d, str) else int(d) for d in shape]
