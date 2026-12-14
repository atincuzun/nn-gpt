"""Static redundancy findings for a generated graph.

These are recorded, not removed: the generator's contract is to produce a
verified chain, and a redundant but valid chain is still a data point about the
search. Conservative rules only, so a finding is safe to treat as noise in the
architecture rather than a false positive.

Rules:
  * identity      - an operation that cannot change the value (nn.Identity,
                    Tensor.clone, Tensor.contiguous);
  * dropout_zero  - dropout with p == 0;
  * idempotent_repeat - the same idempotent operation applied twice in a row
                    with identical settings (relu twice, clamp twice, ...);
  * affine_pair   - two parameterised affine projections in a row with no
                    nonlinearity between them, which collapse to one affine map.
"""

from __future__ import annotations

from typing import Any

IDENTITY_OPS = {"torch.nn.Identity"}
IDENTITY_TENSOR_OPS = {"torch.Tensor.clone", "torch.Tensor.contiguous"}

DROP0_OPS = {
    "torch.nn.Dropout",
    "torch.nn.Dropout1d",
    "torch.nn.Dropout2d",
    "torch.nn.Dropout3d",
    "torch.nn.AlphaDropout",
    "torch.nn.FeatureAlphaDropout",
    "torch.nn.functional.dropout",
    "torch.nn.functional.dropout1d",
    "torch.nn.functional.dropout2d",
    "torch.nn.functional.dropout3d",
    "torch.nn.functional.alpha_dropout",
    "torch.nn.functional.feature_alpha_dropout",
}

IDEMPOTENT_OPS = {
    "torch.nn.ReLU",
    "torch.nn.ReLU6",
    "torch.nn.Hardtanh",
    "torch.nn.Hardshrink",
    "torch.nn.functional.relu",
    "torch.nn.functional.relu6",
    "torch.nn.functional.hardtanh",
    "torch.nn.functional.hardshrink",
    "torch.ReLU",
    "torch.relu",
    "torch.relu6",
    "torch.hardtanh",
    "torch.hardshrink",
    "torch.clamp",
    "torch.clip",
    "torch.abs",
    "torch.sign",
    "torch.sgn",
    "torch.floor",
    "torch.ceil",
    "torch.round",
    "torch.trunc",
    "torch.Tensor.clamp",
    "torch.Tensor.clip",
    "torch.Tensor.abs",
    "torch.Tensor.sign",
    "torch.Tensor.floor",
    "torch.Tensor.ceil",
    "torch.Tensor.round",
    "torch.Tensor.trunc",
}

AFFINE_OPS = {"torch.nn.Linear", "torch.nn.LazyLinear"}


def _op(node: Any) -> str:
    return node["op"] if isinstance(node, dict) else node.form.op_id


def _node_id(node: Any) -> str:
    return node["id"] if isinstance(node, dict) else node.id


def _ctor(node: Any) -> dict:
    return node["form"].get("ctor", {}) if isinstance(node, dict) else node.form.ctor


def _call(node: Any) -> dict:
    return node["form"].get("call", {}) if isinstance(node, dict) else node.form.call


def _settings(node: Any) -> str:
    return repr({**_ctor(node), **_call(node)})


def _dropout_is_zero(node: Any) -> bool:
    if _op(node) not in DROP0_OPS:
        return False
    settings = {**_ctor(node), **_call(node)}
    value = settings.get("p", 0.5)
    return isinstance(value, (int, float)) and float(value) == 0.0


def find(nodes: list[Any]) -> list[dict[str, Any]]:
    """Return the redundancies found in ``nodes`` (ordered chain).

    Accepts both ``Node`` objects and the dictionaries stored in ``graph.json``.
    """
    findings: list[dict[str, Any]] = []
    for index, node in enumerate(nodes):
        op_id = _op(node)
        node_id = _node_id(node)
        if op_id in IDENTITY_OPS or op_id in IDENTITY_TENSOR_OPS:
            findings.append(
                {"kind": "identity", "node": node_id, "op": op_id, "detail": "cannot change the value"}
            )
        if _dropout_is_zero(node):
            findings.append(
                {"kind": "dropout_zero", "node": node_id, "op": op_id, "detail": "dropout with p=0"}
            )
        if index == 0:
            continue
        previous = nodes[index - 1]
        if (
            op_id in IDEMPOTENT_OPS
            and _op(previous) == op_id
            and _settings(previous) == _settings(node)
        ):
            findings.append(
                {
                    "kind": "idempotent_repeat",
                    "node": node_id,
                    "previous": _node_id(previous),
                    "op": op_id,
                    "detail": "same idempotent operation applied twice",
                }
            )
        if _op(previous) in AFFINE_OPS and op_id in AFFINE_OPS:
            findings.append(
                {
                    "kind": "affine_pair",
                    "node": node_id,
                    "previous": _node_id(previous),
                    "op": op_id,
                    "detail": "two affine projections without a nonlinearity between them",
                }
            )
    return findings
