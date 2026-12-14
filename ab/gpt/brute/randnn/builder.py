"""Assemble a verified random network from the extracted operation space.

The builder works in four stages, and every stage is a search over the full
operation set:

1. encoder: an operation chain that turns token ids into a float activation
   whose feature width does not depend on the input length;
2. capacity: an operation that gives the network trainable parameters;
3. body: random verified operations, each connection checked against PyTorch;
4. head: an operation chain whose output is ``[batch, classes]`` for every
   probe input.

A rejected form is recorded and another is sampled. Nothing is banned globally,
so an operation that fails in one context stays available in another. The
assembled chain is verified once more end to end, because per-node checks
cannot see interactions such as a frozen parameter or a sparse gradient.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field, replace
from typing import Any

import torch
import torch.nn as nn

from . import probe as probe_mod
from .graph import Graph, Node
from .opscan import OpSpec
from .layouts import apply_pre_shape
from .redundancy import find as find_redundancies
from .settings import Context, Form, eval_shape, expr_is_static, form_key, sample_form

DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 0,
    "input": {"vocab": 257, "pad": 0, "dtype": "int64"},
    "output": {"size": 11},
    "contract": {"widths": [8, 16, 32, 64, 128]},
    "ops": {"include": [], "exclude": [], "required": []},
    "search": {
        "depth": 3,
        "required_op_attempts": 24,
        "per_op_attempts": 4,
        "encoder_attempts": 5600,
        "encoder_per_op_attempts": 8,
        "max_encoder_depth": 3,
        "capacity_attempts": 5600,
        "min_trainable_params": 512,
        "body_attempts": 400,
        "head_attempts": 12000,
        "head_branches": 12,
        "max_head_depth": 4,
        "max_build_retries": 3,
        "probe_timeout": 5.0,
    },
    "probe": {
        "batch": 2,
        "length": 8,
        "batch_alt": 3,
        "length_alt": 5,
        "batch_long": 4,
        "length_long": 37,
        "batch_xl": 2,
        "length_xl": 512,
    },
}


@dataclass
class BuildResult:
    status: str
    graph: Graph | None
    reason: str = ""
    failures: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


class Builder:
    def __init__(
        self,
        config: dict[str, Any],
        specs: dict[str, OpSpec],
        objects: dict[str, Any],
        seed: int,
        cache: probe_mod.ProbeCache | None = None,
        excluded_ops: set[str] | None = None,
        excluded_forms: set[str] | None = None,
    ) -> None:
        self.config = {**DEFAULT_CONFIG, **config}
        self.specs = specs
        self.objects = objects
        self.seed = seed
        self.rng = random.Random(seed)
        self.cache = cache
        self.failures = probe_mod.FailureLog()
        ops_config = self.config.get("ops", {}) or {}
        excluded = set(excluded_ops or set()) | set(ops_config.get("exclude", []) or [])
        included = set(ops_config.get("include", []) or [])
        self.required_ops = list(ops_config.get("required", []) or [])
        self.op_ids = sorted(
            op_id for op_id in specs
            if op_id not in excluded and (not included or op_id in included)
        )
        self.attempts = 0
        self.nodes: list[Node] = []
        self.modules: list[nn.Module | None] = []
        self.values: list[torch.Tensor] = []
        self.excluded_forms = excluded_forms or set()
        self.marker_path: Any = None
        self._probe_inputs: list[torch.Tensor] = []
        self._stage_deadline = 0
        self._budget_log: list[dict[str, Any]] = []

    @property
    def output_size(self) -> int:
        return int(self.config["output"]["size"])

    @property
    def widths(self) -> tuple[int, ...]:
        return tuple(int(width) for width in self.config["contract"]["widths"])

    @property
    def search(self) -> dict[str, Any]:
        return self.config["search"]

    @property
    def depth(self) -> int:
        return int(self.search.get("depth", self.search.get("max_body_ops", 3)))

    def _input_tensors(self) -> list[torch.Tensor]:
        """Probe inputs for the configured contract.

        ``token_ids`` hands raw ids to the network, so the network must encode
        them. ``features`` hands the already encoded float features that the
        dataset produces, so the network starts from a float tensor and no
        encoder is required.
        """
        spec = self.config["input"]
        kind = spec.get("kind", "token_ids")
        probe_cfg = self.config["probe"]
        batches = [
            int(probe_cfg["batch"]),
            int(probe_cfg["batch_alt"]),
            int(probe_cfg["batch_long"]),
            int(probe_cfg["batch_xl"]),
        ]
        generator = torch.Generator().manual_seed(self.seed)
        if kind == "token_ids":
            vocab = int(spec["vocab"])
            lengths = [
                int(probe_cfg["length"]),
                int(probe_cfg["length_alt"]),
                int(probe_cfg["length_long"]),
                int(probe_cfg["length_xl"]),
            ]
            return [
                torch.randint(0, vocab, (batch, length), generator=generator, dtype=torch.int64)
                for batch, length in zip(batches, lengths)
            ]
        if kind == "features":
            shape = tuple(int(dim) for dim in spec.get("shape", []))
            dtype = {"float32": torch.float32, "float64": torch.float64}.get(spec.get("dtype", "float32"), torch.float32)
            return [
                torch.randn((batch,) + shape, generator=generator, dtype=dtype)
                for batch in batches
            ]
        raise ValueError(f"unknown input kind {kind}")

    def _context(self) -> Context:
        if not self.values or self.values[0].dim() == 0:
            raise ValueError("no_usable_upstream_value")
        return Context(
            up_shape=tuple(int(dim) for dim in self.values[0].shape),
            up_dtype=str(self.values[0].dtype).replace("torch.", ""),
            varying_dims=self._varying(),
            widths=self.widths,
            classes=self.output_size,
            vocab=int(self.config["input"].get("vocab", 0)),
        )

    def _varying(self) -> frozenset[int]:
        return probe_mod._varying_dims(self.values)

    def _snapshot(self) -> tuple[list[Node], list[nn.Module | None], list[torch.Tensor]]:
        return (list(self.nodes), list(self.modules), list(self.values))

    def _restore(self, snapshot: tuple[list[Node], list[nn.Module | None], list[torch.Tensor]]) -> None:
        self.nodes, self.modules, self.values = list(snapshot[0]), list(snapshot[1]), list(snapshot[2])

    def _budget_left(self) -> bool:
        """Budget of the stage that is currently running, never an unused surplus."""
        return self.attempts < self._stage_deadline

    def _begin_stage(self, name: str, budget: int) -> dict[str, Any]:
        entry: dict[str, Any] = {"stage": name, "plan": int(budget), "start": self.attempts}
        self._budget_log.append(entry)
        self._stage_deadline = self.attempts + int(budget)
        return entry

    def _end_stage(self, entry: dict[str, Any]) -> None:
        entry["used"] = self.attempts - entry["start"]

    def _execute(self, node: Node, module: nn.Module | None, value: torch.Tensor) -> torch.Tensor:
        spec = self.specs[node.form.op_id]
        obj = self.objects[node.form.op_id]
        generator = torch.Generator().manual_seed(probe_mod._stable_seed(node.id, node.form.op_id))
        with torch.no_grad():
            result = probe_mod.call_form(spec, obj, node.form, value, module, generator, self._varying())
        tensor, _ = probe_mod._select_tensor(result, node.form.out_index)
        if tensor is None:
            raise ValueError("no_tensor_output")
        if tensor.dim() == 0 or int(tensor.shape[0]) != int(value.shape[0]):
            raise ValueError("prefix_shape_mismatch")
        return tensor

    def _try_extend(
        self,
        spec: OpSpec,
        form: Form,
        require_float: bool,
        require_input_grad: bool,
        require_grad: bool | None = None,
    ) -> bool:
        """Verify one form against the current prefix and adopt it if it holds."""
        if require_grad is None:
            require_grad = require_float
        if self.marker_path is not None:
            self.marker_path.write_text(json.dumps({"op": spec.op_id, "form": form.to_dict()}))

        if self.cache is not None:
            key = probe_mod.ProbeCache.key(spec, form, self.values)
            outcome = self.cache.get(key)
            if outcome is None:
                outcome = probe_mod.probe_form(
                    spec,
                    self.objects[spec.op_id],
                    form,
                    self.values,
                    timeout=float(self.search["probe_timeout"]),
                    require_grad=require_grad,
                    require_float=require_float,
                    require_input_grad=require_input_grad,
                )
                self.cache.put(key, outcome)
        else:
            outcome = probe_mod.probe_form(
                spec,
                self.objects[spec.op_id],
                form,
                self.values,
                timeout=float(self.search["probe_timeout"]),
                require_grad=require_grad,
                require_float=require_float,
                require_input_grad=require_input_grad,
            )

        self.attempts += 1
        if not outcome.ok:
            self.failures.add(spec.op_id, outcome.reason, {"up_shape": list(self.values[0].shape)})
            return False

        resolved = replace(form, out_index=outcome.out_index)
        adapted_shape = apply_pre_shape(tuple(self.values[0].shape), resolved.pre)
        varying = probe_mod._varying_dims([probe_mod.apply_pre(value, resolved.pre) for value in self.values])
        node = Node(
            id=f"n{len(self.nodes)}",
            form=resolved,
            kind=spec.kind,
            out_shapes=outcome.shapes,
            n_params=outcome.n_params,
            aux_params=outcome.aux_params,
            static_aux=outcome.static_aux,
            aux_static=tuple(expr_is_static(aux.shape, varying) for aux in resolved.aux),
            aux_shapes=tuple(eval_shape(aux.shape, adapted_shape) or () for aux in resolved.aux),
        )

        module: nn.Module | None = None
        if spec.kind == "module":
            generator = torch.Generator().manual_seed(probe_mod._stable_seed(spec.op_id, node.id))
            module = probe_mod.build_module(
                spec,
                self.objects[spec.op_id],
                resolved,
                adapted_shape,
                generator,
                varying,
            )
            module.eval()

        try:
            new_values = [self._execute(node, module, value) for value in self.values]
        except Exception as exc:  # noqa: BLE001 - the prefix must stay executable
            self.failures.add(
                spec.op_id,
                f"prefix_execution:{type(exc).__name__}: {exc}"[:160],
                {"up_shape": list(self.values[0].shape)},
            )
            return False

        executed = tuple(tuple(int(dim) for dim in value.shape) for value in new_values)
        recorded = tuple(tuple(int(dim) for dim in shape) for shape in outcome.shapes)
        if executed != recorded:
            self.failures.add(
                spec.op_id,
                f"probe_execution_mismatch:{recorded}!={executed}",
                {"up_shape": list(self.values[0].shape)},
            )
            return False

        self.nodes.append(node)
        self.modules.append(module)
        self.values = new_values
        return True

    def _feature_stable(self) -> bool:
        """True when the feature width does not depend on the input length."""
        if len(self.values) < 2:
            return True
        return len({int(value.shape[-1]) for value in self.values}) == 1

    def _attempt(
        self,
        spec: OpSpec,
        require_float: bool,
        require_input_grad: bool,
        require_grad: bool | None = None,
    ) -> bool:
        """Sample one form, extend, and revert if the feature width became unstable."""
        snapshot = self._snapshot()
        try:
            form = sample_form(spec, self._context(), self.rng)
        except ValueError:
            self._restore(snapshot)
            return False
        if self.excluded_forms and form_key(spec.op_id, form) in self.excluded_forms:
            self.failures.add(spec.op_id, "excluded_crashing_form", {"up_shape": list(self.values[0].shape)})
            self._restore(snapshot)
            return False
        if not self._try_extend(
            spec,
            form,
            require_float=require_float,
            require_input_grad=require_input_grad,
            require_grad=require_grad,
        ):
            return False
        if not self._feature_stable():
            self.failures.add(spec.op_id, "feature_width_unstable", {"up_shape": list(self.values[0].shape)})
            self._restore(snapshot)
            return False
        return True

    def _sample_sweep(self, budget: int, per_op: int | None = None) -> list[OpSpec]:
        attempts_per_op = max(int(per_op if per_op is not None else self.search["per_op_attempts"]), 1)
        order = self.op_ids[:]
        self.rng.shuffle(order)
        return [self.specs[op_id] for op_id in order[: max(budget // attempts_per_op, 1)]]

    def _extend_once(self, budget: int, require_float: bool, require_input_grad: bool) -> bool:
        """Add one verified operation to the prefix, or return False."""
        attempts_per_op = max(int(self.search["per_op_attempts"]), 1)
        used = 0
        for spec in self._sample_sweep(budget):
            for _ in range(attempts_per_op):
                if used >= budget:
                    return False
                used += 1
                if self._attempt(spec, require_float=require_float, require_input_grad=require_input_grad):
                    return True
        return False

    def _place_required(self, op_id: str) -> bool:
        """Place one operation the configuration demands, verified like any other.

        Required operations are tried at the earliest point where they verify:
        an embedding-style operation can therefore serve as the encoder, while a
        projection lands in the body.
        """
        spec = self.specs.get(op_id)
        if spec is None or op_id not in self.op_ids:
            return False
        # Gradient can only be demanded from a float upstream value, so an
        # operation placed directly on token ids is verified like an encoder.
        require_input_grad = all(value.dtype.is_floating_point for value in self.values)
        for _ in range(max(int(self.search.get("required_op_attempts", 24)), 1)):
            if self._attempt(spec, require_float=True, require_input_grad=require_input_grad):
                return True
        return False

    def _try_terminal(
        self,
        budget: int,
        goal: Any,
        require_float: bool,
        require_input_grad: bool,
        require_grad: bool | None = None,
    ) -> bool:
        """Try single operations from the current value, reverting the ones that miss the goal."""
        attempts_per_op = max(int(self.search["per_op_attempts"]), 1)
        used = 0
        for spec in self._sample_sweep(budget):
            for _ in range(attempts_per_op):
                if used >= budget or not self._budget_left():
                    return False
                used += 1
                snapshot = self._snapshot()
                if self._attempt(spec, require_float=require_float, require_input_grad=require_input_grad, require_grad=require_grad):
                    if goal():
                        return True
                self._restore(snapshot)
        return False

    def _search_goal(
        self,
        budget: int,
        depth: int,
        goal: Any,
        require_float: bool = True,
        require_input_grad: bool = True,
        require_grad: bool | None = None,
        per_op: int | None = None,
    ) -> bool:
        """Bounded depth-first search for an operation chain that satisfies ``goal``.

        Half of the budget goes to single operations that could satisfy the goal
        directly; the rest explores a limited number of longer chains, reverting
        any branch that does not lead to the goal.
        """
        if goal():
            return True
        terminal_budget = max(budget // 2, 100)
        if self._try_terminal(terminal_budget, goal, require_float, require_input_grad, require_grad):
            return True
        if depth <= 1:
            return False

        branches = max(int(self.search.get("head_branches", 12)), 1)
        explore_budget = max(budget - terminal_budget, 0)
        branch_budget = max(explore_budget // branches, 60)
        attempts_per_op = max(int(per_op if per_op is not None else self.search["per_op_attempts"]), 1)
        used = 0
        tried = 0
        for spec in self._sample_sweep(explore_budget, attempts_per_op):
            for _ in range(attempts_per_op):
                if used >= explore_budget or tried >= branches or not self._budget_left():
                    return False
                used += 1
                snapshot = self._snapshot()
                if self._attempt(spec, require_float=require_float, require_input_grad=require_input_grad, require_grad=require_grad):
                    tried += 1
                    if self._search_goal(branch_budget, depth - 1, goal, require_float, require_input_grad, require_grad):
                        return True
                self._restore(snapshot)
        return False

    def _verify_end_to_end(self) -> tuple[bool, str]:
        """Run the whole prefix with autograd and confirm it can train.

        Per-node checks cannot see interactions such as a frozen parameter or a
        sparse gradient meeting an operation that needs a dense one, so the
        assembled chain is verified once before it is accepted.
        """
        if not self.nodes:
            return False, "empty_graph"
        for module in self.modules:
            if module is not None:
                module.zero_grad(set_to_none=True)
                module.train()
        values = [value.clone() for value in self._probe_inputs]
        varying = probe_mod._varying_dims(values)
        try:
            with torch.enable_grad():
                for node, module in zip(self.nodes, self.modules):
                    spec = self.specs[node.form.op_id]
                    obj = self.objects[node.form.op_id]
                    generator = torch.Generator().manual_seed(probe_mod._stable_seed(node.id, node.form.op_id))
                    produced: list[torch.Tensor] = []
                    for value in values:
                        result = probe_mod.call_form(spec, obj, node.form, value, module, generator, varying)
                        tensor, _ = probe_mod._select_tensor(result, node.form.out_index)
                        if tensor is None:
                            return False, "no_tensor_output"
                        produced.append(tensor)
                    values = produced
                output = values[0]
                if not output.requires_grad:
                    return False, "output_requires_no_grad"
                output.float().sum().backward()
                trainable = [
                    param
                    for module in self.modules
                    if module is not None
                    for param in module.parameters()
                    if param.requires_grad
                ]
                if trainable:
                    torch.optim.SGD(trainable, lr=0.01, momentum=0.9).step()
        except Exception as exc:  # noqa: BLE001 - any failure disqualifies the chain
            return False, f"end_to_end:{type(exc).__name__}: {exc}"[:160]

        grads = [
            param.grad
            for module in self.modules
            if module is not None
            for param in module.parameters()
            if param.grad is not None
        ]
        has_static_aux = any(
            aux.dtype == "float32" and static
            for node in self.nodes
            for aux, static in zip(node.form.aux, node.aux_static)
        )
        if not grads and not has_static_aux:
            return False, "no_trainable_gradients"
        for grad in grads:
            dense = grad.to_dense() if grad.is_sparse else grad
            if not torch.isfinite(dense).all():
                return False, "non_finite_gradients"
        return True, ""

    def _values_are_float(self) -> bool:
        return all(value.dtype.is_floating_point for value in self.values)

    def _encoder_goal(self) -> bool:
        return self._values_are_float() and self._feature_stable()

    def _trainable_params(self) -> int:
        return sum(node.n_params + node.aux_params for node in self.nodes)

    def _head_goal(self) -> bool:
        target = self.output_size
        shapes_match = all(
            len(value.shape) == 2
            and int(value.shape[0]) == int(probe_input.shape[0])
            and int(value.shape[1]) == target
            for value, probe_input in zip(self.values, self._probe_inputs)
        )
        return shapes_match and self._trainable_params() >= int(self.search.get("min_trainable_params", 1))

    def _values_before_last(self) -> list[torch.Tensor]:
        if len(self.nodes) < 2:
            return self._probe_inputs
        values = self._probe_inputs
        for node, module in zip(self.nodes[:-1], self.modules[:-1]):
            values = [self._execute(node, module, value) for value in values]
        return values

    def _detect_width_params(self, node: Node) -> tuple[str, ...]:
        """Find settings that track the class count, by re-probing with another width."""
        target = self.output_size
        alternative = target + 3
        candidates = [
            name
            for name, value in {**node.form.ctor, **node.form.call}.items()
            if isinstance(value, int) and not isinstance(value, bool) and value == target
        ]
        if not candidates:
            return ()
        ctor = dict(node.form.ctor)
        call = dict(node.form.call)
        for name in candidates:
            if name in ctor:
                ctor[name] = alternative
            if name in call:
                call[name] = alternative
        spec = self.specs[node.form.op_id]
        outcome = probe_mod.probe_form(
            spec,
            self.objects[spec.op_id],
            replace(node.form, ctor=ctor, call=call),
            self._values_before_last(),
            timeout=float(self.search["probe_timeout"]),
            require_grad=False,
            require_float=True,
        )
        if not outcome.ok:
            return ()
        if all(len(shape) == 2 and shape[1] == alternative for shape in outcome.shapes):
            return tuple(candidates)
        return ()

    def build(self) -> BuildResult:
        self._probe_inputs = self._input_tensors()
        retries = max(int(self.search.get("max_build_retries", 3)), 1)
        reasons: list[str] = []
        for _ in range(retries):
            result = self._build_once()
            if result.status == "ok":
                return result
            reasons.append(result.reason)
        last = self._failed(";".join(sorted(set(reasons))))
        last.meta["attempted_reasons"] = reasons
        return last

    def _build_once(self) -> BuildResult:
        self._budget_log = []
        self.nodes = []
        self.modules = []
        self.values = [value.clone() for value in self._probe_inputs]

        per_op = max(int(self.search["per_op_attempts"]), 1)
        encoder_per_op = max(int(self.search.get("encoder_per_op_attempts", per_op)), 1)
        encoder_attempts = max(int(self.search["encoder_attempts"]), len(self.op_ids) * encoder_per_op)
        capacity_attempts = max(int(self.search.get("capacity_attempts", 1200)), len(self.op_ids) * per_op)
        required_attempts = max(int(self.search.get("required_op_attempts", 24)), 1) * max(len(self.required_ops), 1)

        pending_required = list(self.required_ops)
        if pending_required:
            stage = self._begin_stage("required", required_attempts)
            for op_id in list(pending_required):
                if self._place_required(op_id):
                    pending_required.remove(op_id)
            self._end_stage(stage)

        stage = self._begin_stage("encoder", encoder_attempts)
        encoded = self._search_goal(
            encoder_attempts,
            int(self.search.get("max_encoder_depth", 3)),
            self._encoder_goal,
            require_float=False,
            require_input_grad=False,
            require_grad=False,
            per_op=encoder_per_op,
        )
        self._end_stage(stage)
        if not encoded:
            return self._failed("no_encoder")

        stage = self._begin_stage("capacity", capacity_attempts)
        self._search_goal(
            capacity_attempts,
            2,
            lambda: self._trainable_params() >= int(self.search.get("min_trainable_params", 1)),
            require_float=True,
            require_input_grad=False,
        )
        self._end_stage(stage)

        depth = self.depth
        stage = self._begin_stage("body", int(self.search["body_attempts"]) * depth)
        if len(pending_required) > depth:
            return self._failed(f"required_exceeds_depth:{len(pending_required)}>{depth}")
        for op_id in pending_required:
            if not self._place_required(op_id):
                return self._failed(f"required_op_unavailable:{op_id}")
        for _ in range(depth - len(pending_required)):
            if not self._extend_once(int(self.search["body_attempts"]), require_float=True, require_input_grad=True):
                return self._failed(f"no_body:{len(self.nodes)}")
        self._end_stage(stage)

        stage = self._begin_stage("head", int(self.search["head_attempts"]))
        found_head = self._search_goal(int(self.search["head_attempts"]), int(self.search["max_head_depth"]), self._head_goal)
        self._end_stage(stage)
        if not found_head:
            return self._failed("no_head")

        verified, reason = self._verify_end_to_end()
        if not verified:
            return self._failed(f"untrainable:{reason}")

        head = self.nodes[-1]
        width_params = self._detect_width_params(head)
        if width_params:
            self.nodes[-1] = replace(head, width_params=width_params)

        findings = find_redundancies(self.nodes)
        graph = Graph(
            nodes=self.nodes,
            input={
                "kind": self.config["input"].get("kind", "token_ids"),
                "dtype": self.config["input"].get("dtype", "int64"),
                "vocab": int(self.config["input"].get("vocab", 0)),
                "pad": int(self.config["input"].get("pad", 0)),
                "shape": [int(dim) for dim in self.config["input"].get("shape", [])],
            },
            output_size=self.output_size,
            seed=self.seed,
            meta={
                "torch": torch.__version__,
                "attempts": self.attempts,
                "probe_shapes": [list(value.shape) for value in self._probe_inputs],
                "total_params": self._trainable_params(),
                "budget": self._budget_log,
                "redundancies": findings,
                "redundancy_count": len(findings),
            },
        )
        return BuildResult(
            status="ok",
            graph=graph,
            failures=self.failures.records[-400:],
            meta={"attempts": self.attempts, "failure_counts": self.failures.counts()},
        )

    def _failed(self, reason: str) -> BuildResult:
        return BuildResult(
            status="failed",
            graph=None,
            reason=reason,
            failures=self.failures.records[-400:],
            meta={"attempts": self.attempts, "failure_counts": self.failures.counts(), "budget": self._budget_log},
        )
