"""Decide how an operation is called, once, for both probing and rendering.

The probe executes a form and the renderer emits source for the same form. If
they assembled arguments independently they could disagree, so both consume the
plan produced here: required arguments are positional in signature order,
optional ones are keywords, and synthesized tensors are referenced by parameter
name.
"""

from __future__ import annotations

from dataclasses import dataclass

from .opscan import OpSpec
from .settings import AuxSpec, Form


@dataclass(frozen=True)
class ArgRef:
    kind: str
    name: str = ""
    aux: AuxSpec | None = None


@dataclass(frozen=True)
class ArgPlan:
    positional: tuple[ArgRef, ...]
    kwargs: tuple[tuple[str, ArgRef], ...]


def plan_args(spec: OpSpec, form: Form) -> ArgPlan:
    aux_by_param = {aux.param: aux for aux in form.aux}
    sequence_params = {param.name for param in spec.call if "tensor_seq" in param.kinds}
    positional: list[ArgRef] = []
    kwargs: list[tuple[str, ArgRef]] = []
    is_method = spec.kind == "method"

    for index, param in enumerate(spec.call):
        if param.star:
            continue
        if index == 0 and not is_method:
            positional.append(ArgRef("value"))
            continue
        is_tensor = "tensor" in param.kinds[0] or "tensor_seq" in param.kinds
        if param.name in form.call:
            ref = ArgRef("setting", param.name)
        elif is_tensor:
            aux = aux_by_param.get(param.name)
            if aux is None:
                if param.required:
                    raise ValueError(f"missing_aux:{param.name}")
                continue
            if param.name == "hx":
                ref = ArgRef("hx", param.name, aux)
            elif param.name in sequence_params or aux.as_sequence:
                ref = ArgRef("seq", param.name, aux)
            else:
                ref = ArgRef("aux", param.name, aux)
        elif param.required:
            raise ValueError(f"missing_setting:{param.name}")
        else:
            continue

        if param.required:
            positional.append(ref)
        else:
            kwargs.append((param.name, ref))

    return ArgPlan(tuple(positional), tuple(kwargs))


def plan_ctor(spec: OpSpec, form: Form) -> dict[str, ArgRef]:
    ctor_names = {param.name for param in spec.ctor}
    refs: dict[str, ArgRef] = {}
    for name, value in form.ctor.items():
        refs[name] = ArgRef("setting", name)
    for aux in form.aux:
        if aux.param in ctor_names:
            refs[aux.param] = ArgRef("aux", aux.param, aux)
    return refs
