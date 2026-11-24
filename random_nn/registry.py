"""Load the per-operation YAML plan files into a queryable registry.

The registry is intentionally permissive. It does not decide whether an
operation is allowed. It only groups the concrete forms that the builder and
probe layer may attempt. A failed attempt is recorded by the caller and never
removes the operation from the registry.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import yaml


@dataclasses.dataclass(frozen=True)
class FormSpec:
    operation: str
    namespace: str
    group: str
    form_id: str
    description: str
    inputs: list[dict[str, Any]]
    outputs: list[dict[str, Any]]
    settings: dict[str, Any]
    effects: dict[str, Any]
    raw: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class OperationSpec:
    name: str
    namespace: str
    group: str
    docs: str
    status: str
    forms: tuple[FormSpec, ...]
    source: str


class OperationRegistry:
    def __init__(self, operations: list[OperationSpec], skipped: list[dict[str, str]]):
        self.operations = operations
        self.skipped = skipped
        self.by_name = {op.name: op for op in operations}
        self.forms = [form for op in operations for form in op.forms]
        self.forward_forms = [
            form
            for op in operations
            if op.status == "forward_operation"
            for form in op.forms
        ]

    def operation(self, name: str) -> OperationSpec | None:
        return self.by_name.get(name)

    def form(self, form_id: str) -> FormSpec | None:
        for form in self.forms:
            if form.form_id == form_id:
                return form
        return None

    def find_operation(self, name: str) -> OperationSpec | None:
        if name in self.by_name:
            return self.by_name[name]
        # Tolerate a trailing overload suffix or an alias path.
        for candidate in self.operations:
            if candidate.name == name or candidate.name.endswith("." + name):
                return candidate
        return None


def _namespace(name: str) -> str:
    if name.startswith("torch.nn.functional."):
        return "torch.nn.functional"
    if name.startswith("torch.nn."):
        return "torch.nn"
    if name.startswith("torch.linalg."):
        return "torch.linalg"
    if name.startswith("torch.fft."):
        return "torch.fft"
    if name.startswith("torch."):
        return "torch"
    return "other"


def _canonical_operation(raw_name: str, namespace: str, forms: list[dict[str, Any]]) -> str:
    name = raw_name.strip()
    if name.startswith("torch."):
        return name
    if name.startswith("nn.functional."):
        return "torch." + name
    if name.startswith("nn."):
        return "torch." + name
    if name.startswith("F."):
        return "torch.nn.functional." + name[2:]
    for form in forms:
        form_id = form.get("id") if isinstance(form, dict) else None
        if isinstance(form_id, str) and "/" in form_id:
            prefix = form_id.split("/", 1)[0].strip()
            if prefix.startswith("torch."):
                return prefix
    if namespace in {"torch.nn", "torch.nn.functional", "torch.linalg", "torch.fft"}:
        return namespace + "." + name
    return "torch." + name

def _as_list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _load_form(operation: str, namespace: str, group: str, raw: dict[str, Any]) -> FormSpec:
    form_id = str(raw.get("id") or f"{operation}/default")
    description = str(raw.get("description") or "")
    return FormSpec(
        operation=operation,
        namespace=namespace,
        group=group,
        form_id=form_id,
        description=description,
        inputs=_as_list(raw.get("inputs")),
        outputs=_as_list(raw.get("outputs")),
        settings=raw.get("settings") if isinstance(raw.get("settings"), dict) else {},
        effects=raw.get("effects") if isinstance(raw.get("effects"), dict) else {},
        raw=raw,
    )


def load_registry(operation_dir: str | pathlib.Path) -> OperationRegistry:
    """Load every ``*.yaml`` file under ``operation_dir``.

    Duplicate operation names are merged. Files under ``_duplicates`` and
    ``crosscut`` are ignored. A file that cannot be parsed is recorded in
    ``skipped`` and does not stop the registry.
    """

    root = pathlib.Path(operation_dir)
    files = sorted(
        p
        for p in root.rglob("*.yaml")
        if not p.name.startswith("_")
        and "_duplicates" not in p.parts
        and "crosscut" not in p.parts
    )

    merged: dict[str, dict[str, Any]] = {}
    skipped: list[dict[str, str]] = []

    for path in files:
        try:
            data = yaml.safe_load(path.read_text())
        except Exception as exc:  # noqa: BLE001 - the registry must not fail on one file
            skipped.append({"file": str(path), "reason": f"yaml: {exc}"})
            continue
        if not isinstance(data, dict):
            skipped.append({"file": str(path), "reason": "not a mapping"})
            continue
        operation = data.get("operation")
        if not isinstance(operation, str) or not operation:
            skipped.append({"file": str(path), "reason": "missing operation"})
            continue
        raw_forms = [f for f in _as_list(data.get("forms")) if isinstance(f, dict)]
        operation = _canonical_operation(
            operation,
            str(data.get("namespace") or _namespace(operation)),
            raw_forms,
        )
        entry = merged.setdefault(
            operation,
            {
                "namespace": data.get("namespace") or _namespace(operation),
                "group": data.get("group") or "unknown",
                "docs": data.get("docs") or "",
                "status": data.get("status") or "unknown",
                "forms": [],
                "sources": [],
            },
        )
        entry["sources"].append(str(path))
        for raw_form in raw_forms:
            entry["forms"].append(raw_form)
        # A file with no forms is still an operation entry. It is not usable
        # for probing, but it is not silently omitted.
        if not raw_forms:
            entry["status"] = entry["status"] if entry["status"] != "unknown" else "no_forms"

    operations: list[OperationSpec] = []
    for name, entry in sorted(merged.items()):
        forms: list[FormSpec] = []
        seen: set[str] = set()
        for raw_form in entry["forms"]:
            form = _load_form(name, entry["namespace"], entry["group"], raw_form)
            if form.form_id in seen:
                continue
            seen.add(form.form_id)
            forms.append(form)
        operations.append(
            OperationSpec(
                name=name,
                namespace=entry["namespace"],
                group=entry["group"],
                docs=entry["docs"],
                status=entry["status"],
                forms=tuple(forms),
                source=";".join(sorted(set(entry["sources"]))),
            )
        )

    return OperationRegistry(operations, skipped)
