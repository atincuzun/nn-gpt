"""Build one candidate inside this process and write the result as JSON.

Probing arbitrary PyTorch operations can abort the interpreter: some in-place
kernels raise SIGFPE or segfault on inputs they do not support. The CLI
therefore runs each candidate in a worker process, so a crash costs one
candidate instead of the whole run. The worker records the operation it is
about to probe, which lets the parent report what killed it.
"""

from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any

import yaml

from . import opscan
from .builder import Builder
from .dedupe import NNDatasetDeduper
from .probe import ProbeCache
from .render import render_net
from .settings import Form, form_key
from .validate import validate_net


def _load_config(path: pathlib.Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("config must be a mapping")
    return data


def _remove_candidate_files(payload: dict[str, Any]) -> None:
    for key in ("graph_path", "net_path"):
        candidate_path = payload.pop(key, None)
        if candidate_path:
            try:
                pathlib.Path(candidate_path).unlink()
            except OSError:
                pass


def _apply_duplicate_verdict(payload: dict[str, Any], verdict: Any) -> None:
    _remove_candidate_files(payload)
    payload["status"] = "duplicate_architecture"
    payload["reason"] = verdict.reason
    payload["duplicate_source"] = verdict.status
    payload["duplicate_match"] = verdict.match
    if verdict.uid:
        payload["arch_uid"] = verdict.uid


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build one random network candidate.")
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--marker", type=pathlib.Path, default=None)
    parser.add_argument("--cache", type=pathlib.Path, default=None)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--exclude-ops", type=pathlib.Path, default=None)
    parser.add_argument("--exclude-forms", type=pathlib.Path, default=None)
    parser.add_argument("--dedupe-index", type=pathlib.Path, default=None)
    parser.add_argument("--dedupe-claims", type=pathlib.Path, default=None)
    parser.add_argument("--dedupe-name", type=str, default=None)
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    specs, objects, report = opscan.scan()
    cache = ProbeCache(args.cache) if args.cache else None

    excluded: set[str] = set()
    if args.exclude_ops is not None and args.exclude_ops.exists():
        excluded = set(json.loads(args.exclude_ops.read_text()))
    excluded_forms: set[str] = set()
    if args.exclude_forms is not None and args.exclude_forms.exists():
        for entry in json.loads(args.exclude_forms.read_text()):
            form = entry.get("form")
            if form:
                excluded_forms.add(form_key(entry["op"], Form.from_dict(form)))

    builder = Builder(
        config,
        specs,
        objects,
        seed=args.seed,
        cache=cache,
        excluded_ops=excluded,
        excluded_forms=excluded_forms,
    )
    if args.marker is not None:
        builder.marker_path = args.marker
    result = builder.build()

    payload: dict[str, Any] = {
        "seed": args.seed,
        "status": result.status,
        "reason": result.reason,
        "meta": result.meta,
        "failures": result.failures,
        "scan": report.to_dict(),
    }

    result_path = args.out / "result.json"
    net_source: str | None = None
    if result.graph is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        graph_path = args.out / "graph.json"
        net_path = args.out / "net.py"
        graph_path.write_text(json.dumps(result.graph.to_dict(), indent=2, sort_keys=True))
        net_source = render_net(result.graph, specs)
        net_path.write_text(net_source)
        payload["graph_sha256"] = result.graph.hash()
        payload["redundancy_count"] = int(result.graph.meta.get("redundancy_count", 0))
        payload["redundancy_kinds"] = sorted({item["kind"] for item in result.graph.meta.get("redundancies", [])})
        payload["graph_path"] = str(graph_path)
        payload["net_path"] = str(net_path)

    if cache is not None:
        cache.save()

    # Written before validation so a crash while validating still leaves a record.
    result_path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    deduper: NNDatasetDeduper | None = None
    if result.graph is not None and net_source is not None and args.dedupe_index is not None:
        deduper = NNDatasetDeduper.from_paths(args.dedupe_index, args.dedupe_claims)
        verdict = deduper.check_source(net_source)
        payload["arch_uid"] = verdict.uid
        if verdict.duplicate:
            _apply_duplicate_verdict(payload, verdict)
            result_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
            return 0

    if result.graph is not None and args.validate:
        payload["validation"] = validate_net(
            pathlib.Path(payload["net_path"]),
            int(config.get("output", {}).get("size", 11)),
            int(config.get("input", {}).get("vocab", 257)),
            input_spec=result.graph.input,
        )
        result_path.write_text(json.dumps(payload, indent=2, sort_keys=True))

    if result.graph is not None and net_source is not None and deduper is not None:
        validation_ok = bool((payload.get("validation") or {}).get("ok")) if args.validate else True
        if validation_ok:
            verdict = deduper.claim_source(
                net_source,
                args.dedupe_name or args.out.name,
                metadata={"seed": args.seed, "status": payload.get("status")},
            )
            payload["arch_uid"] = verdict.uid
            if verdict.duplicate or verdict.status == "unparseable":
                _apply_duplicate_verdict(payload, verdict)
            else:
                payload["dedupe_accepted"] = True
            result_path.write_text(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
