"""Command line entry point for the random network generator."""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from typing import Any

import yaml

from .builder import Builder, BuildResult
from .registry import load_registry
from .render import render_net
from .validate import validate_net

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = pathlib.Path(__file__).resolve().parent / "config.yaml"


def _load_config(path: pathlib.Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("config must be a mapping")
    return data


def _resolve(path_value: str | pathlib.Path) -> pathlib.Path:
    path = pathlib.Path(path_value)
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate random PyTorch networks.")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--output-size", type=int, default=None)
    args = parser.parse_args(argv)

    config = _load_config(args.config)
    if args.output_size is not None:
        config.setdefault("output", {})["size"] = int(args.output_size)
    count = int(args.count if args.count is not None else config.get("search", {}).get("count", 5))
    base_seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    out_root = args.out or _resolve("nn-gpt/out/random_nn")
    out_root.mkdir(parents=True, exist_ok=True)

    operation_dir = _resolve(config.get("operation_dir", "plans/operations"))
    registry = load_registry(operation_dir)
    out_size = int(config.get("output", {}).get("size", 11))
    class_name = str(config.get("render", {}).get("class_name", "Net"))

    summary: list[dict[str, Any]] = []
    for index in range(count):
        seed = base_seed + index
        builder = Builder(config, registry, seed=seed)
        try:
            result = builder.build()
        except Exception as exc:  # noqa: BLE001 - a candidate crash is a recorded failure
            result = BuildResult("failed", None, [], {}, f"generator_exception: {type(exc).__name__}: {exc}")
        candidate_id = f"c{index:05d}-{result.graph.hash()[:12] if result.graph else 'failed'}"
        candidate_dir = out_root / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=True)

        status: dict[str, Any] = {
            "candidate": candidate_id,
            "seed": seed,
            "status": result.status,
            "reason": result.reason,
            "meta": result.meta,
            "failures": [dataclasses.asdict(failure) for failure in result.failures],
        }

        if result.graph is not None:
            graph_path = candidate_dir / "graph.json"
            net_path = candidate_dir / "net.py"
            graph_path.write_text(json.dumps(result.graph.to_dict(), indent=2, sort_keys=True))
            net_path.write_text(render_net(result.graph, class_name))
            validation = validate_net(net_path, out_size, class_name)
            status["validation"] = validation
            status["graph_sha256"] = result.graph.hash()
            if not validation.get("ok"):
                status["status"] = "render_invalid"

        (candidate_dir / "status.json").write_text(json.dumps(status, indent=2, sort_keys=True))
        summary.append(
            {
                "candidate": candidate_id,
                "status": status["status"],
                "reason": status.get("reason", ""),
                "validation": status.get("validation", {}),
            }
        )

    print(json.dumps({"out": str(out_root), "candidates": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
