"""Generate random verified networks.

Each candidate is built in a worker process, because probing arbitrary PyTorch
operations can abort the interpreter. A crashed worker costs one candidate: the
CLI records which operation was being probed and moves on to the next seed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import subprocess
import sys
from typing import Any

import yaml

from . import opscan

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
CONFIG_DIR = pathlib.Path(__file__).resolve().parent / "config"
DEFAULT_CONFIG = CONFIG_DIR / "features.yaml"
DEFAULT_OUT = REPO_ROOT / "out" / "randnn"


def _load_config(path: pathlib.Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("config must be a mapping")
    return data


def _run_worker(
    config_path: pathlib.Path,
    seed: int,
    out_dir: pathlib.Path,
    cache_path: pathlib.Path,
    validate: bool,
    timeout: float,
    exclude_path: pathlib.Path | None = None,
    forms_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    marker = out_dir / "current_op.json"
    command = [
        sys.executable,
        "-W",
        "ignore",
        "-m",
        "ab.gpt.brute.randnn.worker",
        "--config",
        str(config_path),
        "--seed",
        str(seed),
        "--out",
        str(out_dir),
        "--marker",
        str(marker),
        "--cache",
        str(cache_path),
    ]
    if validate:
        command.append("--validate")
    if exclude_path is not None:
        command.extend(["--exclude-ops", str(exclude_path)])
    if forms_path is not None:
        command.extend(["--exclude-forms", str(forms_path)])

    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        completed = subprocess.run(
            command,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"seed": seed, "status": "worker_timeout", "reason": f"exceeded {timeout}s", "marker": _read_marker(marker)}

    if completed.returncode != 0:
        return {
            "seed": seed,
            "status": "worker_crashed",
            "reason": f"exit {completed.returncode}: {completed.stderr.strip()[-400:]}",
            "marker": _read_marker(marker),
        }

    result_path = out_dir / "result.json"
    if not result_path.exists():
        return {"seed": seed, "status": "worker_no_result", "reason": "worker produced no result.json"}
    payload = json.loads(result_path.read_text())
    payload["marker"] = _read_marker(marker)
    return payload


def _read_marker(path: pathlib.Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def _candidate_dir(out_root: pathlib.Path, index: int, seed: int) -> pathlib.Path:
    return out_root / f"c{index:05d}-s{seed}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate random verified PyTorch networks.")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG, help="path or name of a file in config/")
    parser.add_argument("--count", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--output-size", type=int, default=None)
    parser.add_argument("--no-validate", action="store_true")
    parser.add_argument("--worker-timeout", type=float, default=900.0)
    parser.add_argument("--max-crash-retries", type=int, default=3)
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--keep-crashing-ops", action="store_true")
    parser.add_argument("--op-exclusion-threshold", type=int, default=2)
    parser.add_argument("--keep-invalid", action="store_true")
    args = parser.parse_args(argv)

    config_path = args.config
    if not config_path.exists() and (CONFIG_DIR / config_path.name).exists():
        config_path = CONFIG_DIR / config_path.name
    config_path = config_path.resolve()
    config = _load_config(config_path)
    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if args.output_size is not None:
        config.setdefault("output", {})["size"] = int(args.output_size)
        override = out_root / f"config-output-{args.output_size}.yaml"
        override.write_text(yaml.safe_dump(config))
        config_path = override

    if args.scan_only:
        specs, _, report = opscan.scan()
        print(json.dumps({"scan": report.to_dict(), "operations": len(specs)}, indent=2))
        return 0

    count = int(args.count if args.count is not None else config.get("count", config.get("search", {}).get("count", 5)))
    base_seed = int(args.seed if args.seed is not None else config.get("seed", 0))
    cache_path = out_root / "probe_cache.json"
    exclude_path = None if args.keep_crashing_ops else out_root / "crashed_ops.json"
    forms_path = None if args.keep_crashing_ops else out_root / "crashed_forms.json"
    crashed_ops: list[str] = []
    crashed_forms: list[dict[str, Any]] = []
    if exclude_path is not None and exclude_path.exists():
        crashed_ops = json.loads(exclude_path.read_text())
    if forms_path is not None and forms_path.exists():
        crashed_forms = json.loads(forms_path.read_text())

    summary: list[dict[str, Any]] = []
    seed = base_seed
    for index in range(count):
        attempts = 0
        record: dict[str, Any] = {}
        while attempts <= args.max_crash_retries:
            candidate_dir = _candidate_dir(out_root, index, seed)
            record = _run_worker(
                config_path,
                seed,
                candidate_dir,
                cache_path,
                validate=not args.no_validate,
                timeout=args.worker_timeout,
                exclude_path=exclude_path,
                forms_path=forms_path,
            )
            record["candidate_dir"] = str(candidate_dir)
            crashed = record.get("status") in {"worker_crashed", "worker_timeout", "worker_no_result"}
            validation = record.get("validation") or {}
            invalid = bool(validation) and not validation.get("ok")
            if not crashed and (args.keep_invalid or not invalid):
                break
            if invalid and not crashed:
                record["status"] = "render_invalid"
            marker = record.get("marker") or {}
            crashing = marker.get("op")
            if crashing and forms_path is not None:
                entry = {"op": crashing, "form": marker.get("form")}
                if entry not in crashed_forms:
                    crashed_forms.append(entry)
                    forms_path.write_text(json.dumps(crashed_forms, indent=2))
                same_op = sum(1 for item in crashed_forms if item["op"] == crashing)
                if exclude_path is not None and same_op >= args.op_exclusion_threshold and crashing not in crashed_ops:
                    crashed_ops.append(crashing)
                    exclude_path.write_text(json.dumps(crashed_ops, indent=2))
            attempts += 1
            seed += 1
        summary.append(
            {
                "index": index,
                "seed": record.get("seed", seed),
                "status": record.get("status"),
                "reason": record.get("reason", ""),
                "graph_sha256": record.get("graph_sha256"),
                "redundancy_count": record.get("redundancy_count"),
                "redundancy_kinds": record.get("redundancy_kinds"),
                "validation": record.get("validation"),
                "crash_retries": attempts,
                "crashed_on": (record.get("marker") or {}).get("op") if record.get("status", "").startswith("worker_") else None,
            }
        )
        seed += 1

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    if exclude_path is not None:
        exclude_path.write_text(json.dumps(crashed_ops, indent=2))
    if forms_path is not None:
        forms_path.write_text(json.dumps(crashed_forms, indent=2))
    print(json.dumps({"out": str(out_root), "candidates": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
