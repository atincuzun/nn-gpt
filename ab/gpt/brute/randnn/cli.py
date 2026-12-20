"""Generate random verified networks.

Each candidate is built in a worker process, because probing arbitrary PyTorch
operations can abort the interpreter. A crashed worker costs one candidate: the
CLI records which operation was being probed and moves on to the next seed.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
from typing import Any

import yaml

from . import opscan
from .dedupe import (
    DEFAULT_CLAIMS_NAME,
    DEFAULT_INDEX_NAME,
    DEFAULT_LEMUR_DB,
    NNDatasetDeduper,
)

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
    dedupe_index: pathlib.Path | None = None,
    dedupe_claims: pathlib.Path | None = None,
    dedupe_name: str | None = None,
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
    if dedupe_index is not None:
        command.extend(["--dedupe-index", str(dedupe_index)])
    if dedupe_claims is not None:
        command.extend(["--dedupe-claims", str(dedupe_claims)])
    if dedupe_name is not None:
        command.extend(["--dedupe-name", dedupe_name])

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
    parser.add_argument("--dedupe", dest="dedupe", action="store_true", default=True,
                        help="skip architectures whose nn-dataset arch_uid already exists in LEMUR or generated folders (default)")
    parser.add_argument("--no-dedupe", dest="dedupe", action="store_false",
                        help="allow duplicate architectures")
    parser.add_argument("--dedupe-index", type=pathlib.Path, default=None,
                        help=f"ArchIndex JSON (default: <out>/{DEFAULT_INDEX_NAME})")
    parser.add_argument("--dedupe-claims", type=pathlib.Path, default=None,
                        help=f"claimed arch_uid directory (default: <out>/{DEFAULT_CLAIMS_NAME})")
    parser.add_argument("--extra-dedupe-root", type=pathlib.Path, action="append", default=[],
                        help="additional existing generated/model folder to index with ArchUID")
    parser.add_argument("--lemur-db", type=pathlib.Path, default=None,
                        help="LEMUR sqlite database (default: repository db/ab.nn.db if present)")
    parser.add_argument("--no-lemur-dedupe", action="store_true",
                        help="do not index the LEMUR database")
    parser.add_argument("--refresh-dedupe", action="store_true",
                        help="rebuild the cached ArchIndex instead of loading it")
    parser.add_argument("--dedupe-jobs", type=int, default=1,
                        help="worker processes used when scanning generation/model folders into ArchIndex")
    parser.add_argument("--max-duplicate-retries", type=int, default=50,
                        help="maximum duplicate-architecture retries per output index")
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

    dedupe_index: pathlib.Path | None = None
    dedupe_claims: pathlib.Path | None = None
    deduper: NNDatasetDeduper | None = None
    dedupe_summary: dict[str, Any] | None = None
    if args.dedupe:
        if args.no_lemur_dedupe:
            lemur_db = None
        elif args.lemur_db is not None:
            lemur_db = args.lemur_db.resolve()
        elif DEFAULT_LEMUR_DB.exists():
            lemur_db = DEFAULT_LEMUR_DB
        else:
            lemur_db = None
        index_path = args.dedupe_index.resolve() if args.dedupe_index else out_root / DEFAULT_INDEX_NAME
        claims_dir = args.dedupe_claims.resolve() if args.dedupe_claims else out_root / DEFAULT_CLAIMS_NAME
        deduper, dedupe_summary = NNDatasetDeduper.prepare(
            out_root,
            index_path=index_path,
            claims_dir=claims_dir,
            extra_roots=[pathlib.Path(p).resolve() for p in args.extra_dedupe_root],
            lemur_db=lemur_db,
            refresh=args.refresh_dedupe,
            jobs=args.dedupe_jobs,
        )
        dedupe_index = index_path
        dedupe_claims = claims_dir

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
        duplicate_attempts = 0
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
                dedupe_index=dedupe_index,
                dedupe_claims=dedupe_claims,
                dedupe_name=candidate_dir.name if dedupe_index is not None else None,
            )
            record["candidate_dir"] = str(candidate_dir)
            if record.get("status") == "duplicate_architecture":
                duplicate_attempts += 1
                shutil.rmtree(candidate_dir, ignore_errors=True)
                if duplicate_attempts > args.max_duplicate_retries:
                    break
                seed += 1
                continue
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
                "arch_uid": record.get("arch_uid"),
                "dedupe_accepted": record.get("dedupe_accepted"),
                "duplicate_source": record.get("duplicate_source"),
                "duplicate_match": record.get("duplicate_match"),
                "duplicate_retries": duplicate_attempts,
                "redundancy_count": record.get("redundancy_count"),
                "redundancy_kinds": record.get("redundancy_kinds"),
                "validation": record.get("validation"),
                "crash_retries": attempts,
                "crashed_on": (record.get("marker") or {}).get("op") if record.get("status", "").startswith("worker_") else None,
            }
        )
        seed += 1

    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    if dedupe_summary is not None:
        (out_root / "dedupe_summary.json").write_text(json.dumps({
            "prepare": dedupe_summary,
            "stats": deduper.stats() if deduper is not None else None,
        }, indent=2, sort_keys=True))
    if exclude_path is not None:
        exclude_path.write_text(json.dumps(crashed_ops, indent=2))
    if forms_path is not None:
        forms_path.write_text(json.dumps(crashed_forms, indent=2))
    print(json.dumps({"out": str(out_root), "candidates": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
