"""Analyse which operations generated networks use, and why the rare ones are rare.

The report joins two sources: the graphs (what was used, where) and the probe
cache (what was attempted and why attempts were rejected). That lets the
frequency of an operation be explained by evidence rather than by guesswork.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
from typing import Any

from . import opscan
from .redundancy import find as find_redundancies

REASON_FAMILIES = (
    ("argument_mismatch", ("TypeError",)),
    ("value_mismatch", ("ValueError",)),
    ("shape_or_dtype_error", ("RuntimeError", "IndexError", "AssertionError", "LinAlgError", "ArithmeticError")),
    ("missing_piece", ("missing_aux", "missing_setting", "aux_unavailable", "ctor_aux")),
    ("output_not_float", ("non_float_output",)),
    ("output_not_finite", ("non_finite_output",)),
    ("output_contract", ("no_tensor_output", "empty_output", "output_too_large", "batch_dim_lost", "rank_unstable")),
    ("destructive", ("mutates_input",)),
    ("length_dependent", ("feature_width_unstable", "probe_execution_mismatch")),
    ("gradient", ("no_gradient_path", "no_input_gradient", "non_finite_gradient", "grad_")),
    ("timeout", ("timeout",)),
    ("excluded", ("excluded_crashing_form",)),
)


def reason_family(reason: str) -> str:
    for family, tokens in REASON_FAMILIES:
        if any(token in reason for token in tokens):
            return family
    return "other"


def _run_dirs(roots: list[pathlib.Path]) -> list[pathlib.Path]:
    candidates: list[pathlib.Path] = []
    for root in roots:
        if (root / "summary.json").exists():
            candidates.extend(sorted(path for path in root.glob("c*/") if path.is_dir()))
            continue
        for shard in sorted(root.glob("shard*/")):
            candidates.extend(sorted(path for path in shard.glob("c*/") if path.is_dir()))
    return candidates


def _load_json(path: pathlib.Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def _cache_stats(roots: list[pathlib.Path]) -> tuple[dict[str, dict[str, Any]], int]:
    stats: dict[str, dict[str, Any]] = {}
    entries_total = 0
    for root in roots:
        for path in root.glob("**/probe_cache.json"):
            payload = _load_json(path) or {}
            for key, outcome in payload.get("entries", {}).items():
                try:
                    entry = json.loads(key)
                except json.JSONDecodeError:
                    continue
                op_id = entry.get("op", "")
                record = stats.setdefault(op_id, {"attempts": 0, "accepted": 0, "reasons": collections.Counter()})
                record["attempts"] += 1
                entries_total += 1
                if outcome.get("ok"):
                    record["accepted"] += 1
                else:
                    record["reasons"][outcome.get("reason", "unknown").split(":")[0]] += 1
    return stats, entries_total


def analyse(roots: list[pathlib.Path], max_ops: int = 40) -> dict[str, Any]:
    specs, _, scan_report = opscan.scan()
    candidates = _run_dirs(roots)

    networks = 0
    invalid = 0
    used: collections.Counter[str] = collections.Counter()
    in_first: collections.Counter[str] = collections.Counter()
    in_last: collections.Counter[str] = collections.Counter()
    per_network: dict[str, set[str]] = collections.defaultdict(set)
    kinds = {op_id: spec.kind for op_id, spec in specs.items()}
    node_counts: list[int] = []
    depth_histogram: collections.Counter[int] = collections.Counter()

    redundancy_kinds: collections.Counter[str] = collections.Counter()
    redundancy_per_net: list[int] = []
    signatures: collections.Counter[tuple[str, ...]] = collections.Counter()

    for candidate in candidates:
        graph = _load_json(candidate / "graph.json")
        result = _load_json(candidate / "result.json") or {}
        validation = result.get("validation") or {}
        if not graph or result.get("status") != "ok":
            invalid += 1
            continue
        if validation and not validation.get("ok"):
            invalid += 1
            continue
        networks += 1
        nodes = graph.get("nodes", [])
        findings = find_redundancies(nodes)
        redundancy_per_net.append(len(findings))
        for finding in findings:
            redundancy_kinds[finding.get("kind", "unknown")] += 1
        signatures[tuple(node["op"] for node in nodes)] += 1
        node_counts.append(len(nodes))
        depth_histogram[len(nodes)] += 1
        for index, node in enumerate(nodes):
            op_id = node["op"]
            used[op_id] += 1
            per_network[op_id].add(candidate.name)
            if index == 0:
                in_first[op_id] += 1
            if index == len(nodes) - 1:
                in_last[op_id] += 1

    cache, cache_entries = _cache_stats(roots)
    total_attempts = sum(stat["attempts"] for stat in cache.values()) or 1

    def describe(op_id: str) -> dict[str, Any]:
        stat = cache.get(op_id, {})
        reasons = stat.get("reasons") or {}
        families = collections.Counter()
        for reason, count in reasons.items():
            families[reason_family(reason)] += count
        attempts = stat.get("attempts", 0)
        accepted = stat.get("accepted", 0)
        return {
            "op": op_id,
            "kind": kinds.get(op_id, "unknown"),
            "uses": used.get(op_id, 0),
            "networks": len(per_network.get(op_id, ())),
            "first_position": in_first.get(op_id, 0),
            "last_position": in_last.get(op_id, 0),
            "probe_attempts": attempts,
            "probe_accepted": accepted,
            "probe_accept_rate": round(accepted / attempts, 3) if attempts else None,
            "attempt_share": round(attempts / total_attempts, 5),
            "uses_per_1k_attempts": round(used.get(op_id, 0) * 1000 / attempts, 2) if attempts else None,
            "top_reasons": reasons.most_common(4),
            "reason_families": dict(families.most_common()),
        }

    ranked = sorted(used, key=lambda op: (-used[op], op))
    never_used = [op_id for op_id in specs if op_id not in used]
    never_by_kind = collections.Counter(kinds[op_id] for op_id in never_used)
    never_probe_failed = [op_id for op_id in never_used if cache.get(op_id, {}).get("attempts")]
    never_untried = [op_id for op_id in never_used if not cache.get(op_id, {}).get("attempts")]
    used_by_kind: collections.Counter[str] = collections.Counter()
    instances_by_kind: collections.Counter[str] = collections.Counter()
    for op_id, count in used.items():
        used_by_kind[kinds.get(op_id, "unknown")] += 1
        instances_by_kind[kinds.get(op_id, "unknown")] += count

    return {
        "candidates_scanned": len(candidates),
        "valid_networks": networks,
        "invalid_networks": invalid,
        "node_counts": {
            "min": min(node_counts) if node_counts else 0,
            "max": max(node_counts) if node_counts else 0,
            "mean": round(sum(node_counts) / len(node_counts), 2) if node_counts else 0,
            "histogram": dict(sorted(depth_histogram.items())),
        },
        "operation_space": {
            "scanned": len(specs),
            "by_kind": scan_report.included,
            "excluded_structurally": len(scan_report.excluded),
        },
        "used_operations": len(used),
        "used_by_kind": dict(used_by_kind),
        "instances_by_kind": dict(instances_by_kind),
        "position_slots": {"first": sum(in_first.values()), "last": sum(in_last.values())},
        "total_operation_instances": sum(used.values()),
        "probe_cache_entries": cache_entries,
        "most_common": [describe(op_id) for op_id in ranked[:max_ops]],
        "least_common": [describe(op_id) for op_id in sorted(used, key=lambda op: (used[op], op))[:max_ops]],
        "never_used": {
            "total": len(never_used),
            "by_kind": dict(never_by_kind),
            "probe_failed": len(never_probe_failed),
            "never_probed": len(never_untried),
            "sample": never_probe_failed[:40],
            "ops": never_used,
            "probe_failed_ops": never_probe_failed,
            "details": [describe(op_id) for op_id in never_probe_failed],
        },
        "reason_families_overall": dict(
            collections.Counter(
                reason_family(reason)
                for stat in cache.values()
                for reason, count in (stat.get("reasons") or {}).items()
                for _ in range(count)
            ).most_common()
        ),
        "crashed_forms": _crashed(roots),
        "redundancies": {
            "total": sum(redundancy_per_net),
            "networks_with_any": sum(1 for count in redundancy_per_net if count),
            "kinds": dict(redundancy_kinds.most_common()),
        },
        "duplicate_op_sequences": [
            {"ops": list(signature), "count": count}
            for signature, count in signatures.most_common(10)
            if count > 1
        ],
    }


def _crashed(roots: list[pathlib.Path]) -> dict[str, Any]:
    ops: collections.Counter[str] = collections.Counter()
    for root in roots:
        for path in root.glob("**/crashed_forms.json"):
            for entry in _load_json(path) or []:
                ops[entry.get("op", "?")] += 1
    return {"total": sum(ops.values()), "by_op": dict(ops.most_common(20))}


def to_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = []
    add = lines.append
    add("# Generated network operation analysis")
    add("")
    add(f"- candidates scanned: {report['candidates_scanned']}")
    add(f"- valid networks: {report['valid_networks']} (invalid: {report['invalid_networks']})")
    counts = report["node_counts"]
    add(f"- nodes per network: min {counts['min']}, mean {counts['mean']}, max {counts['max']}")
    add(f"- operation space scanned: {report['operation_space']['scanned']} "
        f"({report['operation_space']['by_kind']}), structurally excluded {report['operation_space']['excluded_structurally']}")
    add(f"- operations used: {report['used_operations']} of {report['operation_space']['scanned']}")
    add(f"- operation instances: {report['total_operation_instances']}")
    add(f"- probe-cache entries analysed: {report['probe_cache_entries']}")
    add("")
    add("## Most common operations")
    add("")
    add("| operation | kind | instances | networks | first | last | probe attempts | accept rate | uses/1k attempts |")
    add("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in report["most_common"]:
        add(f"| `{row['op']}` | {row['kind']} | {row['uses']} | {row['networks']} | "
            f"{row['first_position']} | {row['last_position']} | {row['probe_attempts']} | "
            f"{row['probe_accept_rate']} | {row['uses_per_1k_attempts']} |")
    add("")
    add("## Least common operations")
    add("")
    add("| operation | kind | instances | probe attempts | accept rate | uses/1k attempts | top rejection reasons |")
    add("| --- | --- | ---: | ---: | ---: | ---: | --- |")
    for row in report["least_common"]:
        reasons = ", ".join(f"{reason} x{count}" for reason, count in row["top_reasons"]) or "-"
        add(f"| `{row['op']}` | {row['kind']} | {row['uses']} | {row['probe_attempts']} | "
            f"{row['probe_accept_rate']} | {row['uses_per_1k_attempts']} | {reasons} |")
    add("")
    add("## Never used")
    add("")
    never = report["never_used"]
    add(f"- {never['total']} operations never appeared: {never['by_kind']}")
    add(f"- {never['probe_failed']} were tried and always rejected; {never['never_probed']} were never sampled")
    add("")
    add("## Rejection families overall")
    add("")
    add("| family | rejections |")
    add("| --- | ---: |")
    for family, count in report["reason_families_overall"].items():
        add(f"| {family} | {count} |")
    add("")
    crashed = report["crashed_forms"]
    add("## Redundancies")
    add("")
    redundancies = report["redundancies"]
    add(f"- findings: {redundancies['total']} across {redundancies['networks_with_any']} networks")
    for kind, count in redundancies["kinds"].items():
        add(f"- {kind}: {count}")
    add("")
    duplicates = report["duplicate_op_sequences"]
    add(f"## Duplicate op sequences: {len(duplicates)}")
    add("")
    for entry in duplicates:
        add(f"- x{entry['count']}: {' > '.join(op.split('.')[-1] for op in entry['ops'])}")
    add("")
    add(f"## Crashed forms: {crashed['total']}")
    add("")
    for op_id, count in crashed["by_op"].items():
        add(f"- `{op_id}` x{count}")
    add("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyse operation usage in generated networks.")
    parser.add_argument("--runs", nargs="+", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--json-out", type=pathlib.Path, default=None)
    parser.add_argument("--max-ops", type=int, default=40)
    args = parser.parse_args(argv)

    report = analyse(args.runs, max_ops=args.max_ops)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(to_markdown(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True))
    if args.out is None and args.json_out is None:
        print(to_markdown(report))
    else:
        print(json.dumps({"valid_networks": report["valid_networks"], "used_operations": report["used_operations"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
