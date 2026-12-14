"""Successful (reference -> generated) pairs, kept in nn-dataset (LEMUR) and tuned on.

A generation prompt shows the LLM a reference network from LEMUR and asks for a
better one. A round's answer becomes a *successful pair* only if all of the
following hold:

* it trained and passes nn-dataset's own save rule (``ab.nn.util.Util.good``:
  accuracy above 1.2x the dataset's chance level) on every measurement;
* it is not the reference itself and not already in LEMUR (same nn id);
* over ``repeats`` measurements under the cycle's fixed protocol its mean beats
  the reference re-measured ``repeats`` times under the *same* protocol, and it
  beats the accuracy the prompt quoted for the reference (the LEMUR value).

Successful generations are then written to LEMUR by nn-dataset itself:
``check_nn(..., save_to_db=True)`` through nn-gpt's ``Eval`` wrapper, followed by
nn-gpt's ``copy_to_lemur`` staging, i.e. the same path an NNEval run with
``NNGPT_EVAL_SAVE_TO_DB=1`` takes. nn-dataset applies its accuracy floor again on
that run. The pair is recorded in a manifest; tuning reads the generated code
back from the database by name, so LEMUR is the source of truth.

Everything else meets the fate bad results meet in nn-gpt and nn-dataset: it
is not written to LEMUR (nn-dataset raises ``AccuracyException`` below the
floor and stores nothing; nn-gpt's NNEval writes ``error.txt`` and never stages
the model; the validity gate keeps only names and reasons) and it is never
trained on. Its outcome stays in the epoch directory and in this module's
per-round ``report.json``.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

#: Keys of an eval prm that are measurements, not settings (Eval.py drops the
#: same ones before training).
MEASUREMENT_KEYS = (
    "metric_acc", "accuracy", "duration", "duration_seconds", "epoch_max", "uid",
    "nn", "task", "dataset", "metric", "train_stat", "layer_stat", "accuracy_val",
)
CARRY = ("new_nn.py", "hp.txt", "tr.py", "dataframe.df")
REPORT_NAME = "report.json"


# ---------------------------------------------------------------- LEMUR access

def lemur_db_file() -> Path:
    from ab.nn.util.Const import db_file

    return Path(db_file)


def nn_id(code: str) -> str:
    """nn-dataset's identity of a network (the ``nn.id`` column)."""
    from ab.nn.util.Util import uuid4

    return uuid4(code)


def _connect_read_only() -> sqlite3.Connection:
    return sqlite3.connect(f"file:{lemur_db_file()}?mode=ro", uri=True, timeout=60)


def lemur_name_for_id(identity: str) -> Optional[str]:
    with _connect_read_only() as conn:
        row = conn.execute("SELECT name FROM nn WHERE id = ?", (identity,)).fetchone()
    return row[0] if row else None


def lemur_code(name: str) -> Optional[str]:
    with _connect_read_only() as conn:
        row = conn.execute("SELECT code FROM nn WHERE name = ?", (name,)).fetchone()
    return row[0] if row else None


def lemur_stat_accuracies(name: str, dataset: str, epoch: int) -> list[float]:
    with _connect_read_only() as conn:
        rows = conn.execute(
            "SELECT accuracy FROM stat WHERE nn = ? AND dataset = ? AND epoch = ?",
            (name, dataset, epoch),
        ).fetchall()
    return [float(r[0]) for r in rows]


def passes_floor(accuracy: float, task: str, dataset: str) -> bool:
    """nn-dataset's own save rule for this dataset."""
    import importlib

    from ab.nn.util.Util import good

    minimum = getattr(importlib.import_module(f"ab.nn.loader.{dataset}"), "MINIMUM_ACCURACY", 0.0)
    return bool(good(accuracy, minimum, 0))


# ---------------------------------------------------------------- protocol

def protocol_prm(eval_info: dict, nn_train_epochs: int) -> dict:
    prm = dict((eval_info.get("eval_args") or {}).get("prm") or {})
    for key in MEASUREMENT_KEYS:
        prm.pop(key, None)
    prm["epoch"] = int(nn_train_epochs)
    return prm


def protocol_key(args: Any) -> str:
    payload = {
        "fixed": args.fixed_eval_hyperparameters,
        "epochs": int(args.nn_train_epochs),
        "dataset": args.dataset,
        "prm_mode": "fixed",
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:12]


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _accuracy(slot: Path) -> Optional[float]:
    info = _read_json(slot / "eval_info.json") or {}
    value = (info.get("eval_results") or {}).get("accuracy")
    return float(value) if isinstance(value, (int, float)) else None


def _eval_env(args: Any) -> dict[str, str]:
    """The environment ``_moe_cv_eval_environment`` gives the round's own evaluation."""
    env = os.environ.copy()
    env["NNGPT_EVAL_PRM_MODE"] = "fixed"
    env["NNGPT_OOM_RETRY"] = "0"
    transform = (args.fixed_eval_hyperparameters or {}).get("transform")
    if transform:
        env["NNGPT_FIXED_EVAL_TRANSFORM"] = transform
    eval_cuda = os.environ.get("NNGPT_MOE_EVAL_CUDA", "").strip()
    if eval_cuda:
        from .eval_safety import eval_visible_devices

        env["CUDA_VISIBLE_DEVICES"] = eval_visible_devices(eval_cuda)
    env["NNGPT_SUPPRESS_EPOCH_REPORT"] = "1"
    return env


def _run_nneval(stage_dir: Path, args: Any, epoch: int) -> None:
    """Screening-mode NNEval over ``stage_dir`` (nothing is written to LEMUR)."""
    env = _eval_env(args)
    env["NNGPT_EVAL_SAVE_TO_DB"] = "0"
    cmd = [
        sys.executable, "-m", "ab.gpt.act.eval.Eval",
        "--nn_train_epochs", str(args.nn_train_epochs),
        "--only_epoch", str(epoch),
        "--custom_synth_dir", str(stage_dir),
        "--batch_size", "64",
    ]
    if args.nn_name_prefix:
        cmd += ["--nn_name_prefix", str(args.nn_name_prefix)]
    if args.fixed_eval_hyperparameters is not None:
        cmd += ["--prm_json", json.dumps(args.fixed_eval_hyperparameters, separators=(",", ":"))]
    print(f"[LEMUR-PAIRS] re-measuring {sum(1 for d in stage_dir.iterdir() if d.is_dir())} "
          f"model(s) in {stage_dir}", flush=True)
    subprocess.run(cmd, check=True, env=env)


# ---------------------------------------------------------------- stores

class PairManifest:
    """JSONL of successful pairs whose generated network is in LEMUR."""

    def __init__(self, path: Path):
        self.path = Path(path)

    def load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        records, seen = [], set()
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                if record["key"] not in seen:
                    seen.add(record["key"])
                    records.append(record)
        return records

    def add(self, records: list[dict[str, Any]]) -> int:
        known = {record["key"] for record in self.load()}
        fresh = [record for record in records if record["key"] not in known]
        if fresh:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as handle:
                for record in fresh:
                    handle.write(json.dumps(record) + "\n")
        return len(fresh)


class ReferenceRuns:
    """Protocol re-measurements of reference networks, shared across rounds and arms."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.data: dict[str, Any] = _read_json(self.path) or {}

    def runs(self, key: str) -> list[Optional[float]]:
        return list((self.data.get(key) or {}).get("runs", []))

    def extend(self, key: str, source_nn: str, runs: list[Optional[float]]) -> None:
        entry = self.data.setdefault(key, {"source_nn": source_nn, "runs": []})
        entry["runs"].extend(runs)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
        tmp.replace(self.path)


# ---------------------------------------------------------------- screening

def _slot_status(slot: Path) -> str:
    if (slot / "eval_info.json").is_file():
        return "measured"
    if (slot / "error.txt").is_file() or (slot / "eval_verification_failed.txt").is_file():
        return "eval_failed"
    return "not_evaluated"


def screen_round(epoch_path: Path, conf: dict, args: Any, origin: dict[str, Any]):
    """Classify every slot of a measured round; return (candidates, outcomes)."""
    import pandas as pd

    from .experience import render_generation_messages

    candidates, outcomes = [], []
    for slot in sorted(Path(epoch_path).glob("synth_nn/B*")):
        outcome: dict[str, Any] = {"slot": slot.name}
        outcomes.append(outcome)
        status = _slot_status(slot)
        if status != "measured":
            outcome["status"] = status
            continue
        accuracy = _accuracy(slot)
        frame, code_file = slot / "dataframe.df", slot / "new_nn.py"
        if accuracy is None or not frame.is_file() or not code_file.is_file():
            outcome["status"] = "unreadable"
            continue
        row = pd.read_pickle(frame)
        code = code_file.read_text(encoding="utf-8")
        ref_code = row.get("nn_code")
        task, dataset = str(row.get("task")), str(row.get("dataset"))
        ref_db = row.get("accuracy")
        ref_db = float(ref_db) if isinstance(ref_db, (int, float)) else None
        outcome.update({"accuracy": accuracy, "source_nn": str(row.get("nn")), "ref_db_accuracy": ref_db})
        gen_identity = nn_id(code)
        if not passes_floor(accuracy, task, dataset):
            outcome["status"] = "below_lemur_floor"
        elif isinstance(ref_code, str) and nn_id(ref_code) == gen_identity:
            outcome["status"] = "copy_of_reference"
        elif ref_db is None or accuracy <= ref_db:
            outcome["status"] = "not_above_reference"
        else:
            outcome["status"] = "candidate"
            candidates.append({
                "slot": slot,
                "source_nn": str(row.get("nn")),
                "ref_code": ref_code if isinstance(ref_code, str) else None,
                "ref_id": nn_id(ref_code) if isinstance(ref_code, str) else None,
                "ref_db_accuracy": ref_db,
                "task": task,
                "dataset": dataset,
                "metric": str(row.get("metric")),
                "code": code,
                "gen_id": gen_identity,
                # A network LEMUR already holds is not written again (nn-dataset /
                # NNEval: "NN already exists"); a successful pair then points at it.
                "existing_name": lemur_name_for_id(gen_identity),
                "stage1_accuracy": accuracy,
                "messages": render_generation_messages(row, conf),
                "prm": protocol_prm(_read_json(slot / "eval_info.json") or {}, args.nn_train_epochs),
                "origin": {**origin, "slot": slot.name, "path": str(slot)},
            })
    return candidates, outcomes


# ---------------------------------------------------------------- confirmation

def _stage_copy(src: Path, dst: Path, code: Optional[str] = None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for name in CARRY:
        if (src / name).is_file():
            shutil.copyfile(src / name, dst / name)
    if code is not None:
        # A reference is staged with the generated slot's dataframe (same task,
        # dataset and seed prm) and no hp.txt, exactly as the slot itself was
        # evaluated, so both run under one protocol.
        (dst / "hp.txt").unlink(missing_ok=True)
        (dst / "new_nn.py").write_text(code, encoding="utf-8")


def confirm(candidates: list[dict], args: Any, epoch: int, work_dir: Path,
            references: ReferenceRuns) -> None:
    """Re-measure candidates and their references; annotate each candidate in place."""
    repeats = max(1, int(args.lemur_pairs_repeats))
    pkey = protocol_key(args)
    stage = work_dir / "remeasure"
    shutil.rmtree(stage, ignore_errors=True)
    stage.mkdir(parents=True, exist_ok=True)
    staged_refs: dict[str, tuple[str, int]] = {}
    for cand in candidates:
        for k in range(1, repeats):
            _stage_copy(cand["slot"], stage / f"G{cand['slot'].name}k{k}")
        ref_id = cand["ref_id"]
        if ref_id is None or ref_id in staged_refs:
            continue
        have = len(references.runs(f"{ref_id}|{pkey}"))
        need = max(0, repeats - have)
        staged_refs[ref_id] = (cand["source_nn"], need)
        for k in range(have, have + need):
            _stage_copy(cand["slot"], stage / f"R{ref_id[:12]}k{k}", code=cand["ref_code"])
    if any(stage.iterdir()):
        _run_nneval(stage, args, epoch)
    for ref_id, (source_nn, need) in staged_refs.items():
        if need:
            runs = [_accuracy(d) for d in sorted(stage.glob(f"R{ref_id[:12]}k*"))]
            references.extend(f"{ref_id}|{pkey}", source_nn, runs)
    for cand in candidates:
        gen_runs = [cand["stage1_accuracy"]] + [
            _accuracy(d) for d in sorted(stage.glob(f"G{cand['slot'].name}k*"))
        ]
        ref_runs = references.runs(f"{cand['ref_id']}|{pkey}") if cand["ref_id"] else []
        measured_ref = [r for r in ref_runs if r is not None]
        cand["gen_runs"], cand["ref_runs"] = gen_runs, ref_runs
        cand["ref_mean"] = sum(measured_ref) / len(measured_ref) if measured_ref else None
        if any(r is None for r in gen_runs) or len(gen_runs) < repeats:
            cand["decision"] = "remeasure_failed"
            continue
        cand["gen_mean"] = sum(gen_runs) / len(gen_runs)
        if not all(passes_floor(r, cand["task"], cand["dataset"]) for r in gen_runs):
            cand["decision"] = "below_lemur_floor_on_remeasure"
        elif cand["gen_mean"] <= cand["ref_db_accuracy"]:
            cand["decision"] = "not_above_reference_db_on_mean"
        elif cand["ref_mean"] is not None and cand["gen_mean"] <= cand["ref_mean"]:
            cand["decision"] = "not_above_reference_same_protocol"
        else:
            cand["decision"] = "successful"


# ---------------------------------------------------------------- LEMUR write

def write_to_lemur(successful: list[dict], args: Any, work_dir: Path) -> list[dict]:
    """Save the successful generations through nn-dataset (subprocess, one GPU job)."""
    if not successful:
        return []
    db_dir = work_dir / "lemur_write"
    shutil.rmtree(db_dir, ignore_errors=True)
    jobs = []
    for cand in successful:
        model_dir = db_dir / cand["slot"].name
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "new_nn.py").write_text(cand["code"], encoding="utf-8")
        jobs.append({
            "model_dir": str(model_dir), "task": cand["task"], "dataset": cand["dataset"],
            "metric": cand["metric"], "prm": cand["prm"], "prefix": args.nn_name_prefix,
        })
    spec, out = db_dir / "spec.json", db_dir / "result.json"
    spec.write_text(json.dumps(jobs, indent=1), encoding="utf-8")
    env = _eval_env(args)
    subprocess.run([sys.executable, "-m", "moe_cycle.lemur_writer", str(spec), str(out)],
                   check=True, env=env, cwd=str(Path(__file__).resolve().parent.parent))
    return json.loads(out.read_text(encoding="utf-8"))


# ---------------------------------------------------------------- driver

def harvest_successful_pairs(ctx: Any, args: Any, epoch_path: Path, epoch: int,
                             origin: dict[str, Any]) -> dict[str, Any]:
    """Screen, confirm and save one measured round's successful pairs."""
    from .experience import _prompt_config

    manifest_path = getattr(args, "lemur_pairs", None)
    if manifest_path is None or not getattr(args, "lemur_pairs_harvest", False):
        return {"enabled": False}
    started = time.monotonic()
    work_dir = Path(epoch_path) / "lemur_pairs"
    work_dir.mkdir(parents=True, exist_ok=True)
    conf = _prompt_config(args.test_prompt_config, args.conf_keys[0])
    candidates, outcomes = screen_round(epoch_path, conf, args, origin)
    references = ReferenceRuns(args.lemur_reference_runs or Path(manifest_path).with_name("reference_runs.json"))
    if candidates:
        confirm(candidates, args, epoch, work_dir, references)
    successful = [c for c in candidates if c.get("decision") == "successful"]
    written = write_to_lemur([c for c in successful if not c["existing_name"]], args, work_dir)
    by_dir = {Path(w["model_dir"]).name: w for w in written}
    for cand in successful:
        if cand["existing_name"]:
            by_dir[cand["slot"].name] = {"status": "saved", "name": cand["existing_name"],
                                         "accuracy": None, "existing": True}
    records = []
    for cand in candidates:
        if cand.get("decision") not in ("successful", "successful_already_in_lemur"):
            continue
        result = by_dir.get(cand["slot"].name, {})
        if result.get("status") == "duplicate" and result.get("name"):
            # The network is already in LEMUR, typically because another prompt
            # produced the same code earlier in this round and was just saved.
            # It is still a distinct confirmed (prompt -> network) pair: point it
            # at the existing row instead of dropping it, as for networks that
            # were already in LEMUR at screening time.
            result = {"status": "saved", "name": result["name"], "accuracy": None,
                      "existing": True}
        if result.get("existing"):
            cand["decision"] = "successful_already_in_lemur"
        if result.get("status") != "saved":
            cand["decision"] = f"lemur_{result.get('status', 'write_missing')}"
            cand["lemur_error"] = result.get("error")
            continue
        cand["gen_nn"] = result["name"]
        records.append({
            "key": f"{cand['source_nn']}:{cand['gen_id']}",
            "source_nn": cand["source_nn"],
            "ref_id": cand["ref_id"],
            "gen_nn": result["name"],
            "gen_id": cand["gen_id"],
            "task": cand["task"], "dataset": cand["dataset"], "metric": cand["metric"],
            "epoch": int(args.nn_train_epochs),
            "messages": cand["messages"],
            "ref_db_accuracy": cand["ref_db_accuracy"],
            "ref_runs": cand["ref_runs"], "ref_mean": cand["ref_mean"],
            "gen_runs": cand["gen_runs"], "gen_mean": cand["gen_mean"],
            "lemur_write_accuracy": result.get("accuracy"),
            "already_in_lemur": bool(result.get("existing")),
            "protocol": {"prm": cand["prm"], "key": protocol_key(args)},
            "origin": cand["origin"],
            "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    added = PairManifest(manifest_path).add(records)
    decisions = {c["slot"].name: c.get("decision") for c in candidates}
    for outcome in outcomes:
        if outcome["slot"] in decisions:
            outcome["status"] = decisions[outcome["slot"]]
            cand = next(c for c in candidates if c["slot"].name == outcome["slot"])
            outcome.update({k: cand.get(k) for k in ("gen_runs", "ref_runs", "gen_mean", "ref_mean",
                                                    "gen_nn", "lemur_error")})
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome["status"]] = counts.get(outcome["status"], 0) + 1
    report = {
        "origin": origin, "slots": len(outcomes), "candidates": len(candidates),
        "successful_saved": len(records), "manifest_added": added, "counts": counts,
        "new_in_lemur": sum(1 for r in records if not r["already_in_lemur"]),
        "seconds": round(time.monotonic() - started, 1), "outcomes": outcomes,
    }
    (work_dir / REPORT_NAME).write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    print(f"[LEMUR-PAIRS] {epoch_path}: {len(records)} successful pair(s) saved to LEMUR "
          f"of {len(outcomes)} slots; {counts}", flush=True)
    return {k: v for k, v in report.items() if k != "outcomes"}


def load_tuning_records(manifest_path: Path) -> list[dict[str, Any]]:
    """Manifest pairs as tuning records; the generated code is read from LEMUR."""
    records = []
    for pair in PairManifest(manifest_path).load():
        code = lemur_code(pair["gen_nn"])
        if code is None:
            print(f"[LEMUR-PAIRS] {pair['gen_nn']} is not in LEMUR; pair skipped")
            continue
        records.append({
            "key": pair["key"],
            "source_nn": pair["source_nn"],
            "messages": pair["messages"],
            "completion": f"<nn>\n{code.strip()}\n</nn>",
            "accuracy": pair["gen_mean"],
            "baseline_accuracy": pair["ref_db_accuracy"],
        })
    return records


def add_lemur_pair_arguments(parser: Any) -> None:
    group = parser.add_argument_group("successful pairs in LEMUR")
    group.add_argument("--lemur-pairs", type=Path,
                       help="Manifest (JSONL) of successful reference->generated pairs saved to "
                       "LEMUR; when given, gate tuning draws from these pairs instead of "
                       "--experience-file (mix fraction: --experience-mix)")
    group.add_argument("--lemur-pairs-harvest", action="store_true",
                       help="After each harvest/measure round, confirm successful pairs, save them "
                       "to LEMUR through nn-dataset and append them to the manifest")
    group.add_argument("--lemur-pairs-repeats", type=int, default=3,
                       help="Measurements per generated model and per reference (stage-1 included)")
    group.add_argument("--lemur-reference-runs", type=Path, default=None,
                       help="Cache of reference re-measurements (default: next to the manifest)")
