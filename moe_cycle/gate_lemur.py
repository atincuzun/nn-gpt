"""Gate data in LEMUR: scoring conditions, saving scored gates, pulling gate pairs.

The gate loop mirrors nn-gpt's CV improvement loop: gate statistics live in
the LEMUR database (task ``moe-gate``) and the proposer is tuned on
(lower -> higher) gate pairs pulled from it, not from a run's local folder.
This module holds the gate-specific pieces; each one names the pipeline
function it reuses so it can be merged into the pipeline later:

* saving: nn-dataset's ``save_nn`` (the write layer ``publish_gates_to_lemur.py``
  already used) behind nn-dataset's own save rule ``good()``
  (``lemur_pairs.passes_floor``), so a gate is stored exactly when a CV model
  with the same accuracy would be;
* pulling pairs: the query NNGenPrompt's wide mode runs (``lemur.data`` with the
  ``JoinConf`` built by ``NNGenPrompt._build_sql_conf``), configured by a
  prompt-config entry (``ab/gpt/conf/prompt/train/Gate_improve.json``).
  Formatting stays in ``gate_prompt.gate_sft_examples`` so training prompts are
  byte-identical to proposal prompts;
* scoring conditions: a gate's score is a fact about the gate *and* the
  setting it was measured in (the LLM that writes CV models through it, how
  many CV models, epochs, ...). The conditions are stored three ways: as a
  comment block at the top of the stored gate code (``conditions_header``),
  as a fingerprint in the stat's prm, and as the full JSON in prm. LEMUR's
  join can only match task/dataset/metric/epoch today, so pairs are
  additionally restricted to equal condition fingerprints after the query.

Scoring adapters (``--gate-scoring-adapters``): the same LLM designs gates and
writes the CV models that score them. With ``off`` (default) the proposer's
outer-loop LoRA is disabled for everything that measures a gate (install
check, gate training, CV generation), so every score is taken by the same
frozen writer and stays comparable as the proposer improves. With ``frozen``
the proposer adapter stays active (not trained) while gates are measured, so
the scorer is the current proposer and each SFT batch starts new conditions;
pairs then match on every condition except the scorer (``pairing_key``).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GATE_TASK = "moe-gate"
GATE_METRIC = "acc"
GATE_NN_PREFIX = "gate-"
CONDITIONS_FORMAT = "moe-gate-conditions/v1"
HEADER_BEGIN = "# ==== LEMUR moe-gate measurement conditions (generated; not part of the architecture) ===="
HEADER_END = "# ==== end of measurement conditions ===="
DEFAULT_PROMPT_CONFIG = Path(__file__).resolve().parent.parent / "ab" / "gpt" / "conf" / "prompt" / "train" / "Gate_improve.json"
DEFAULT_PROMPT_KEY = "improve_moe_gate"


def add_gate_lemur_arguments(parser) -> None:
    group = parser.add_argument_group("gate data in LEMUR")
    group.add_argument(
        "--gate-scoring-adapters",
        choices=("off", "frozen"),
        default="off",
        help="Proposer (outer-loop) LoRA while a gate is measured. 'off' (default): "
        "disabled for install check, gate training and CV generation, so every gate is "
        "scored by the same frozen LLM and scores stay comparable across proposer SFT "
        "batches. 'frozen': kept active (not trained) while measuring; the scorer is the "
        "current proposer and each SFT batch starts new measurement conditions.",
    )
    group.add_argument(
        "--gate-score-objective",
        choices=("mean", "yield"),
        default=None,
        help="Gate score: 'yield' = mean CV accuracy with failed attempts counted as 0; "
        "'mean' = mean over measured CV models only. Default: NNGPT_GATE_SCORE "
        "environment variable, else 'mean'.",
    )
    group.add_argument(
        "--gate-lemur-save",
        action="store_true",
        help="Save every scored gate into the LEMUR database (task moe-gate) through "
        "nn-dataset's save_nn, if its score passes nn-dataset's save rule good() "
        "for the CV dataset. The stored code carries the measurement conditions as a "
        "comment block.",
    )
    group.add_argument(
        "--gate-pairs-source",
        choices=("store", "lemur"),
        default="store",
        help="Where proposer SFT pairs come from: 'store' = this run's gate store "
        "(legacy); 'lemur' = the LEMUR database through NNGenPrompt's query, restricted "
        "to gates measured under the current conditions.",
    )
    group.add_argument(
        "--gate-lemur-sources",
        nargs="*",
        default=None,
        help="Only use LEMUR gates measured by runs whose output path contains one of "
        "these strings (e.g. 'q3/bank q3/loop_off'), so arms compared with each other "
        "train on the same data. Default: every run.",
    )
    group.add_argument(
        "--gate-persist",
        choices=("none", "design", "stack"),
        default="none",
        help="Gate persistence in the outer loop. 'none': the LLM keeps its original "
        "router while designing and every new gate starts from a copy of it. 'design': "
        "after each cycle the confirmed best gate is promoted; the LLM designs the next "
        "cycle with the promoted gate installed (new gates still start from the original "
        "router, so scores stay comparable). 'stack': as 'design', and new gates also "
        "inherit the promoted gate's trained weights (improvements stack; pairs are then "
        "matched on every condition except the start gate).",
    )
    group.add_argument(
        "--gate-confirm-repeats",
        type=int,
        default=2,
        help="With --gate-persist: extra inner-loop measurements (new seeds) of a cycle's "
        "best gate before it may be promoted; promotion needs a higher mean score than "
        "the current persisted gate.",
    )
    group.add_argument(
        "--gate-sft-at-start",
        action="store_true",
        help="With --gate-outer-sft: run one proposer SFT batch before the first "
        "candidate (on the pairs already available, e.g. a LEMUR gate bank).",
    )
    group.add_argument("--gate-lemur-prompt-config", type=Path, default=DEFAULT_PROMPT_CONFIG,
                       help="Prompt config whose entry drives the LEMUR gate-pair query")
    group.add_argument("--gate-lemur-prompt-key", default=DEFAULT_PROMPT_KEY)


def apply_score_objective(args) -> str:
    """Make --gate-score-objective the single source for gate_store's score."""
    choice = getattr(args, "gate_score_objective", None)
    if choice is None:
        choice = "yield" if os.environ.get("NNGPT_GATE_SCORE", "") == "yield" else "mean"
    os.environ["NNGPT_GATE_SCORE"] = "yield" if choice == "yield" else "mean"
    args.gate_score_objective = choice
    return choice


# ---------------------------------------------------------------- scoring LLM

def _proposer_attached(model) -> bool:
    return getattr(model, "peft_config", None) is not None and hasattr(model, "disable_adapter")


@contextlib.contextmanager
def scoring_context(ctx):
    """Everything that measures a gate runs inside this context.

    ``off`` disables the proposer adapter (PEFT ``disable_adapter``) so the
    measuring LLM is the frozen base; ``frozen`` leaves it active.
    """
    model = ctx.session.model
    if getattr(ctx.args, "gate_scoring_adapters", "off") == "off" and _proposer_attached(model):
        with model.disable_adapter():
            yield
    else:
        yield


def scorer_version(ctx) -> str:
    """Identity of the LLM that measures gates (part of the conditions)."""
    if getattr(ctx.args, "gate_scoring_adapters", "off") == "off":
        return getattr(ctx, "base_version", None) or "base"
    return getattr(ctx, "llm_version", "base")


# ---------------------------------------------------------------- conditions

def _file_identity(path: str | os.PathLike | None) -> dict | None:
    if not path:
        return None
    path = Path(path)
    if not path.is_file():
        return {"name": path.name, "sha1": None}
    return {"name": path.name, "sha1": hashlib.sha1(path.read_bytes()).hexdigest()}


def _base_model_identity(model_path: str | None) -> dict:
    identity = {"path": str(model_path) if model_path else None}
    if model_path:
        lineage = Path(model_path) / "MERGED_FROM.txt"
        if lineage.is_file():
            identity["lineage_sha1"] = hashlib.sha1(lineage.read_bytes()).hexdigest()
        index = Path(model_path) / "model.safetensors.index.json"
        if index.is_file():
            identity["weights_index_sha1"] = hashlib.sha1(index.read_bytes()).hexdigest()
    return identity


def measurement_conditions(ctx) -> dict:
    """Everything a gate's score depends on, and nothing that does not.

    Deterministic for one setting: no results, timestamps, run paths or gate
    ids, so re-measuring the same gate in the same setting yields the same
    stored code (same LEMUR nn row, one more stat row). Random seeds are not
    conditions: like nn-dataset, which stores no seed and keeps many runs of a
    CV model as stat rows, each measurement is one random sample (its seeds go
    to prm). Library versions are kept out too (prm), so a patch upgrade does
    not split the data.
    """
    args = ctx.args
    env = os.environ
    conditions = {
        "format": CONDITIONS_FORMAT,
        "base_model": _base_model_identity(getattr(args, "model", None)),
        "adapter": getattr(args, "adapter", None),
        "quantization": {
            "load_in_4bit": bool(getattr(args, "load_in_4bit", False)),
            "load_in_8bit": bool(getattr(args, "load_in_8bit", False)),
            "gate_expert_quant": getattr(args, "gate_expert_quant", None),
            "dtype": getattr(args, "dtype", None),
        },
        "scoring_llm": {
            "proposer_adapters": getattr(args, "gate_scoring_adapters", "off"),
            "version": scorer_version(ctx),
        },
        "router": {
            "layers": getattr(args, "layers", None),
            "router_top_k": getattr(args, "router_top_k", None),
            # Where a measured gate starts: a copy of the native router, or the
            # trained weights of a persisted gate it inherits (--gate-persist stack).
            "init": (getattr(ctx, "start_gate_identity", None)
                     or ("random" if getattr(args, "gate_random_init", False) else "native-copy")),
            "init_noise_scale": getattr(args, "gate_init_noise_scale", None),
        },
        "router_training": {
            "inner_epochs": getattr(args, "epochs", None),
            "steps": getattr(args, "gate_train_steps", None),
            # No learning rate here: like a CV model's lr in nn-dataset, the gate's
            # lr and momentum are its own hyperparameters, stored as the stat row's
            # prm (gate_hparams.py), not a condition of the measurement.
            "progressive_unfreeze_descending": getattr(args, "progressive_unfreeze_descending", None),
            "measure_after_training": bool(getattr(args, "measure_after_training", False)),
            "data": {
                "train_prompt_config": getattr(args, "train_prompt_config", None),
                "conf_keys": getattr(args, "conf_keys", None),
                "max_prompts": getattr(args, "max_prompts", None),
                "max_length": getattr(args, "max_length", None),
                "lemur_pairs": _file_identity(getattr(args, "lemur_pairs", None)),
                "experience_mix": getattr(args, "experience_mix", None),
                "experience_max_passes": getattr(args, "experience_max_passes", None),
            },
        },
        "cv_assessment": {
            "attempts": getattr(args, "test_nn", None),
            # A fixed external prompt list is a condition; nn-gpt's per-run random
            # draw from LEMUR is a random sample (like seeds), so only the
            # procedure is recorded and gates from different runs still pair.
            "prompt_set": (_file_identity(env.get("NNGPT_SEED_FILE"))
                           if env.get("NNGPT_SEED_FILE_EXTERNAL", "").strip().lower()
                           not in ("", "0", "false", "no", "off", "none")
                           else {"selection": "lemur-random-per-run"}),
            "pinned_seed_prompts": bool(getattr(args, "pinned_seed_prompts", False)),
            "test_prompt_config": getattr(args, "test_prompt_config", None),
            "sampling": {
                "temperature": getattr(args, "temperature", None),
                "top_k": getattr(args, "top_k", None),
                "top_p": getattr(args, "top_p", None),
                "max_new_tokens": getattr(args, "generation_max_new_tokens", None),
            },
        },
        "cv_training": {
            "task": "img-classification",
            "dataset": getattr(args, "dataset", None),
            "metric": GATE_METRIC,
            "epochs": getattr(args, "nn_train_epochs", None),
            "fixed_hyperparameters": getattr(args, "fixed_eval_hyperparameters", None),
            "eval_env": {key: env[key] for key in sorted(env)
                         if key.startswith(("NNGPT_EVAL_", "NNGPT_FIXED_EVAL"))},
        },
        "score": {
            "objective": getattr(args, "gate_score_objective", None) or "mean",
            "save_rule": "nn-dataset good(): score > 1.2 x MINIMUM_ACCURACY of the CV dataset",
        },
    }
    # Keep the existing bank fingerprint for unrestricted runs, but distinguish
    # restricted runs from older ones whose runtime defaults erased the filter.
    from .context import _prompt_training_prefixes

    prefixes = _prompt_training_prefixes(args)
    if prefixes:
        conditions["router_training"]["data"]["nn_prefixes"] = list(prefixes)
    # Float32 master weights (--gate-master-weights fp32) train a gate differently from
    # AdamW on its bf16 parameters, which every row before 18 Dec 2026 used: a condition.
    # Left out for 'none', so such runs keep the fingerprint of the earlier rows.
    if getattr(args, "gate_master_weights", "none") == "fp32":
        conditions["router_training"]["master_weights"] = "fp32"
    return conditions


def conditions_fingerprint(conditions: dict) -> str:
    return hashlib.sha256(json.dumps(conditions, sort_keys=True, default=str).encode()).hexdigest()


def fingerprint_excluding(conditions: dict, paths) -> str:
    """Fingerprint with some (nested) conditions removed, e.g. ("router", "init")."""
    import copy

    reduced = copy.deepcopy(conditions)
    for path in paths:
        node = reduced
        for key in path[:-1]:
            node = node.get(key, {}) if isinstance(node, dict) else {}
        if isinstance(node, dict):
            node.pop(path[-1], None)
    return conditions_fingerprint(reduced)


def fingerprint_without_scorer(conditions: dict) -> str:
    return fingerprint_excluding(conditions, [("scoring_llm",)])


#: Conditions a scoring mode deliberately does not match on, and the prm field
#: holding the matching fingerprint. Every saved gate stores all four, so any
#: mode can pair with data measured under any other mode where that is meant.
SCORER = ("scoring_llm",)
START = ("router", "init")
PAIRING_FIELDS = {
    (): "gate_conditions_fingerprint",
    (SCORER,): "gate_conditions_fingerprint_without_scorer",
    (START,): "gate_conditions_fingerprint_without_start",
    (SCORER, START): "gate_conditions_fingerprint_without_scorer_start",
}


def pairing_fingerprints(conditions: dict) -> dict:
    return {field: fingerprint_excluding(conditions, list(paths)) if paths else conditions_fingerprint(conditions)
            for paths, field in PAIRING_FIELDS.items()}


def pairing_key(ctx) -> tuple[str, str]:
    """(prm field, value) that pairs must share under the current modes.

    ``--gate-scoring-adapters frozen``: the scorer changes with every SFT batch,
    so it is not matched (strict matching would leave no pairs).
    ``--gate-persist stack``: new gates start from the persisted gate, which
    changes at every promotion, so the start gate is not matched.
    """
    paths = tuple(_excluded_paths(ctx))
    conditions = measurement_conditions(ctx)
    value = fingerprint_excluding(conditions, list(paths)) if paths else conditions_fingerprint(conditions)
    return PAIRING_FIELDS[paths], value


def _excluded_paths(ctx) -> list:
    excluded = []
    if getattr(ctx.args, "gate_scoring_adapters", "off") == "frozen":
        excluded.append(SCORER)
    if getattr(ctx.args, "gate_persist", "none") == "stack":
        excluded.append(START)
    return excluded


#: Conditions that do not split the gate data. The number of CV models a gate is
#: assessed with sets how precise its score is, not what the score measures (the
#: expected mean CV accuracy), as nn-dataset keeps several runs of one CV model as
#: stat rows of that model. Rows are matched on their stored full conditions
#: (prm ``gate_conditions``) without these, so gates assessed with 40 and with 100
#: CV models pair with each other and appear in each other's prompts.
#: The gate learning rate is the gate's own hyperparameter (prm), not a condition
#: (gate_hparams.py); rows saved before that change still carry it in their stored
#: conditions, so matching leaves it out: the runs of one gate at different learning
#: rates are runs of one gate, as nn-dataset keeps a CV model's runs with different prm.
POOLED = (("cv_assessment", "attempts"), ("router_training", "learning_rate"))


def row_matcher(ctx):
    """Predicate on a LEMUR row's prm: measured under the current conditions."""
    field, key = pairing_key(ctx)
    paths = [*_excluded_paths(ctx), *POOLED]
    pooled_key = fingerprint_excluding(measurement_conditions(ctx), paths)

    def matches(prm: dict) -> bool:
        stored = _prm(prm.get("gate_conditions"))
        if stored:
            return fingerprint_excluding(stored, paths) == pooled_key
        return prm.get(field) == key  # a row saved without its full conditions

    return matches


def _lemur_sources(ctx):
    """No run filter: the LoRA learns from every gate in LEMUR, as nn-gpt learns from
    all of LEMUR; Gate_improve.json's nn_prefixes and equal conditions are the only
    filters. A --gate-lemur-sources given by an older command is ignored (once noted)."""
    given = getattr(ctx.args, "gate_lemur_sources", None)
    if given and not getattr(ctx, "_lemur_sources_noted", False):
        print(f"[GATE LEMUR] --gate-lemur-sources {given} is ignored: pairs come from every gate "
              "in LEMUR (prompt-config nn_prefixes, equal conditions)", flush=True)
        try:
            ctx._lemur_sources_noted = True
        except Exception:
            pass
    return None


def _from_allowed_source(prm: dict, sources) -> bool:
    if not sources:
        return True
    measurement = str(prm.get("gate_measurement") or "")
    return any(source in measurement for source in sources)


def conditions_header(conditions: dict) -> str:
    """Comment block stored at the top of the gate code in LEMUR.

    One ``# key: <json>`` line per top-level condition, so it is readable and
    parseable (``parse_conditions_header``), plus the fingerprint.
    """
    lines = [HEADER_BEGIN, f"# fingerprint: {conditions_fingerprint(conditions)}"]
    for key in conditions:
        lines.append(f"# {key}: {json.dumps(conditions[key], sort_keys=True, default=str)}")
    lines.append(HEADER_END)
    return "\n".join(lines) + "\n"


_HEADER_RE = re.compile(re.escape(HEADER_BEGIN) + r".*?" + re.escape(HEADER_END) + r"\n?", re.S)


def strip_conditions_header(code: str) -> str:
    """The architecture only: what prompts show and what the LLM learns to write."""
    return _HEADER_RE.sub("", code or "").lstrip("\n")


def parse_conditions_header(code: str) -> dict | None:
    match = _HEADER_RE.search(code or "")
    if not match:
        return None
    parsed: dict[str, Any] = {}
    for line in match.group(0).splitlines()[1:-1]:
        key, _, value = line[2:].partition(": ")
        try:
            parsed[key] = json.loads(value)
        except ValueError:
            parsed[key] = value
    return parsed


# ---------------------------------------------------------------- saving

def _versions() -> dict:
    versions = {}
    for module in ("torch", "transformers", "peft", "bitsandbytes", "trl"):
        try:
            versions[module] = __import__(module).__version__
        except Exception:  # noqa: BLE001 - informational only
            versions[module] = None
    try:
        from importlib.metadata import version

        versions["nn-dataset"] = version("nn-dataset")
    except Exception:  # noqa: BLE001
        versions["nn-dataset"] = None
    try:  # scores from different GPU types may differ slightly: record which one
        import torch

        versions["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        versions["cuda"] = torch.version.cuda
    except Exception:  # noqa: BLE001
        versions["gpu"] = None
    return versions


def lemur_gate_codes(prefixes: tuple[str, ...] = (GATE_NN_PREFIX,)) -> list[tuple[str, str]]:
    """(name, code) of every gate network in LEMUR, conditions header stripped.

    nn-gpt rejects a generated CV model whose architecture is already known
    (Tune: LEMUR identity, known uids, near-duplicates) before it costs any
    training; the gate loop does the same against every gate in LEMUR, whatever
    run or conditions produced it. ``lemur.data`` is cached per process, so the
    cache is cleared first: gates other runs saved since this process started
    count too.
    """
    from ab.nn import api as lemur

    try:
        lemur.data.cache_clear()
        frame = lemur.data(only_best_accuracy=True, task=GATE_TASK, nn_prefixes=tuple(prefixes))
    except Exception as exc:  # a missing database must not stop the search
        print(f"[GATE LEMUR] could not read the gates in LEMUR ({type(exc).__name__}: {exc})", flush=True)
        return []
    if frame is None or len(frame) == 0:
        return []
    out, seen = [], set()
    for _, row in frame.iterrows():
        name, code = row.get("nn"), row.get("nn_code")
        if isinstance(name, str) and isinstance(code, str) and name not in seen:
            seen.add(name)
            out.append((name, strip_conditions_header(code)))
    return out


def _slug(record: dict) -> str:
    """Name prefix from the architecture only, so every measurement of the same
    code (first score, confirmations, re-measures) lands on one LEMUR network."""
    from .gate_catalog import GATE_CATALOG
    from .gate_persist import BASELINE_NAME, baseline_gate_source
    from .gate_store import lemur_id

    identity = lemur_id(strip_conditions_header(record.get("gate_code") or ""))
    for name, source in [*GATE_CATALOG, (BASELINE_NAME, baseline_gate_source())]:
        if lemur_id(source) == identity:
            return re.sub(r"[^A-Za-z0-9_.-]+", "-", name)
    return "llm"


def save_scored_gate(ctx, record: dict) -> dict:
    """Store one scored gate in LEMUR, following nn-dataset's save rule.

    Returns a small status dict that is kept in the gate record. Gates that
    failed, produced no measured CV model, or have no CV model above nn-dataset's
    floor (accuracy > 1.2 x chance) are not saved. The floor is nn-dataset's rule for
    single CV models, so it is applied to the gate's CV models; a kept gate is stored
    with its full score, in which failed CV models count 0.
    """
    from .lemur_pairs import passes_floor

    if not getattr(ctx.args, "gate_lemur_save", False):
        return {"status": "disabled"}
    if record.get("failure") or not record.get("gate_code"):
        return {"status": "not_saved_failed"}
    score = record.get("score") or {}
    gate_yield = score.get("mean_of_epoch_yields")
    accuracy = score.get("accuracy")
    if not isinstance(accuracy, float) or not score.get("n_measured"):
        return {"status": "not_saved_unmeasured"}
    dataset = getattr(ctx.args, "dataset", "cifar-10")
    best_cv = score.get("mean_of_epoch_bests")
    if not isinstance(best_cv, (int, float)) or not passes_floor(float(best_cv), "img-classification", dataset):
        return {"status": "not_saved_no_cv_model_above_floor", "accuracy": accuracy,
                "best_cv_accuracy": best_cv}

    from .gate_hparams import default_hparams

    hparams = getattr(ctx, "gate_hparams", None) or default_hparams(ctx.args)
    conditions = measurement_conditions(ctx)
    fp = conditions_fingerprint(conditions)
    code = conditions_header(conditions) + strip_conditions_header(record["gate_code"]).rstrip() + "\n"
    from ab.nn.util.Util import uuid4
    from ab.nn.util.db.Write import save_nn

    name = f"{GATE_NN_PREFIX}{_slug(record)}-{uuid4(code)}"
    epochs = record.get("epochs") or []
    duration = int(sum(int(epoch.get("duration") or 0) for epoch in epochs))
    proposal = record.get("proposal") or {}
    fixed = getattr(ctx.args, "fixed_eval_hyperparameters", None) or {}
    measurement_id = f"{getattr(ctx, 'run_root', '')}|{record.get('gate_id')}|{record.get('created_at')}"
    prm = {
        "uid": uuid4(f"{name}:{measurement_id}"),
        "accuracy": float(accuracy),
        "duration": duration,
        "transform": fixed.get("transform") or "moe-gate",
        "batch": fixed.get("batch"),
        # the gate's training hyperparameters, as a CV model's prm (gate_hparams.py)
        "lr": hparams["lr"],
        "momentum": hparams["momentum"],
        **pairing_fingerprints(conditions),
        "gate_conditions": json.dumps(conditions, sort_keys=True, default=str),
        "gate_score_objective": score.get("objective"),
        "gate_yield": gate_yield,
        "gate_mean_of_valid": score.get("mean_of_epoch_means"),
        "gate_best": score.get("mean_of_epoch_bests"),
        "gate_success_rate": score.get("success_rate"),
        "gate_n_measured": score.get("n_measured"),
        "gate_n_attempted": score.get("n_attempted"),
        "gate_kind": record.get("kind"),
        "gate_seed_name": record.get("seed_name"),
        "gate_architecture_hash": record.get("structural_hash"),
        "gate_proposer_version": record.get("llm_version"),
        "gate_scorer_version": conditions["scoring_llm"]["version"],
        "gate_reference_gate_id": proposal.get("reference_gate_id"),
        "gate_reference_accuracy": proposal.get("reference_accuracy"),
        "gate_goal_accuracy": proposal.get("goal_accuracy"),
        "gate_rematch_of": record.get("rematch_for"),
        "gate_measurement": measurement_id,
        "gate_seed": getattr(ctx.args, "seed", None),
        "gate_eval_seed": getattr(ctx.args, "gate_eval_seed", None),
        "gate_versions": json.dumps(_versions(), sort_keys=True),
        "gate_stats": json.dumps(epochs, sort_keys=True, default=str),
    }
    prm = {key: value for key, value in prm.items() if value is not None}
    epoch = int(getattr(ctx.args, "nn_train_epochs", 1) or 1)
    saved = save_nn(code, GATE_TASK, dataset, GATE_METRIC, epoch, prm, force_name=name)
    print(f"[GATE LEMUR] saved gate {record.get('gate_id')} as {saved} "
          f"(score {accuracy:.4f}, conditions {fp[:12]})", flush=True)
    return {"status": "saved", "name": saved, "accuracy": accuracy, "conditions": fp}


# ---------------------------------------------------------------- pairs

def _prompt_entry(args) -> dict:
    path = Path(getattr(args, "gate_lemur_prompt_config", None) or DEFAULT_PROMPT_CONFIG)
    key = getattr(args, "gate_lemur_prompt_key", None) or DEFAULT_PROMPT_KEY
    entry = dict(json.loads(path.read_text(encoding="utf-8"))[key])
    if entry.get("dataset") is None:
        entry["dataset"] = getattr(args, "dataset", None)
    if entry.get("epoch") is None:
        entry["epoch"] = int(getattr(args, "nn_train_epochs", 1) or 1)
    return entry


def lemur_gate_rows(ctx) -> Any:
    """The pair query NNGenPrompt's wide mode runs, for the gate entry.

    Same call as ``NNGenPrompt._run_wide``: ``lemur.data`` with the
    ``JoinConf`` that ``NNGenPrompt._build_sql_conf`` builds from the entry's
    num_joint_nns / keep_same / no_repeat / improve.

    The join is restricted to the gates measured under the current conditions
    (``row_matcher``), with nn-dataset's own ``nn`` filter of ``lemur.data``,
    which ``Read.data`` applies to the rows before the join, so to both sides
    (Read.py: the filtered rows form the temporary table that ``join_nn_query``
    joins). nn-gpt gets comparable pairs from keep_same, because its conditions
    are table columns; gate conditions are prm values, which JoinConf cannot
    match. Without this filter every row's random better partner came from all
    gate rows in LEMUR, and once rows of other conditions outnumbered the
    current ones nearly every pair was dropped afterwards (18 Dec 2026: 2 pairs
    from 15 comparable fp32 gates next to 234 older rows).
    """
    from ab.nn import api as lemur

    from ab.gpt.util.prompt.NNGenPrompt import NNGenPrompt

    entry = _prompt_entry(ctx.args)
    query = dict(only_best_accuracy=False, task=entry.get("task"), dataset=entry.get("dataset"),
                 epoch=entry.get("epoch"),
                 nn_prefixes=tuple(entry.get("nn_prefixes") or (GATE_NN_PREFIX,)))
    rows = lemur.data(**query)
    if rows is None or len(rows) == 0 or "nn" not in rows.columns:
        return rows
    matches = row_matcher(ctx)
    sources = _lemur_sources(ctx)
    names = tuple(sorted({row["nn"] for _, row in rows.iterrows()
                          if matches(_prm(row.get("prm")))
                          and _from_allowed_source(_prm(row.get("prm")), sources)}))
    if not names:
        return rows.iloc[0:0]
    return lemur.data(**query, nn=names, sql=NNGenPrompt._build_sql_conf(entry, "wide"))


def _prm(value) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return {}
    return {}


def lemur_gate_pairs(ctx) -> list[dict]:
    """(lower -> higher) gate pairs from LEMUR measured under ``conditions``.

    The join already keeps task/dataset/metric/epoch equal and the second gate
    better; pairs whose two measurements were taken under different
    conditions, or that are the same architecture, are dropped. Codes are
    returned without the conditions header. Output matches
    ``gate_pairs.build_gate_pairs`` so ``gate_sft_examples`` formats it.
    """
    from .gate_hparams import hparams_from_prm
    from .gate_store import structural_hash

    matches = row_matcher(ctx)
    sources = _lemur_sources(ctx)
    data = lemur_gate_rows(ctx)
    pairs: list[dict] = []
    if data is None or len(data) == 0 or "nn_2" not in data.columns:
        return pairs
    for _, row in data.iterrows():
        if not isinstance(row.get("nn_2"), str):
            continue
        prm, prm_2 = _prm(row.get("prm")), _prm(row.get("prm_2"))
        if not (matches(prm) and matches(prm_2)):
            continue
        if not (_from_allowed_source(prm, sources) and _from_allowed_source(prm_2, sources)):
            continue
        lower = strip_conditions_header(row["nn_code"])
        higher = strip_conditions_header(row["nn_code_2"])
        try:
            if structural_hash(lower) == structural_hash(higher):
                continue
        except Exception:  # noqa: BLE001 - unparsable stored code is not a usable pair
            continue
        lower_acc, higher_acc = float(row["accuracy"]), float(row["accuracy_2"])
        if higher_acc <= lower_acc:
            continue
        pairs.append({
            "pair_id": f"{row['nn']}->{row['nn_2']}",
            "lower_gate_id": row["nn"],
            "higher_gate_id": row["nn_2"],
            "lower_source": lower,
            "higher_source": higher,
            "lower_accuracy": lower_acc,
            "higher_accuracy": higher_acc,
            # each side's training hyperparameters (prm), as train/NN_gen.json pairs them
            "lower_hparams": hparams_from_prm(prm),
            "higher_hparams": hparams_from_prm(prm_2),
            "accuracy_gap": higher_acc - lower_acc,
            "task": row.get("task"),
            "dataset": row.get("dataset"),
            "metric": row.get("metric"),
        })
    pairs.sort(key=lambda pair: -pair["accuracy_gap"])
    return pairs


def lemur_best_gate(ctx) -> dict | None:
    """Best gate stored in LEMUR under the current conditions (for proposal references)."""
    from ab.nn import api as lemur

    entry = _prompt_entry(ctx.args)
    matches = row_matcher(ctx)
    sources = _lemur_sources(ctx)
    data = lemur.data(only_best_accuracy=False, task=entry.get("task"), dataset=entry.get("dataset"),
                      epoch=entry.get("epoch"),
                      nn_prefixes=tuple(entry.get("nn_prefixes") or (GATE_NN_PREFIX,)))
    best = None
    for _, row in data.iterrows():
        prm = _prm(row.get("prm"))
        if not matches(prm) or not _from_allowed_source(prm, sources):
            continue
        if best is None or float(row["accuracy"]) > best["accuracy"]:
            from .gate_hparams import hparams_from_prm

            best = {"name": row["nn"], "accuracy": float(row["accuracy"]),
                    "code": strip_conditions_header(row["nn_code"]),
                    "hparams": hparams_from_prm(prm)}
    return best


def lemur_reference_gates(ctx) -> list[dict]:
    """All gates for proposal prompts, in random order, drawn as nn-gpt draws generation seeds.

    The same two steps as ``Tune.nn_gen`` (ab/gpt/util/tune/Tune.py:859) and
    ``Seed._fresh_draw`` (ab/gpt/util/eval/Seed.py:139): ``lemur.data(only_best_accuracy=True,
    ...)`` with the prompt config's task/dataset/epoch/nn_prefixes (each network at its best
    stat row), then ``data.groupby(by="nn").sample(n=1).sample(frac=1)``: one row per gate,
    shuffled. The gate-specific filter is equal measurement conditions (``row_matcher``).

    Each gate is represented by its best stat row, as ``only_best_accuracy=True``
    represents each network in nn-gpt, with that row's training hyperparameters
    (``hparams``, from its prm). Runs of one gate code stored under different
    names (names of rows saved before the hyperparameter change include the learning
    rate and the CV-model count) count as one gate, so a gate is not judged by a
    run with an unfavourable learning rate when a better run of it exists.
    """
    from ab.nn import api as lemur

    from .gate_hparams import hparams_from_prm
    from .gate_store import lemur_id

    entry = _prompt_entry(ctx.args)
    matches = row_matcher(ctx)
    sources = _lemur_sources(ctx)
    data = lemur.data(only_best_accuracy=True, task=entry.get("task"), dataset=entry.get("dataset"),
                      epoch=entry.get("epoch"),
                      nn_prefixes=tuple(entry.get("nn_prefixes") or (GATE_NN_PREFIX,)))
    if data is None or len(data) == 0:
        return []
    keep = [matches(prm) and _from_allowed_source(prm, sources)
            for prm in (_prm(value) for value in data["prm"])]
    data = data[keep]
    if data.empty:
        return []
    code_ids = [lemur_id(strip_conditions_header(code)) for code in data["nn_code"]]
    data = (data.assign(_gate_code_id=code_ids)
            .sort_values("accuracy", ascending=False, kind="stable")
            .drop_duplicates("_gate_code_id"))
    drawn = data.groupby(by="nn").sample(n=1).sample(frac=1)
    return [{"name": row["nn"], "accuracy": float(row["accuracy"]),
             "code": strip_conditions_header(row["nn_code"]),
             "hparams": hparams_from_prm(_prm(row["prm"]))} for _, row in drawn.iterrows()]


#: per run (id of its context): the current cycle's draw of reference gates
_REFERENCE_DRAWS: dict[int, dict] = {}


def next_reference_gate(ctx) -> dict | None:
    """Reference gate for the next proposal prompt: the next gate of this cycle's draw.

    nn-gpt draws its generation seeds once per cycle and gives each prompt one of
    them; here a cycle is one outer cycle (``ctx.outer_cycle``), so every cycle
    starts a fresh draw that includes the gates saved since. A cycle that needs more
    references than LEMUR holds gates continues with a fresh draw.
    """
    cycle = getattr(ctx, "outer_cycle", 0) or 0
    state = _REFERENCE_DRAWS.get(id(ctx))
    if state is None or state["cycle"] != cycle or not state["rows"]:
        state = {"cycle": cycle, "rows": lemur_reference_gates(ctx)}
        _REFERENCE_DRAWS[id(ctx)] = state
        print(f"[GATE LEMUR] cycle {cycle}: drew {len(state['rows'])} reference gate(s) from LEMUR "
              "in random order (as nn-gpt draws generation seeds)", flush=True)
    if not state["rows"]:
        return None
    return state["rows"].pop(0)


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
