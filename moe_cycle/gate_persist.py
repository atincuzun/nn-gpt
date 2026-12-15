"""Gate persistence with promotion by confirmation, seed lists, and resume.

Persistence (``--gate-persist``): after each outer cycle the cycle's best gate
is re-measured ``--gate-confirm-repeats`` times with new seeds (random seeds
are repeats, not conditions); it is promoted only if its mean score beats the
current persisted gate's mean. The initial persisted gate is the original
router (the baseline gate: native weights in ``self.base``, retrained like any
candidate), measured the same number of times at the start.

* ``design``: the LLM designs under the persisted gate (it is installed while
  proposing and during proposer SFT); new gates start from the native router.
* ``stack``:  as ``design``, and new gates inherit the persisted gate's trained
  weights (carry-forward). The start gate becomes a measurement condition
  (``ctx.start_gate_identity``), not matched when pairing.

State lives in ``<gate_store>/persisted_gate.json`` and the persisted gate's
code + weights are copied to ``<run>/persisted_gate/`` (the improved LLM's
router, loadable with ``--gate-spec file:... --gate-weights ...``).

Resume: a restarted run (gatex retries crashed arms with the same store)
counts finished candidates, finished seeds and finished cycle boundaries from
the store instead of starting over.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PERSIST_FILE = "persisted_gate.json"
PROGRESS_FILE = "outer_progress.json"
BASELINE_NAME = "00-baseline-native"


# ---------------------------------------------------------------- seed entries

#: The original router architecture as a gate that satisfies the LEMUR gate
#: contract (the catalog template without any added branch): a single linear
#: projection that receives the native router weights, trained like every gate.
#: (gate_prompt.BASELINE_GATE_CODE is the prompt's contract example and has no
#: train_setup/learn, so it is rejected as a measurable gate.)
BASELINE_GATE_SOURCE = '''import torch
import torch.nn as nn


def supported_hyperparameters():
    """Hyperparameters accepted by this routing gate."""
    return {"lr", "momentum"}


class Net(nn.Module):
    """The original router architecture: one linear projection (native weights)."""

    def __init__(self, model_dim: int, num_experts: int):
        super().__init__()
        self.base = nn.Linear(model_dim, num_experts, bias=False)

    def train_setup(self, prm):
        """Build the optimizer for gate-specific routing training."""
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=float(prm.get("lr", 1e-3)),
            momentum=float(prm.get("momentum", 0.9)),
        )
        self.criterion = nn.MSELoss()
        self.device = next(self.parameters()).device

    def learn(self, train_data):
        """Train on (hidden_states, target_logits) routing pairs."""
        self.train()
        total_loss = 0.0
        total = 0
        for hidden_states, target_logits in train_data:
            hidden_states = hidden_states.to(self.device)
            target_logits = target_logits.to(self.device)
            self.optimizer.zero_grad()
            loss = self.criterion(self(hidden_states), target_logits)
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.detach()) * len(hidden_states)
            total += len(hidden_states)
        return 0.0, total_loss / max(total, 1)

    def forward(self, x):
        return self.base(x)
'''


def baseline_gate_source() -> str:
    return BASELINE_GATE_SOURCE


def resolve_seed_entries(args) -> list[tuple[str, str]]:
    """(name, source) of the seed gates of this run, in order.

    ``--gate-seed-list`` entries: ``baseline``, a catalog index, a catalog
    name, or the path of a gate file (named after the file; a LEMUR
    conditions header is removed); without it the catalog in its order
    (legacy behaviour).
    """
    from .gate_catalog import GATE_CATALOG

    names = [name for name, _ in GATE_CATALOG]
    requested = getattr(args, "gate_seed_list", None)
    if not requested:
        return list(GATE_CATALOG)
    entries = []
    for item in requested:
        item = str(item)
        if item == "baseline":
            entries.append((BASELINE_NAME, baseline_gate_source()))
        elif item.isdigit():
            entries.append(GATE_CATALOG[int(item) % len(GATE_CATALOG)])
        elif item in names:
            entries.append(GATE_CATALOG[names.index(item)])
        elif item.endswith(".py") and Path(item).is_file():
            from .gate_lemur import strip_conditions_header

            code = strip_conditions_header(Path(item).read_text(encoding="utf-8"))
            entries.append((Path(item).stem, code.rstrip() + "\n"))
        else:
            raise ValueError(f"unknown --gate-seed-list entry {item!r}")
    return entries


def add_gate_persist_arguments(parser) -> None:
    group = parser.add_argument_group("gate seeds and resume")
    group.add_argument(
        "--gate-seed-list",
        nargs="*",
        default=None,
        help="Seed gates of this run instead of the catalog order: 'baseline' (the "
        "original router architecture), catalog indices, or catalog names. Used with "
        "--gate-catalog-candidates N to score exactly these gates.",
    )


# ---------------------------------------------------------------- store scan

def _records(gate_root: Path) -> list[dict]:
    records = []
    for path in Path(gate_root).glob("*/record.json"):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return records


def finished_records(gate_root: Path) -> list[dict]:
    return [r for r in _records(gate_root) if not r.get("running")]


def resume_counts(gate_root: Path) -> dict:
    """What a restarted outer search has already done in this store."""
    done = finished_records(gate_root)
    main = [r for r in done if r.get("kind") in ("seed", "llm", "pool")]
    return {
        "candidates": len(main),
        "seed_names": {r.get("seed_name") for r in done if r.get("kind") == "seed" and r.get("seed_name")},
    }


def load_progress(gate_root: Path) -> dict:
    path = Path(gate_root) / PROGRESS_FILE
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    return {"boundaries_done": [], "sft_batches": 0}


def save_progress(gate_root: Path, progress: dict) -> None:
    path = Path(gate_root) / PROGRESS_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------- persisted state

def load_state(gate_root: Path) -> dict | None:
    path = Path(gate_root) / PERSIST_FILE
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def save_state(gate_root: Path, state: dict) -> None:
    path = Path(gate_root) / PERSIST_FILE
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def persisted_gate_id(gate_root: Path) -> int | None:
    """Local store id of the persisted gate; None = the original router."""
    state = load_state(gate_root)
    return None if state is None else state.get("gate_id")


def _weights_digest(weights_dir: Path) -> str:
    digest = hashlib.sha1()
    for path in sorted(Path(weights_dir).glob("*")):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def apply_state(ctx) -> None:
    """Point the run at the persisted gate (start condition under stack)."""
    state = load_state(ctx.gate_root)
    ctx.start_gate_identity = None
    if state is not None and state.get("gate_id") is not None and \
            getattr(ctx.args, "gate_persist", "none") == "stack":
        ctx.start_gate_identity = state.get("identity")


def configure_args(args) -> None:
    """Map --gate-persist onto the existing author / carry-forward machinery."""
    mode = getattr(args, "gate_persist", "none")
    if mode == "none":
        return
    if getattr(args, "gate_carry_forward", None) not in (None, "persisted"):
        raise ValueError("--gate-persist replaces --gate-carry-forward; do not combine them")
    if getattr(args, "gate_author", "native") not in ("native", "persisted"):
        raise ValueError("--gate-persist replaces --gate-author; do not combine them")
    if not getattr(args, "gate_outer_search", False):
        raise ValueError("--gate-persist requires --gate-outer-search")
    args.gate_author = "persisted"
    args.gate_carry_forward = "persisted" if mode == "stack" else None


# ---------------------------------------------------------------- scores

def _score(record: dict | None) -> float:
    """A measurement's score; a failed or unmeasured one counts as 0."""
    if not record or record.get("failure"):
        return 0.0
    value = (record.get("score") or {}).get("accuracy")
    return float(value) if isinstance(value, (int, float)) else 0.0


def _record_by_id(gate_root: Path, gate_id: int) -> dict | None:
    for record in _records(gate_root):
        if record.get("gate_id") == gate_id:
            return record
    return None


def _measure_repeats(ctx, run_candidate, seen_hashes, *, source_gate_id: int | None,
                     repeats: int, label: str) -> list[float]:
    """Re-measure one gate ``repeats`` times with new seeds; return the scores."""
    from .gate_store import next_gate_id

    args = ctx.args
    base_seed, base_eval_seed = args.seed, args.gate_eval_seed
    scores = []
    for repeat in range(1, repeats + 1):
        args.seed = base_seed + 1000 * repeat
        args.gate_eval_seed = (base_eval_seed or 0) + 1000 * repeat
        try:
            gate_id = next_gate_id(ctx.gate_root)
            run_candidate(ctx, gate_id, seen_hashes, confirm_of=source_gate_id, confirm_repeat=repeat)
            scores.append(_score(_record_by_id(ctx.gate_root, gate_id)))
        finally:
            args.seed, args.gate_eval_seed = base_seed, base_eval_seed
        print(f"[GATE PERSIST] {label}: repeat {repeat}/{repeats} score {scores[-1]:.4f}", flush=True)
    return scores


def ensure_incumbent(ctx, run_candidate, seen_hashes) -> dict:
    """The initial persisted gate is the original router, measured 1 + repeats times."""
    state = load_state(ctx.gate_root)
    if state is not None:
        return state
    from .gate_store import next_gate_id

    repeats = int(getattr(ctx.args, "gate_confirm_repeats", 2))
    print(f"[GATE PERSIST] measuring the original router (baseline gate) {1 + repeats} times "
          "as the initial persisted gate", flush=True)
    gate_id = next_gate_id(ctx.gate_root)
    run_candidate(ctx, gate_id, seen_hashes, baseline=True)
    first = _record_by_id(ctx.gate_root, gate_id)
    scores = [_score(first)] + _measure_repeats(ctx, run_candidate, seen_hashes, source_gate_id=gate_id,
                                                repeats=repeats, label="original router")
    state = {
        "gate_id": None, "name": "original router (baseline gate)", "baseline_gate_id": gate_id,
        "scores": scores, "mean": sum(scores) / len(scores), "identity": None,
        "promoted_after_cycle": None, "history": [],
        "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    save_state(ctx.gate_root, state)
    print(f"[GATE PERSIST] original router mean score {state['mean']:.4f} over {len(scores)}", flush=True)
    return state


def promote_after_cycle(ctx, run_candidate, seen_hashes, cycle: int) -> dict:
    """Confirm the cycle's best gate and promote it if it beats the persisted gate."""
    from .gate_store import latest_trained_checkpoint

    state = load_state(ctx.gate_root) or {}
    candidates = [
        r for r in finished_records(ctx.gate_root)
        if r.get("kind") in ("llm", "pool", "seed") and r.get("outer_cycle") == cycle and not r.get("failure")
        and isinstance((r.get("score") or {}).get("accuracy"), float)
    ]
    if not candidates:
        print(f"[GATE PERSIST] cycle {cycle}: no measured gate design; persisted gate unchanged", flush=True)
        return {"cycle": cycle, "promoted": False, "reason": "no measured design"}
    best = max(candidates, key=_score)
    repeats = int(getattr(ctx.args, "gate_confirm_repeats", 2))
    scores = [_score(best)] + _measure_repeats(ctx, run_candidate, seen_hashes, source_gate_id=best["gate_id"],
                                               repeats=repeats, label=f"cycle {cycle} best gate {best['gate_id']:03d}")
    mean = sum(scores) / len(scores)
    incumbent = state.get("mean", 0.0)
    outcome = {"cycle": cycle, "candidate_gate_id": best["gate_id"], "candidate_scores": scores,
               "candidate_mean": mean, "incumbent_mean": incumbent,
               # strictly better; a tie (incl. float rounding) keeps the incumbent
               "promoted": mean > incumbent + 1e-9}
    print(f"[GATE PERSIST] cycle {cycle}: gate {best['gate_id']:03d} mean {mean:.4f} over {len(scores)} "
          f"vs persisted {incumbent:.4f} -> {'PROMOTED' if outcome['promoted'] else 'kept the persisted gate'}",
          flush=True)
    if outcome["promoted"]:
        from .gate_store import gate_dir

        source_dir = gate_dir(ctx.gate_root, best["gate_id"])
        weights = latest_trained_checkpoint(ctx.gate_root, best["gate_id"])
        code = (source_dir / "gate.py").read_text(encoding="utf-8")
        code_hash = hashlib.md5("".join(code.split()).encode()).hexdigest()
        identity = f"inherit:{code_hash[:16]}:{_weights_digest(weights)[:12]}" if weights else None
        history = list(state.get("history") or [])
        if state:
            history.append({k: v for k, v in state.items() if k != "history"})
        state = {
            "gate_id": best["gate_id"], "name": source_dir.name, "scores": scores, "mean": mean,
            "identity": identity, "weights": str(weights) if weights else None,
            "promoted_after_cycle": cycle, "history": history,
            "updated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        save_state(ctx.gate_root, state)
        export = Path(ctx.run_root) / "persisted_gate"
        if export.exists():
            shutil.rmtree(export)
        export.mkdir(parents=True)
        shutil.copy2(source_dir / "gate.py", export / "gate.py")
        if weights:
            shutil.copytree(weights, export / "weights")
        (export / "state.json").write_text(json.dumps(state, indent=2, default=str), encoding="utf-8")
        apply_state(ctx)
    else:
        state.setdefault("rejected", []).append(outcome)
        save_state(ctx.gate_root, state)
    return outcome
