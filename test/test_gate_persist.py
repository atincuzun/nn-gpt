"""Gate persistence (promotion by confirmation), seed lists and resume (CPU, fake inner loop)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from moe_cycle import gate_persist as gp
from moe_cycle.gate_catalog import GATE_CATALOG
from moe_cycle.gate_store import create_gate_entry, gate_dir


def _args(**extra):
    base = dict(gate_persist="design", gate_confirm_repeats=2, gate_outer_search=True,
                gate_author="native", gate_carry_forward=None, seed=42, gate_eval_seed=5234,
                gate_seed_list=None, gate_sft_every=3, gate_candidates=6, gate_catalog_candidates=0,
                gate_outer_sft=True, gate_sft_at_start=False, gate_scoring_adapters="off")
    base.update(extra)
    return SimpleNamespace(**base)


class FakeRunner:
    """Stands in for _run_candidate_once: writes a finished record with a score."""

    def __init__(self, root: Path, scores: dict):
        self.root, self.scores, self.calls = root, scores, []

    def __call__(self, ctx, gate_id, seen_hashes, *, seed=False, seed_entry=None, confirm_of=None,
                 confirm_repeat=None, baseline=False, rematch_for=None):
        if baseline:
            kind, key, source = "baseline", "baseline", gp.baseline_gate_source()
        elif confirm_of is not None:
            kind, key = "confirm", ("confirm", confirm_of, confirm_repeat)
            source = (gate_dir(self.root, confirm_of) / "gate.py").read_text()
        elif seed:
            kind, key, source = "seed", seed_entry[0], seed_entry[1]
        else:
            kind, key = "llm", ("llm", gate_id)
            source = f"class Net:\n    design = {gate_id}\n"
        entry = create_gate_entry(self.root, gate_id, source, kind=kind,
                                  seed_name=seed_entry[0] if seed_entry else None)
        (entry / "gate.py").write_text(source)
        weights = entry / "weights"
        weights.mkdir(exist_ok=True)
        (weights / "metadata.json").write_text("{}")
        (weights / "gate_weights.pt").write_bytes(f"w{gate_id}".encode())
        score = self.scores.get(key, 0.2)
        (entry / "record.json").write_text(json.dumps({
            "gate_id": gate_id, "kind": kind, "seed_name": seed_entry[0] if seed_entry else None,
            "outer_cycle": getattr(ctx, "outer_cycle", None), "confirm_of": confirm_of,
            "score": {"accuracy": score, "eligible": True}, "seeds": [ctx.args.seed, ctx.args.gate_eval_seed],
        }))
        self.calls.append((kind, gate_id, confirm_of, ctx.args.seed, ctx.args.gate_eval_seed))
        return []


def _ctx(tmp_path, args):
    root = tmp_path / "store"
    root.mkdir(exist_ok=True)
    return SimpleNamespace(args=args, gate_root=root, run_root=tmp_path / "run", outer_cycle=None,
                           start_gate_identity=None, llm_version="lora-x")


def test_seed_entries():
    assert gp.resolve_seed_entries(_args())[:2] == list(GATE_CATALOG[:2])
    entries = gp.resolve_seed_entries(_args(gate_seed_list=["baseline", "3", GATE_CATALOG[10][0]]))
    assert [e[0] for e in entries] == [gp.BASELINE_NAME, GATE_CATALOG[3][0], GATE_CATALOG[10][0]]
    with pytest.raises(ValueError):
        gp.resolve_seed_entries(_args(gate_seed_list=["nope"]))


def test_configure_args_maps_onto_author_and_carry():
    design, stack, none = _args(), _args(gate_persist="stack"), _args(gate_persist="none")
    gp.configure_args(design), gp.configure_args(stack), gp.configure_args(none)
    assert (design.gate_author, design.gate_carry_forward) == ("persisted", None)
    assert (stack.gate_author, stack.gate_carry_forward) == ("persisted", "persisted")
    assert (none.gate_author, none.gate_carry_forward) == ("native", None)
    with pytest.raises(ValueError):
        gp.configure_args(_args(gate_carry_forward="best"))


def test_incumbent_then_promotion_needs_a_higher_confirmed_mean(tmp_path):
    args = _args(gate_persist="stack")
    ctx = _ctx(tmp_path, args)
    runner = FakeRunner(ctx.gate_root, {"baseline": 0.20, ("confirm", 0, 1): 0.22, ("confirm", 0, 2): 0.18})
    state = gp.ensure_incumbent(ctx, runner, set())
    assert state["gate_id"] is None and state["mean"] == pytest.approx(0.20)
    # confirmations use new seeds and restore them afterwards
    assert [c[3:] for c in runner.calls] == [(42, 5234), (1042, 6234), (2042, 7234)]
    assert (args.seed, args.gate_eval_seed) == (42, 5234)

    # cycle 0: gate 3 scores 0.40 once but confirms at 0.10 -> mean 0.20, not > 0.20
    ctx.outer_cycle = 0
    for gid in (3, 4):
        runner.scores[("llm", gid)] = {3: 0.40, 4: 0.30}[gid]
        runner(ctx, gid, set())
    runner.scores.update({("confirm", 3, 1): 0.10, ("confirm", 3, 2): 0.10})
    outcome = gp.promote_after_cycle(ctx, runner, set(), cycle=0)
    assert outcome["candidate_gate_id"] == 3 and not outcome["promoted"]
    assert gp.persisted_gate_id(ctx.gate_root) is None

    # cycle 1: gate 9 confirms -> promoted, exported, start identity set (stack)
    ctx.outer_cycle = 1
    runner.scores[("llm", 9)] = 0.35
    runner(ctx, 9, set())
    runner.scores.update({("confirm", 9, 1): 0.33, ("confirm", 9, 2): 0.31})
    outcome = gp.promote_after_cycle(ctx, runner, set(), cycle=1)
    assert outcome["promoted"] and gp.persisted_gate_id(ctx.gate_root) == 9
    state = gp.load_state(ctx.gate_root)
    assert state["mean"] == pytest.approx(0.33) and state["history"][0]["name"].startswith("original router")
    assert (ctx.run_root / "persisted_gate" / "weights" / "gate_weights.pt").is_file()
    assert ctx.start_gate_identity and ctx.start_gate_identity.startswith("inherit:")


def test_design_mode_does_not_change_the_start_condition(tmp_path):
    ctx = _ctx(tmp_path, _args(gate_persist="design"))
    gp.save_state(ctx.gate_root, {"gate_id": 5, "identity": "inherit:abc", "mean": 0.3})
    gp.apply_state(ctx)
    assert ctx.start_gate_identity is None


def test_outer_search_resumes_after_a_crash(tmp_path, monkeypatch):
    """Run the real outer loop with a fake inner loop, crash it, restart it."""
    from moe_cycle import search

    args = _args(gate_persist="design", gate_candidates=6, gate_sft_every=3,
                 gate_catalog_candidates=2, gate_seed_list=["baseline", "7"])
    ctx = _ctx(tmp_path, args)
    runner = FakeRunner(ctx.gate_root, {})
    sft = []
    monkeypatch.setattr(search, "_run_candidate_once", runner)
    monkeypatch.setattr(search, "_run_sft_batch_under_best_gate", lambda c, b: sft.append(b) or f"lora-{b}")
    monkeypatch.setattr(search, "_update_outer_summary", lambda c, a: None)
    monkeypatch.setattr(search, "_after_sft_checks", lambda c, b: None)

    class Crash(Exception):
        pass

    calls_before = []

    def crashing(ctx_, gate_id, seen, **kw):
        calls_before.append(kw)
        if len([k for k in calls_before if k.get("confirm_of") is None and not k.get("baseline")]) == 5:
            raise Crash()
        return runner(ctx_, gate_id, seen, **kw)

    monkeypatch.setattr(search, "_run_candidate_once", crashing)
    with pytest.raises(Crash):
        search._run_outer_search(ctx, args)
    progress = gp.load_progress(ctx.gate_root)
    assert progress["boundaries_done"] == [3] and sft == [1]

    monkeypatch.setattr(search, "_run_candidate_once", runner)
    runner.calls.clear()
    search._run_outer_search(ctx, args)
    kinds = [c[0] for c in runner.calls]
    # resumed: no new baseline, no repeated seeds, the 2 missing designs, then boundary 6
    assert "baseline" not in kinds and "seed" not in kinds
    assert kinds.count("llm") == 2 and kinds[-2:] == ["confirm", "confirm"]
    assert gp.load_progress(ctx.gate_root)["boundaries_done"] == [3, 6] and sft == [1, 2]
    names = {json.loads(p.read_text()).get("seed_name") for p in ctx.gate_root.glob("*/record.json")}
    assert {gp.BASELINE_NAME, GATE_CATALOG[7][0]} <= names


def test_lemur_slug_is_stable_per_architecture():
    from moe_cycle.gate_lemur import _slug, conditions_header

    catalog_name, catalog_source = GATE_CATALOG[4]
    assert _slug({"gate_code": catalog_source}) == catalog_name
    assert _slug({"gate_code": conditions_header({"format": "x"}) + catalog_source}) == catalog_name
    assert _slug({"gate_code": gp.baseline_gate_source(), "kind": "confirm"}) == gp.BASELINE_NAME
    assert _slug({"gate_code": "class Net:\n    pass\n", "rematch_for": 3}) == "llm"


def test_baseline_gate_is_measurable_but_plain_copies_stay_rejected():
    from moe_cycle.candidates import _validate_gate_source

    source = gp.baseline_gate_source()
    _validate_gate_source(source, [(64, 8)], require_new_capacity=False)
    with pytest.raises(ValueError, match="beyond self.base"):
        _validate_gate_source(source, [(64, 8)])  # an LLM proposal like this is still rejected


def test_training_forward_wrapper_is_removed():
    """Accelerate leaves an autocast forward wrapper on a trained model; it must go."""
    import types

    import torch
    import torch.nn as nn

    from moe_cycle.phase_b import strip_training_wrappers

    class Tiny(nn.Module):
        def forward(self, x):
            return x * 2

    model = Tiny()
    model._original_forward = model.forward  # what accelerate.prepare_model does
    model.forward = types.MethodType(lambda self, x: x * 3, model)
    assert model(torch.ones(1)).item() == 3
    assert strip_training_wrappers(model) == 1
    assert model(torch.ones(1)).item() == 2 and "forward" not in model.__dict__
    assert strip_training_wrappers(model) == 0  # idempotent


def test_scorer_check_stops_off_mode_and_rebases_frozen_mode(monkeypatch):
    import torch

    from moe_cycle import phase_b_runner as runner
    from moe_cycle.phase_b import ScorerChangedError

    outputs = iter([torch.ones(2), torch.ones(2) * 2])
    monkeypatch.setattr("moe_cycle.morphism._model_logits", lambda m, x: next(outputs))
    monkeypatch.setattr("moe_cycle.context._prepare_model_for_generation", lambda c: None)
    ctx = SimpleNamespace(session=SimpleNamespace(model=object()), sample_input={}, native_logits=torch.ones(2),
                          args=SimpleNamespace(gate_scoring_adapters="off"))
    runner._after_sft_checks(ctx, 1)  # identical: fine
    with pytest.raises(ScorerChangedError):
        runner._after_sft_checks(ctx, 2)
    outputs = iter([torch.ones(2) * 5])
    monkeypatch.setattr("moe_cycle.morphism._model_logits", lambda m, x: next(outputs))
    ctx.args.gate_scoring_adapters = "frozen"
    runner._after_sft_checks(ctx, 3)
    assert torch.equal(ctx.native_logits, torch.ones(2) * 5)


def test_seed_list_accepts_a_gate_file(tmp_path):
    from moe_cycle.gate_lemur import conditions_header

    code = GATE_CATALOG[3][1]
    path = tmp_path / "llm_abc.py"
    path.write_text(conditions_header({"format": 1}) + code, encoding="utf-8")
    entries = gp.resolve_seed_entries(_args(gate_seed_list=["baseline", str(path)]))
    assert entries[0][0] == gp.BASELINE_NAME
    assert entries[1] == ("llm_abc", code.rstrip() + "\n")   # named after the file, header removed
    with pytest.raises(ValueError):
        gp.resolve_seed_entries(_args(gate_seed_list=[str(tmp_path / "missing.py")]))
