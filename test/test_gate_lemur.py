"""Gate data in LEMUR: conditions header, save rule, LEMUR pairs, scoring adapters (no GPU, no DB writes)."""

import contextlib
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from moe_cycle import gate_lemur as gl

GATE_A = """import torch
import torch.nn as nn


def supported_hyperparameters():
    return {"lr", "momentum"}


class Net(nn.Module):
    def __init__(self, model_dim, num_experts):
        super().__init__()
        self.base = nn.Linear(model_dim, num_experts, bias=False)

    def forward(self, x):
        return self.base(x)
"""
GATE_B = GATE_A.replace("return self.base(x)", "return self.base(x) + 0.0 * self.base(x).tanh()")


def _ctx(tmp_path, **args):
    base = dict(
        model=str(tmp_path / "model"), adapter=None, load_in_4bit=True, load_in_8bit=False,
        gate_expert_quant=None, dtype="bfloat16", gate_scoring_adapters="off", layers=[16, 17],
        router_top_k=None, gate_random_init=False, gate_init_noise_scale=0.0, epochs=1,
        gate_train_steps=150, gate_learning_rate=1e-4, progressive_unfreeze_descending=False,
        measure_after_training=True, seed=42, train_prompt_config="NN_gen.json",
        conf_keys=["improve_classification_only"], max_prompts=512, max_length=4096,
        lemur_pairs=None, experience_mix=1.0, experience_max_passes=4, test_nn=30,
        pinned_seed_prompts=True, test_prompt_config="NN_gen.json", temperature=0.2, top_k=80,
        top_p=0.9, generation_max_new_tokens=3072, gate_eval_seed=5234, dataset="cifar-10",
        nn_train_epochs=1, fixed_eval_hyperparameters={"batch": 64, "transform": "norm_32_flip"},
        gate_score_objective="yield", gate_lemur_save=True, gate_pairs_source="lemur",
        gate_lemur_prompt_config=gl.DEFAULT_PROMPT_CONFIG, gate_lemur_prompt_key=gl.DEFAULT_PROMPT_KEY,
    )
    base.update(args)
    return SimpleNamespace(args=SimpleNamespace(**base), base_version="base-aaaa",
                           llm_version="lora-bbbb", run_root=tmp_path / "run", session=None)


def test_conditions_are_deterministic_and_header_round_trips(tmp_path):
    ctx = _ctx(tmp_path)
    first, second = gl.measurement_conditions(ctx), gl.measurement_conditions(ctx)
    assert first == second
    assert first["scoring_llm"] == {"proposer_adapters": "off", "version": "base-aaaa"}
    header = gl.conditions_header(first)
    code = header + GATE_A
    parsed = gl.parse_conditions_header(code)
    assert parsed["fingerprint"] == gl.conditions_fingerprint(first)
    assert parsed["cv_assessment"]["attempts"] == 30
    assert "seed" not in parsed["cv_assessment"] and "seed" not in parsed["router_training"]
    assert gl.strip_conditions_header(code) == GATE_A
    compile(code, "gate.py", "exec")  # the header is plain comments


def test_frozen_mode_scorer_follows_the_proposer(tmp_path):
    off = gl.measurement_conditions(_ctx(tmp_path))
    frozen = gl.measurement_conditions(_ctx(tmp_path, gate_scoring_adapters="frozen"))
    assert frozen["scoring_llm"] == {"proposer_adapters": "frozen", "version": "lora-bbbb"}
    assert gl.conditions_fingerprint(off) != gl.conditions_fingerprint(frozen)


def _record(**score):
    base = {"accuracy": 0.30, "mean_of_epoch_yields": 0.30, "mean_of_epoch_means": 0.6,
            "mean_of_epoch_bests": 0.65,
            "n_measured": 15, "n_attempted": 30, "eligible": True, "objective": "mean_of_epoch_yields_v1"}
    base.update(score)
    return {"gate_id": 3, "gate_code": GATE_A, "score": base, "seeded": True, "seed_name": "01-additive-mlp-gelu",
            "kind": "seed", "structural_hash": "h", "llm_version": "lora-bbbb", "created_at": "t",
            "epochs": [{"duration": 5}], "proposal": {}}


def test_save_rule_mirrors_nn_dataset(tmp_path, monkeypatch):
    calls = []
    import ab.nn.util.db.Write as write

    monkeypatch.setattr(write, "save_nn", lambda code, task, dataset, metric, epoch, prm, force_name=None:
                        calls.append((code, task, dataset, metric, epoch, prm, force_name)) or force_name)
    ctx = _ctx(tmp_path)
    # cifar-10 floor: 1.2 x 0.1 = 0.12, applied to the gate's CV models (nn-dataset's rule)
    assert (gl.save_scored_gate(ctx, _record(mean_of_epoch_bests=0.11))["status"]
            == "not_saved_no_cv_model_above_floor")
    assert gl.save_scored_gate(ctx, {**_record(), "failure": "boom"})["status"] == "not_saved_failed"
    assert gl.save_scored_gate(ctx, _record(n_measured=0))["status"] == "not_saved_unmeasured"
    assert not calls
    result = gl.save_scored_gate(ctx, _record())
    assert result["status"] == "saved"
    code, task, dataset, metric, epoch, prm, name = calls[0]
    assert (task, dataset, metric, epoch) == ("moe-gate", "cifar-10", "acc", 1)
    assert name.startswith("gate-llm-")  # the LEMUR name follows the architecture, not the record
    assert gl.strip_conditions_header(code).strip() == GATE_A.strip()
    assert prm["gate_conditions_fingerprint"] == gl.parse_conditions_header(code)["fingerprint"]
    assert prm["accuracy"] == 0.30 and prm["transform"] == "norm_32_flip"
    assert (prm["gate_seed"], prm["gate_eval_seed"]) == (42, 5234)
    for field in gl.PAIRING_FIELDS.values():
        assert prm[field]
    # a low gate score is kept when one of its CV models passes the floor
    low = {**_record(accuracy=0.05, mean_of_epoch_yields=0.05, mean_of_epoch_bests=0.5), "created_at": "t2"}
    assert gl.save_scored_gate(ctx, low)["status"] == "saved"
    # disabled flag: nothing written
    assert gl.save_scored_gate(_ctx(tmp_path, gate_lemur_save=False), _record())["status"] == "disabled"


def test_same_gate_same_conditions_is_one_lemur_network(tmp_path, monkeypatch):
    names = []
    import ab.nn.util.db.Write as write

    monkeypatch.setattr(write, "save_nn", lambda *a, force_name=None, **k: names.append(force_name) or force_name)
    ctx = _ctx(tmp_path)
    gl.save_scored_gate(ctx, _record())
    gl.save_scored_gate(ctx, {**_record(), "gate_id": 9, "created_at": "later"})
    gl.save_scored_gate(_ctx(tmp_path, test_nn=40), _record())
    assert names[0] == names[1] != names[2]


def test_lemur_pairs_keep_only_same_conditions(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    fp = gl.conditions_fingerprint(gl.measurement_conditions(ctx))
    header = gl.conditions_header(gl.measurement_conditions(ctx))
    same = {"gate_conditions_fingerprint": fp}
    other = {"gate_conditions_fingerprint": "different"}
    rows = pd.DataFrame([
        {"nn": "gate-a", "nn_code": header + GATE_A, "accuracy": 0.2, "prm": same,
         "nn_2": "gate-b", "nn_code_2": header + GATE_B, "accuracy_2": 0.3, "prm_2": same,
         "task": "moe-gate", "dataset": "cifar-10", "metric": "acc"},
        {"nn": "gate-c", "nn_code": GATE_A, "accuracy": 0.2, "prm": other,
         "nn_2": "gate-b", "nn_code_2": header + GATE_B, "accuracy_2": 0.3, "prm_2": same,
         "task": "moe-gate", "dataset": "cifar-10", "metric": "acc"},
        {"nn": "gate-d", "nn_code": header + GATE_A, "accuracy": 0.25, "prm": json.dumps(same),
         "nn_2": "gate-e", "nn_code_2": header + GATE_A, "accuracy_2": 0.35, "prm_2": json.dumps(same),
         "task": "moe-gate", "dataset": "cifar-10", "metric": "acc"},
        {"nn": "gate-b", "nn_code": header + GATE_B, "accuracy": 0.3, "prm": same,
         "nn_2": None, "nn_code_2": None, "accuracy_2": float("nan"), "prm_2": {},
         "task": "moe-gate", "dataset": "cifar-10", "metric": "acc"},
    ])
    monkeypatch.setattr(gl, "lemur_gate_rows", lambda c: rows)
    pairs = gl.lemur_gate_pairs(ctx)
    assert [p["pair_id"] for p in pairs] == ["gate-a->gate-b"]
    assert pairs[0]["lower_source"] == GATE_A and pairs[0]["higher_source"] == GATE_B
    from moe_cycle.gate_prompt import gate_sft_examples

    example = gate_sft_examples(pairs, [(2048, 32)])[0]
    assert gl.HEADER_BEGIN not in example["messages"][1]["content"]
    assert gl.HEADER_BEGIN not in example["messages"][2]["content"]


def test_pair_query_is_nngenprompt_wide_query(tmp_path, monkeypatch):
    calls = []
    import ab.nn.api as api

    ctx = _ctx(tmp_path, nn_train_epochs=2)
    rows = pd.DataFrame([
        {"nn": "gate-b", "prm": json.dumps(_stored(gl.measurement_conditions(ctx)))},
        {"nn": "gate-a", "prm": json.dumps(_stored(gl.measurement_conditions(ctx)))},
        {"nn": "gate-old", "prm": json.dumps(_stored(gl.measurement_conditions(
            _ctx(tmp_path, nn_train_epochs=2, gate_train_steps=600))))}])
    monkeypatch.setattr(api, "data", lambda **kw: calls.append(kw) or (rows if "sql" not in kw else pd.DataFrame()))
    gl.lemur_gate_rows(ctx)
    seen = calls[-1]
    assert seen["task"] == "moe-gate" and seen["dataset"] == "cifar-10" and seen["epoch"] == 2
    assert seen["nn_prefixes"] == ("gate-",)
    # the join only sees gates measured under the current conditions (both sides)
    assert seen["nn"] == ("gate-a", "gate-b")
    sql = seen["sql"]
    assert sql.num_joint_nns == 2 and sql.enhance_nn is True
    assert set(sql.same_columns) == {"epoch", "metric", "dataset", "task"}


class _FakePeft:
    peft_config = {"default": object()}

    def __init__(self):
        self.disabled = 0

    @contextlib.contextmanager
    def disable_adapter(self):
        self.disabled += 1
        yield


def test_scoring_context_disables_proposer_only_when_off(tmp_path):
    model = _FakePeft()
    ctx = _ctx(tmp_path)
    ctx.session = SimpleNamespace(model=model)
    with gl.scoring_context(ctx):
        pass
    assert model.disabled == 1
    ctx.args.gate_scoring_adapters = "frozen"
    with gl.scoring_context(ctx):
        pass
    assert model.disabled == 1
    ctx.session = SimpleNamespace(model=object())  # no proposer attached
    ctx.args.gate_scoring_adapters = "off"
    with gl.scoring_context(ctx):
        pass


def test_score_objective_drives_gate_store(tmp_path, monkeypatch):
    from moe_cycle.gate_store import summarize_epoch_metrics

    monkeypatch.delenv("NNGPT_GATE_SCORE", raising=False)
    args = SimpleNamespace(gate_score_objective="yield")
    assert gl.apply_score_objective(args) == "yield"
    score = summarize_epoch_metrics([{"cv_accuracy_mean": 0.6, "n_measured": 10, "n_attempted": 30}])
    assert score["accuracy"] == pytest.approx(0.2)
    args = SimpleNamespace(gate_score_objective="mean")
    gl.apply_score_objective(args)
    assert summarize_epoch_metrics([{"cv_accuracy_mean": 0.6, "n_measured": 10, "n_attempted": 30}])["accuracy"] == 0.6


def _pair_row(lower, higher, prm_lower, prm_higher, acc=(0.2, 0.3)):
    return {"nn": lower[0], "nn_code": lower[1], "accuracy": acc[0], "prm": prm_lower,
            "nn_2": higher[0], "nn_code_2": higher[1], "accuracy_2": acc[1], "prm_2": prm_higher,
            "task": "moe-gate", "dataset": "cifar-10", "metric": "acc"}


def test_frozen_mode_pairs_across_scorers_off_mode_does_not(tmp_path, monkeypatch):
    off_ctx = _ctx(tmp_path)
    frozen_ctx = _ctx(tmp_path, gate_scoring_adapters="frozen")
    bank = gl.measurement_conditions(off_ctx)  # scored by the base LLM
    later = gl.measurement_conditions(_ctx(tmp_path, gate_scoring_adapters="frozen"))
    later["scoring_llm"]["version"] = "lora-after-sft"
    prm = lambda c, run: {"gate_conditions_fingerprint": gl.conditions_fingerprint(c),  # noqa: E731
                          "gate_conditions_fingerprint_without_scorer": gl.fingerprint_without_scorer(c),
                          "gate_measurement": f"/out/gatex/{run}|1|t"}
    rows = pd.DataFrame([_pair_row(("gate-a", GATE_A), ("gate-b", GATE_B), prm(bank, "q3/bank"), prm(later, "q3/loop_frozen"))])
    monkeypatch.setattr(gl, "lemur_gate_rows", lambda c: rows)
    assert gl.lemur_gate_pairs(off_ctx) == []
    assert [p["pair_id"] for p in gl.lemur_gate_pairs(frozen_ctx)] == ["gate-a->gate-b"]
    # no run filter: a --gate-lemur-sources from an older command is ignored, as nn-gpt
    # learns from all of LEMUR (prompt-config nn_prefixes and equal conditions only)
    frozen_ctx.args.gate_lemur_sources = ["q3/bank", "q3/loop_off"]
    assert [p["pair_id"] for p in gl.lemur_gate_pairs(frozen_ctx)] == ["gate-a->gate-b"]


def test_seeds_are_repeats_not_conditions(tmp_path, monkeypatch):
    names = []
    import ab.nn.util.db.Write as write

    monkeypatch.setattr(write, "save_nn", lambda *a, force_name=None, **k: names.append(force_name) or force_name)
    gl.save_scored_gate(_ctx(tmp_path), _record())
    gl.save_scored_gate(_ctx(tmp_path, seed=43, gate_eval_seed=5235), {**_record(), "created_at": "r1"})
    assert names[0] == names[1]  # one LEMUR network, two stat rows


def test_stack_mode_pairs_across_start_gates(tmp_path, monkeypatch):
    plain = _ctx(tmp_path)
    stack = _ctx(tmp_path, gate_persist="stack")
    stacked = _ctx(tmp_path, gate_persist="stack")
    stacked.start_gate_identity = "inherit:abc"
    bank_c, stacked_c = gl.measurement_conditions(plain), gl.measurement_conditions(stacked)
    assert bank_c["router"]["init"] == "native-copy" and stacked_c["router"]["init"] == "inherit:abc"
    prm = lambda c: {**gl.pairing_fingerprints(c), "gate_measurement": "/out/q3/x|1|t"}  # noqa: E731
    rows = pd.DataFrame([_pair_row(("gate-a", GATE_A), ("gate-b", GATE_B), prm(bank_c), prm(stacked_c))])
    monkeypatch.setattr(gl, "lemur_gate_rows", lambda c: rows)
    assert gl.lemur_gate_pairs(plain) == []
    assert len(gl.lemur_gate_pairs(stack)) == 1


def test_near_duplicate_rule_mirrors_nngpt():
    from moe_cycle.gate_source import gate_signatures, near_duplicate_reason

    refs = gate_signatures([("gate-a", GATE_A)])
    if not refs:  # minhash backend unavailable: the rule is skipped, as in nn-gpt
        return
    assert near_duplicate_reason(GATE_A, refs) is not None
    assert near_duplicate_reason(GATE_A, []) is None


def test_lemur_gate_codes_strips_conditions(tmp_path, monkeypatch):
    import pandas as pd
    from ab.nn import api as lemur

    header = gl.conditions_header({"format": 1})
    frame = pd.DataFrame([{"nn": "gate-x", "nn_code": header + GATE_A},
                          {"nn": "gate-x", "nn_code": header + GATE_A}])

    def fake(**kwargs):
        return frame
    fake.cache_clear = lambda: None
    monkeypatch.setattr(lemur, "data", fake)
    codes = gl.lemur_gate_codes()
    assert codes == [("gate-x", gl.strip_conditions_header(header + GATE_A))]


def _stored(conditions, **extra):
    """prm of a saved gate: fingerprints plus the full conditions, as save_scored_gate writes."""
    return {**gl.pairing_fingerprints(conditions),
            "gate_conditions": json.dumps(conditions, sort_keys=True, default=str), **extra}


def test_cv_model_count_does_not_split_gate_data(tmp_path, monkeypatch):
    with_40 = gl.measurement_conditions(_ctx(tmp_path, test_nn=40))
    other_training = gl.measurement_conditions(_ctx(tmp_path, test_nn=40, gate_train_steps=600))
    ctx_100 = _ctx(tmp_path, test_nn=100)
    matches = gl.row_matcher(ctx_100)
    assert matches(_stored(with_40))                      # 40 vs 100 CV models: same quantity
    assert not matches(_stored(other_training))           # other gate training: other conditions
    assert matches(_stored(gl.measurement_conditions(ctx_100)))
    rows = pd.DataFrame([_pair_row(("gate-a", GATE_A), ("gate-b", GATE_B), _stored(with_40),
                                   _stored(gl.measurement_conditions(ctx_100)))])
    monkeypatch.setattr(gl, "lemur_gate_rows", lambda c: rows)
    assert [p["pair_id"] for p in gl.lemur_gate_pairs(ctx_100)] == ["gate-a->gate-b"]


def test_stored_conditions_reproduce_the_stored_fingerprint(tmp_path):
    conditions = gl.measurement_conditions(_ctx(tmp_path))
    stored = json.loads(json.dumps(conditions, sort_keys=True, default=str))
    assert gl.conditions_fingerprint(stored) == gl.conditions_fingerprint(conditions)


def _fake_lemur(monkeypatch, frame, seen):
    from ab.nn import api as lemur

    def fake(**kwargs):
        seen.append(kwargs)
        return frame
    fake.cache_clear = lambda: None
    monkeypatch.setattr(lemur, "data", fake)


def test_reference_gates_are_drawn_at_random_as_nngpt_draws_seeds(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    same = _stored(gl.measurement_conditions(ctx))
    other = _stored(gl.measurement_conditions(_ctx(tmp_path, gate_train_steps=600)))
    header = gl.conditions_header(gl.measurement_conditions(ctx))
    # distinct code per gate: runs of one code count as one gate (test_gate_hparams.py)
    frame = pd.DataFrame(
        [{"nn": f"gate-{i}", "nn_code": header + GATE_A + f"# variant {i}\n", "accuracy": 0.1 + i / 100,
          "prm": same} for i in range(8)]
        + [{"nn": "gate-other", "nn_code": GATE_B, "accuracy": 0.9, "prm": other}])
    seen = []
    _fake_lemur(monkeypatch, frame, seen)
    orders = set()
    for _ in range(20):
        drawn = gl.lemur_reference_gates(ctx)
        names = [row["name"] for row in drawn]
        assert sorted(names) == [f"gate-{i}" for i in range(8)]   # every gate once, other conditions out
        orders.add(tuple(names))
    assert len(orders) > 1                                       # random order, not best first
    assert seen[0]["only_best_accuracy"] is True                 # each gate at its best stat row, as Tune.nn_gen
    assert seen[0]["nn_prefixes"] == ("gate-",)
    assert drawn[0]["code"].startswith(GATE_A.rstrip()[:40])      # conditions header stripped
    assert gl.HEADER_BEGIN not in drawn[0]["code"]


def test_next_reference_gate_uses_each_drawn_gate_once_per_cycle(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    same = _stored(gl.measurement_conditions(ctx))
    frame = pd.DataFrame([{"nn": f"gate-{i}", "nn_code": GATE_A + f"# variant {i}\n", "accuracy": 0.2,
                           "prm": same} for i in range(3)])
    seen = []
    _fake_lemur(monkeypatch, frame, seen)
    ctx.outer_cycle = 0
    first = [gl.next_reference_gate(ctx)["name"] for _ in range(3)]
    assert sorted(first) == ["gate-0", "gate-1", "gate-2"] and len(seen) == 1
    gl.next_reference_gate(ctx)                                  # used up: a fresh draw
    assert len(seen) == 2
    ctx.outer_cycle = 1                                          # new cycle: a fresh draw
    gl.next_reference_gate(ctx)
    assert len(seen) == 3
