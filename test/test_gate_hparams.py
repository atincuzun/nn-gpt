"""Gate training hyperparameters handled as nn-gpt handles a CV model's prm (CPU, no DB writes)."""

import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from moe_cycle import gate_hparams as gh
from moe_cycle import gate_lemur as gl
from moe_cycle.gate_catalog import GATE_CATALOG
from moe_cycle.gate_prompt import gate_proposal_prompt, gate_sft_examples

GEGLU = dict(GATE_CATALOG)["03-geglu"]
MLP = dict(GATE_CATALOG)["01-additive-mlp-gelu"]
SHAPES = [(64, 8)]


def _ctx(tmp_path, **args):
    base = dict(
        model=str(tmp_path / "model"), adapter=None, load_in_4bit=True, load_in_8bit=False,
        gate_expert_quant=None, dtype="bfloat16", gate_scoring_adapters="off", layers=[16, 17],
        router_top_k=None, gate_random_init=False, gate_init_noise_scale=0.0, epochs=1,
        gate_train_steps=150, gate_learning_rate=1e-5, gate_momentum=0.9, gate_hparams="llm",
        progressive_unfreeze_descending=False, measure_after_training=True, seed=42,
        train_prompt_config="NN_gen.json", conf_keys=["improve_classification_only"], max_prompts=512,
        max_length=4096, lemur_pairs=None, experience_mix=1.0, experience_max_passes=4, test_nn=100,
        pinned_seed_prompts=True, test_prompt_config="NN_gen.json", temperature=0.2, top_k=80,
        top_p=0.9, generation_max_new_tokens=3072, gate_eval_seed=5234, dataset="cifar-10",
        nn_train_epochs=1, fixed_eval_hyperparameters={"batch": 64, "transform": "norm_32_flip"},
        gate_score_objective="yield", gate_lemur_save=True, gate_pairs_source="lemur",
        gate_lemur_prompt_config=gl.DEFAULT_PROMPT_CONFIG, gate_lemur_prompt_key=gl.DEFAULT_PROMPT_KEY,
    )
    base.update(args)
    return SimpleNamespace(args=SimpleNamespace(**base), base_version="base-aaaa",
                           llm_version="lora-bbbb", run_root=tmp_path / "run", session=None)


def _stored(conditions, **extra):
    return {**gl.pairing_fingerprints(conditions),
            "gate_conditions": json.dumps(conditions, sort_keys=True, default=str), **extra}


def _old_conditions(ctx, lr):
    """Conditions as stored before the change: the learning rate was one of them."""
    old = copy.deepcopy(gl.measurement_conditions(ctx))
    old["router_training"]["learning_rate"] = lr
    return old


# ---------------------------------------------------------------- <hp> parsing and rules

def test_hp_is_parsed_and_must_have_exactly_the_declared_keys():
    raw = 'text <hp>{"lr": 1e-5, "momentum": 0.85}</hp>\n<gate>...</gate>'
    hp = gh.parse_hparams(raw)
    assert gh.validate_hparams(hp, {"lr", "momentum"}) == {"lr": 1e-5, "momentum": 0.85}
    assert gh.parse_hparams("<gate>no hp</gate>") is None
    with pytest.raises(ValueError, match="missing <hp>"):
        gh.validate_hparams(None, {"lr", "momentum"})
    with pytest.raises(ValueError, match="exactly"):
        gh.validate_hparams({"lr": 1e-5}, {"lr", "momentum"})            # a declared key missing
    with pytest.raises(ValueError, match="exactly"):
        gh.validate_hparams({"lr": 1e-5, "momentum": 0.9, "batch": 4}, {"lr", "momentum"})
    with pytest.raises(ValueError, match="only applies"):
        gh.validate_hparams({"lr": 1e-5, "dropout": 0.1}, {"lr", "dropout"})
    with pytest.raises(ValueError, match="lr must be"):
        gh.validate_hparams({"lr": 0.0, "momentum": 0.9}, {"lr", "momentum"})
    with pytest.raises(ValueError, match="momentum must be"):
        gh.validate_hparams({"lr": 1e-5, "momentum": 1.0}, {"lr", "momentum"})
    with pytest.raises(ValueError, match="valid JSON"):
        gh.parse_hparams("<hp>{lr: 1e-5}</hp>")
    assert gh.validate_hparams({"lr": "3e-5"}, {"lr"}) == {"lr": 3e-5, "momentum": gh.DEFAULT_MOMENTUM}


def test_declared_hyperparameters_come_from_the_gate_code():
    assert gh.declared_hparams(GEGLU) == {"lr", "momentum"}


def test_hparams_of_stored_rows_and_records():
    assert gh.hparams_from_prm({"lr": 1e-4}) == {"lr": 1e-4, "momentum": 0.9}   # rows before the change
    assert gh.hparams_from_prm({"lr": 2e-5, "momentum": 0.8}) == {"lr": 2e-5, "momentum": 0.8}
    assert gh.hparams_from_prm({}) is None
    assert gh.hparams_from_record({"gate_hparams": {"lr": 3e-6, "momentum": 0.95}}) == {"lr": 3e-6, "momentum": 0.95}
    assert gh.hparams_from_record({"protocol": {"gate_learning_rate": 1e-4}}) == {"lr": 1e-4, "momentum": 0.9}
    args = SimpleNamespace(gate_learning_rate=1e-5, gate_momentum=0.9)
    assert gh.default_hparams(args) == {"lr": 1e-5, "momentum": 0.9}


# ---------------------------------------------------------------- prompts and LoRA examples

def test_prompt_shows_reference_hp_and_asks_for_the_gates_own():
    prompt = gate_proposal_prompt(SHAPES, reference_source=MLP, reference_accuracy=0.15,
                                  reference_hparams={"lr": 1e-5, "momentum": 0.9}, request_hparams=True)
    assert '<hp>{"lr": 1e-05, "momentum": 0.9}</hp>' in prompt
    assert "supported_hyperparameters()" in prompt and "first beta" in prompt
    assert prompt.rstrip().endswith("between `<gate>` and `</gate>`.")
    assert "between `<hp>` and `</hp>`" in prompt
    fixed = gate_proposal_prompt(SHAPES, reference_source=MLP, reference_accuracy=0.15)
    assert "<hp>" not in fixed
    assert fixed.rstrip().endswith("Respond with only the complete Python module between `<gate>` and `</gate>`.")


def test_lora_example_teaches_the_higher_gates_hp_with_its_code():
    pair = {"pair_id": "a->b", "lower_source": MLP, "higher_source": GEGLU, "lower_accuracy": 0.05,
            "higher_accuracy": 0.15, "lower_hparams": {"lr": 1e-4, "momentum": 0.9},
            "higher_hparams": {"lr": 1e-5, "momentum": 0.9}, "dataset": "cifar-10"}
    example = gate_sft_examples([pair], SHAPES, with_hparams=True)[0]
    user, assistant = example["messages"][1]["content"], example["messages"][2]["content"]
    assert '<hp>{"lr": 0.0001, "momentum": 0.9}</hp>' in user          # the reference's prm
    assert assistant.startswith('<hp>{"lr": 1e-05, "momentum": 0.9}</hp>\n<gate>\n')
    plain = gate_sft_examples([pair], SHAPES)[0]["messages"][2]["content"]
    assert plain.startswith("<gate>\n") and "<hp>" not in plain


class _Chat:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0
        self.system_prompt, self.temperature, self.gate_temperature = None, 0.2, None

    def chat(self, prompt, engineer_prompt=False, max_new_tokens=None):
        self.calls += 1
        return None, None, None, self.answers.pop(0)


def test_generation_retries_an_answer_without_hp_and_returns_the_hp(tmp_path):
    from moe_cycle.gate_source import _generate_gate

    without = f"<gate>\n{GEGLU}\n</gate>"
    with_hp = f'<hp>{{"lr": 2e-5, "momentum": 0.9}}</hp>\n<gate>\n{GEGLU}\n</gate>'
    chat, found = _Chat([without, with_hp, with_hp]), {}
    sources = _generate_gate(chat, SHAPES, 3, 64, tmp_path, request_hparams=True,
                             hparams_out=found, write_artifacts=False)
    assert chat.calls >= 2
    assert found[sources[0]] == {"lr": 2e-5, "momentum": 0.9}
    # without --gate-hparams llm the answer needs no <hp>
    chat = _Chat([without])
    assert len(_generate_gate(chat, SHAPES, 1, 64, tmp_path, write_artifacts=False)) == 1


# ---------------------------------------------------------------- LEMUR

def test_learning_rate_is_no_measurement_condition(tmp_path):
    conditions = gl.measurement_conditions(_ctx(tmp_path))
    assert "learning_rate" not in conditions["router_training"]
    matches = gl.row_matcher(_ctx(tmp_path))
    assert matches(_stored(_old_conditions(_ctx(tmp_path), 1e-4)))   # a row from before, lr 1e-4
    assert not matches(_stored(gl.measurement_conditions(_ctx(tmp_path, gate_train_steps=600))))


def test_reference_draw_takes_each_gates_best_run_with_its_hp(tmp_path, monkeypatch):
    from ab.nn import api as lemur

    ctx = _ctx(tmp_path)
    old = _stored(_old_conditions(ctx, 1e-4), lr=1e-4)
    new = _stored(gl.measurement_conditions(ctx), lr=1e-5, momentum=0.9)
    header_old = gl.conditions_header(_old_conditions(ctx, 1e-4))
    header_new = gl.conditions_header(gl.measurement_conditions(ctx))
    frame = pd.DataFrame([
        {"nn": "gate-llm-geglu-at-1e4", "nn_code": header_old + GEGLU, "accuracy": 0.064, "prm": old},
        {"nn": "gate-llm-geglu-at-1e5", "nn_code": header_new + GEGLU, "accuracy": 0.167, "prm": new},
        {"nn": "gate-mlp", "nn_code": header_new + MLP, "accuracy": 0.133, "prm": new},
    ])
    seen = []

    def fake(**kwargs):
        seen.append(kwargs)
        return frame
    fake.cache_clear = lambda: None
    monkeypatch.setattr(lemur, "data", fake)
    drawn = {row["code"]: row for row in gl.lemur_reference_gates(ctx)}
    assert len(drawn) == 2                                   # two gates, not three rows
    assert drawn[GEGLU]["accuracy"] == pytest.approx(0.167)  # its best run, not the lr 1e-4 one
    assert drawn[GEGLU]["hparams"] == {"lr": 1e-5, "momentum": 0.9}
    assert seen[0]["only_best_accuracy"] is True


def test_lemur_pairs_carry_both_sides_hp(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    lower = _stored(_old_conditions(ctx, 1e-4), lr=1e-4)
    higher = _stored(gl.measurement_conditions(ctx), lr=1e-5, momentum=0.85)
    rows = pd.DataFrame([{"nn": "gate-a", "nn_code": MLP, "accuracy": 0.05, "prm": lower,
                          "nn_2": "gate-b", "nn_code_2": GEGLU, "accuracy_2": 0.15, "prm_2": higher,
                          "task": "moe-gate", "dataset": "cifar-10", "metric": "acc"}])
    monkeypatch.setattr(gl, "lemur_gate_rows", lambda c: rows)
    pair = gl.lemur_gate_pairs(ctx)[0]
    assert pair["lower_hparams"] == {"lr": 1e-4, "momentum": 0.9}
    assert pair["higher_hparams"] == {"lr": 1e-5, "momentum": 0.85}


def test_saved_row_prm_holds_the_gates_own_hp(tmp_path, monkeypatch):
    import ab.nn.util.db.Write as write

    saved = {}
    monkeypatch.setattr(write, "save_nn", lambda code, task, dataset, metric, epoch, prm, force_name=None:
                        saved.update(prm=prm) or force_name)
    ctx = _ctx(tmp_path)
    ctx.gate_hparams = {"lr": 3e-5, "momentum": 0.85}
    record = {"gate_id": 1, "gate_code": GEGLU, "kind": "llm", "created_at": "t",
              "score": {"accuracy": 0.12, "mean_of_epoch_yields": 0.12, "mean_of_epoch_means": 0.4,
                        "mean_of_epoch_bests": 0.65, "n_measured": 30, "n_attempted": 100,
                        "success_rate": 0.3, "objective": "mean_of_epoch_yields_v1"},
              "epochs": [], "proposal": {}}
    assert gl.save_scored_gate(ctx, record)["status"] == "saved"
    assert saved["prm"]["lr"] == 3e-5 and saved["prm"]["momentum"] == 0.85


def test_gate_optimizer_uses_the_gates_lr_and_momentum(monkeypatch):
    import torch

    import moe_gate_only.training as training

    parameter = torch.nn.Parameter(torch.zeros(3))
    monkeypatch.setattr(training, "gate_parameters", lambda installs: [parameter])
    optimizer = gh.gate_optimizer([], {"lr": 2e-5, "momentum": 0.8})
    group = optimizer.param_groups[0]
    assert isinstance(optimizer, torch.optim.AdamW)
    assert isinstance(optimizer, training.MasterWeightAdamW)
    assert group["lr"] == 2e-5 and group["betas"] == (0.8, 0.999)
    plain = gh.gate_optimizer([], {"lr": 2e-5, "momentum": 0.8}, master_weights=False)
    assert type(plain) is torch.optim.AdamW


def _train_bf16_router(optimizer_class, steps=150, lr=1e-5):
    """A bf16 linear router with LFM2's weight scale (rms 0.037), trained `steps` AdamW steps."""
    import torch

    generator = torch.Generator().manual_seed(0)
    start = (torch.randn(32, 256, generator=generator) * 0.037).to(torch.bfloat16)
    inputs = torch.randn(64, 256, generator=generator).to(torch.bfloat16)
    layer = torch.nn.Linear(256, 32, bias=False).to(torch.bfloat16)
    with torch.no_grad():
        layer.weight.copy_(start)
    optimizer = optimizer_class(layer.parameters(), lr=lr, weight_decay=0.01)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        layer(inputs).float().pow(2).mean().backward()
        optimizer.step()
    return start, layer, optimizer


def test_master_weights_keep_the_updates_that_bf16_rounds_away():
    import torch

    from moe_gate_only.training import MasterWeightAdamW

    start, plain, _ = _train_bf16_router(torch.optim.AdamW)
    plain_changed = float((plain.weight != start).float().mean())
    start, master, optimizer = _train_bf16_router(MasterWeightAdamW)
    master_changed = float((master.weight != start).float().mean())
    assert plain_changed < 0.35          # most bf16 weights never move at lr 1e-5
    assert master_changed > 0.9          # the float32 copies accumulate the updates
    assert master.weight.dtype == torch.bfloat16   # the model keeps its dtype
    assert torch.equal(master.weight, optimizer._masters[0].to(torch.bfloat16))


def test_master_weights_are_a_condition_only_when_used(tmp_path):
    before = gl.measurement_conditions(_ctx(tmp_path))            # args without the option
    none = gl.measurement_conditions(_ctx(tmp_path, gate_master_weights="none"))
    fp32 = gl.measurement_conditions(_ctx(tmp_path, gate_master_weights="fp32"))
    assert before == none and "master_weights" not in none["router_training"]
    assert fp32["router_training"]["master_weights"] == "fp32"
    assert not gl.row_matcher(_ctx(tmp_path, gate_master_weights="fp32"))(_stored(before))
