"""On-policy experience buffer: harvest, dedup, reward filter, mixed loading."""

import json

import pandas as pd
import pytest

from moe_cycle.experience import (
    ExperienceBuffer,
    MixedLoader,
    harvest_round,
    render_generation_messages,
    select_experience,
)

CONF = {
    "system": ["sys line"],
    "prompt": ["Improve {nn_code} on {dataset}.", "Reference accuracy {accuracy}."],
    "input_list": [
        {"para": "nn_code", "value": "nn_code"},
        {"para": "dataset", "value": "dataset"},
        {"para": "accuracy", "value": "accuracy"},
    ],
}


def _slot(root, name, accuracy, code="class Net: pass", seed="seed-a", baseline=0.3):
    slot = root / "synth_nn" / name
    slot.mkdir(parents=True)
    pd.Series({"nn": seed, "nn_code": "ref", "dataset": "cifar-10", "accuracy": baseline}).to_pickle(
        slot / "dataframe.df")
    (slot / "new_nn.py").write_text(code + "\n")
    if accuracy is not None:
        (slot / "eval_info.json").write_text(json.dumps({"eval_results": {"accuracy": accuracy}}))
    return slot


def test_render_matches_nn_gen_template():
    row = pd.Series({"nn_code": "X", "dataset": "cifar-10", "accuracy": 0.5})
    messages = render_generation_messages(row, CONF)
    assert messages[0] == {"role": "system", "content": "sys line"}
    assert messages[1]["content"] == "Improve X on cifar-10.\nReference accuracy 0.5.\n"


def test_harvest_keeps_only_measured_slots_and_dedups(tmp_path):
    _slot(tmp_path, "B0", 0.6, code="a = 1")
    _slot(tmp_path, "B1", None)  # failed: no eval result
    _slot(tmp_path, "B2", 0.4, code="a = 1")  # same code, same prompt -> same key
    records = harvest_round(tmp_path, CONF, origin={"arm": "t"})
    assert [r["origin"]["slot"] for r in records] == ["B0", "B2"]
    assert records[0]["completion"] == "<nn>\na = 1\n</nn>"
    buffer = ExperienceBuffer(tmp_path / "exp.jsonl")
    assert buffer.add(records) == 1
    assert buffer.add(records) == 0
    assert len(buffer.load()) == 1


def test_select_policies_and_exclusion():
    records = [
        {"source_nn": f"s{i % 2}", "accuracy": a, "baseline_accuracy": 0.35, "key": str(i)}
        for i, a in enumerate([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ]
    assert len(select_experience(records, "valid")) == 8
    assert [r["accuracy"] for r in select_experience(records, "above_median")] == [0.4, 0.5, 0.6, 0.7, 0.8]
    assert all(r["accuracy"] > 0.35 for r in select_experience(records, "improved"))
    assert all(r["source_nn"] == "s1" for r in select_experience(records, "valid", exclude_prompts={"s0"}))
    with pytest.raises(ValueError):
        select_experience(records, "best")


def test_mixed_loader_draws_from_both_and_restarts():
    primary, secondary = ["p"] * 3, ["s"] * 10
    loader = MixedLoader(primary, secondary, mix=0.5, seed=0)
    drawn = list(loader)
    assert len(drawn) == len(loader) == 10
    assert set(drawn) == {"p", "s"}
    only = MixedLoader(primary, None, mix=1.0, seed=0)
    assert list(only) == ["p", "p", "p"]


def test_per_prompt_cap_keeps_most_accurate():
    records = [{"source_nn": p, "accuracy": a, "baseline_accuracy": 0.0, "key": f"{p}{a}"}
               for p in ("x", "y") for a in (0.1, 0.5, 0.9)]
    kept = select_experience(records, "valid", per_prompt_cap=2)
    assert sorted((r["source_nn"], r["accuracy"]) for r in kept) == [
        ("x", 0.5), ("x", 0.9), ("y", 0.5), ("y", 0.9)]
