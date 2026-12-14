"""Successful-pair screening, confirmation and manifest (no GPU, no database writes)."""

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from moe_cycle import lemur_pairs as lp

REF_CODE = "class Net:\n    pass  # reference\n"
CONF = {
    "system": ["sys"],
    "prompt": ["{nn_code}", "acc={accuracy}"],
    "input_list": [{"para": "nn_code", "value": "nn_code"}, {"para": "accuracy", "value": "accuracy"}],
}


def _args(tmp_path, **extra):
    conf_file = tmp_path / "conf.json"
    conf_file.write_text(json.dumps({"k": CONF}))
    base = dict(
        fixed_eval_hyperparameters={"batch": 64, "transform": "norm_32_flip"},
        nn_train_epochs=1, dataset="cifar-10", nn_name_prefix="t",
        lemur_pairs_repeats=3, lemur_pairs=tmp_path / "pairs.jsonl", lemur_pairs_harvest=True,
        lemur_reference_runs=None, test_prompt_config=str(conf_file), conf_keys=["k"],
    )
    base.update(extra)
    return SimpleNamespace(**base)


def _slot(root, name, *, code=None, accuracy=None, error=False, ref_accuracy=0.5, source="ref-a"):
    slot = root / "synth_nn" / name
    slot.mkdir(parents=True)
    if code is None:
        return slot
    (slot / "new_nn.py").write_text(code)
    pd.Series({"nn": source, "nn_code": REF_CODE, "accuracy": ref_accuracy, "task": "img-classification",
               "dataset": "cifar-10", "metric": "acc", "prm": {"lr": 0.01}}).to_pickle(slot / "dataframe.df")
    if error:
        (slot / "error.txt").write_text("boom")
    if accuracy is not None:
        (slot / "eval_info.json").write_text(json.dumps({
            "eval_args": {"prm": {"lr": 0.01, "batch": 64, "epoch": 1, "accuracy": accuracy,
                                  "uid": "u", "duration": 5, "train_stat": {}}},
            "eval_results": {"accuracy": accuracy},
        }))
    return slot


@pytest.fixture
def no_db(monkeypatch):
    monkeypatch.setattr(lp, "lemur_name_for_id", lambda identity: None)


def test_screen_classifies_every_slot(tmp_path, no_db):
    epoch = tmp_path / "R1"
    _slot(epoch, "B0", code="class Net:\n    good = 1\n", accuracy=0.6)
    _slot(epoch, "B1", code="class Net:\n    low = 1\n", accuracy=0.11)
    _slot(epoch, "B2", code=REF_CODE, accuracy=0.7)
    _slot(epoch, "B3", code="class Net:\n    worse = 1\n", accuracy=0.4)
    _slot(epoch, "B4", code="class Net:\n    crash = 1\n", error=True)
    _slot(epoch, "B5")
    candidates, outcomes = lp.screen_round(epoch, CONF, _args(tmp_path), {"round": 1})
    status = {o["slot"]: o["status"] for o in outcomes}
    assert status == {"B0": "candidate", "B1": "below_lemur_floor", "B2": "copy_of_reference",
                      "B3": "not_above_reference", "B4": "eval_failed", "B5": "not_evaluated"}
    assert [c["slot"].name for c in candidates] == ["B0"]
    cand = candidates[0]
    assert cand["prm"] == {"lr": 0.01, "batch": 64, "epoch": 1}  # measurements dropped
    assert cand["messages"][1]["content"] == f"{REF_CODE}\nacc=0.5\n"


def test_network_already_in_lemur_is_not_written_again(tmp_path, monkeypatch):
    monkeypatch.setattr(lp, "lemur_name_for_id", lambda identity: "stored-name")
    epoch = tmp_path / "R1"
    _slot(epoch, "B0", code="class Net:\n    good = 1\n", accuracy=0.6)
    args = _args(tmp_path)
    run, _ = _fake_nneval({"GB0": 0.6, "R": 0.4})
    monkeypatch.setattr(lp, "_run_nneval", run)
    writes = []
    monkeypatch.setattr(lp, "write_to_lemur", lambda successful, a, w: writes.append(successful) or [])
    info = lp.harvest_successful_pairs(None, args, epoch, 1, {})
    assert writes == [[]]  # nothing sent to nn-dataset
    assert info["counts"] == {"successful_already_in_lemur": 1} and info["new_in_lemur"] == 0
    pair = lp.PairManifest(args.lemur_pairs).load()[0]
    assert pair["gen_nn"] == "stored-name" and pair["already_in_lemur"]


def _fake_nneval(accuracies):
    """Stand-in for NNEval: give each staged dir the accuracy its prefix maps to."""
    calls = []

    def run(stage_dir, args, epoch):
        names = sorted(d.name for d in Path(stage_dir).iterdir() if d.is_dir())
        calls.append(names)
        for name in names:
            for prefix, acc in accuracies.items():
                if name.startswith(prefix):
                    if acc is None:
                        (Path(stage_dir) / name / "error.txt").write_text("fail")
                    else:
                        (Path(stage_dir) / name / "eval_info.json").write_text(
                            json.dumps({"eval_results": {"accuracy": acc}}))
    return run, calls


def test_confirm_requires_beating_reference_under_same_protocol(tmp_path, no_db, monkeypatch):
    epoch = tmp_path / "R1"
    _slot(epoch, "B0", code="class Net:\n    a = 1\n", accuracy=0.60)
    _slot(epoch, "B1", code="class Net:\n    b = 1\n", accuracy=0.60, source="ref-b")
    args = _args(tmp_path)
    candidates, _ = lp.screen_round(epoch, CONF, args, {})
    ref_a, ref_b = (c["ref_id"][:12] for c in candidates)
    assert ref_a == ref_b  # same reference code in both slots
    run, calls = _fake_nneval({"GB0": 0.58, "GB1": 0.52, f"R{ref_a}": 0.55})
    monkeypatch.setattr(lp, "_run_nneval", run)
    refs = lp.ReferenceRuns(tmp_path / "refs.json")
    lp.confirm(candidates, args, 1, tmp_path / "work", refs)
    by_slot = {c["slot"].name: c for c in candidates}
    assert by_slot["B0"]["decision"] == "successful"          # mean 0.587 > 0.55 and > 0.5
    assert by_slot["B1"]["decision"] == "not_above_reference_same_protocol"  # mean 0.547 < 0.55
    assert len(by_slot["B0"]["gen_runs"]) == 3 and len(by_slot["B0"]["ref_runs"]) == 3
    assert sum(name.startswith("R") for name in calls[0]) == 3  # reference staged once, 3 runs
    # A later round reuses the cached reference runs instead of re-measuring.
    candidates2, _ = lp.screen_round(epoch, CONF, args, {})
    lp.confirm(candidates2, args, 2, tmp_path / "work2", lp.ReferenceRuns(tmp_path / "refs.json"))
    assert not any(name.startswith("R") for name in calls[1])


def test_failed_remeasure_is_not_successful(tmp_path, no_db, monkeypatch):
    epoch = tmp_path / "R1"
    _slot(epoch, "B0", code="class Net:\n    a = 1\n", accuracy=0.60)
    args = _args(tmp_path)
    candidates, _ = lp.screen_round(epoch, CONF, args, {})
    run, _ = _fake_nneval({"GB0": None, "R": 0.3})
    monkeypatch.setattr(lp, "_run_nneval", run)
    lp.confirm(candidates, args, 1, tmp_path / "work", lp.ReferenceRuns(tmp_path / "refs.json"))
    assert candidates[0]["decision"] == "remeasure_failed"


def test_harvest_writes_only_saved_successes_and_tunes_from_lemur(tmp_path, no_db, monkeypatch):
    epoch = tmp_path / "R1"
    _slot(epoch, "B0", code="class Net:\n    a = 1\n", accuracy=0.60)
    _slot(epoch, "B1", code="class Net:\n    b = 1\n", accuracy=0.65)
    _slot(epoch, "B2", code="class Net:\n    c = 1\n", accuracy=0.30)
    args = _args(tmp_path)
    run, _ = _fake_nneval({"GB0": 0.6, "GB1": 0.66, "R": 0.45})
    monkeypatch.setattr(lp, "_run_nneval", run)
    written = []

    def fake_write(successful, args, work_dir):
        written.extend(c["slot"].name for c in successful)
        # nn-dataset accepts B0 and rejects B1 on its own run
        return [{"model_dir": str(work_dir / "lemur_write" / "B0"), "status": "saved",
                 "name": "t-abc", "accuracy": 0.61},
                {"model_dir": str(work_dir / "lemur_write" / "B1"), "status": "rejected",
                 "error": "AccuracyException"}]

    monkeypatch.setattr(lp, "write_to_lemur", fake_write)
    info = lp.harvest_successful_pairs(None, args, epoch, 1, {"round": 1})
    assert written == ["B0", "B1"]
    assert info["successful_saved"] == 1
    assert info["counts"] == {"successful": 1, "lemur_rejected": 1, "not_above_reference": 1}
    report = json.loads((epoch / "lemur_pairs" / "report.json").read_text())
    assert {o["slot"]: o["status"] for o in report["outcomes"]}["B1"] == "lemur_rejected"
    pairs = lp.PairManifest(args.lemur_pairs).load()
    assert [p["gen_nn"] for p in pairs] == ["t-abc"]
    # Tuning reads the code from LEMUR, never from the epoch directory.
    monkeypatch.setattr(lp, "lemur_code", lambda name: "class Net:\n    from_db = 1\n")
    records = lp.load_tuning_records(args.lemur_pairs)
    assert records[0]["completion"] == "<nn>\nclass Net:\n    from_db = 1\n</nn>"
    monkeypatch.setattr(lp, "lemur_code", lambda name: None)
    assert lp.load_tuning_records(args.lemur_pairs) == []


def test_same_network_from_two_prompts_keeps_both_pairs(tmp_path, no_db, monkeypatch):
    """Two prompts yield identical code: the writer saves the first and reports the
    second as a duplicate; both are confirmed pairs and both point at the one row."""
    epoch = tmp_path / "R1"
    same = "class Net:\n    a = 1\n"
    _slot(epoch, "B0", code=same, accuracy=0.60, source="ref-a")
    _slot(epoch, "B1", code=same, accuracy=0.61, source="ref-b")
    args = _args(tmp_path)
    run, _ = _fake_nneval({"GB0": 0.6, "GB1": 0.62, "R": 0.45})
    monkeypatch.setattr(lp, "_run_nneval", run)

    def fake_write(successful, args, work_dir):
        return [{"model_dir": str(work_dir / "lemur_write" / "B0"), "status": "saved",
                 "name": "t-same", "accuracy": 0.61},
                {"model_dir": str(work_dir / "lemur_write" / "B1"), "status": "duplicate",
                 "name": "t-same"}]

    monkeypatch.setattr(lp, "write_to_lemur", fake_write)
    info = lp.harvest_successful_pairs(None, args, epoch, 1, {"round": 1})
    assert info["counts"] == {"successful": 1, "successful_already_in_lemur": 1}
    assert info["successful_saved"] == 2 and info["new_in_lemur"] == 1
    pairs = lp.PairManifest(args.lemur_pairs).load()
    assert sorted((p["source_nn"], p["gen_nn"]) for p in pairs) == [("ref-a", "t-same"), ("ref-b", "t-same")]


def test_harvest_disabled_without_flag(tmp_path):
    args = _args(tmp_path, lemur_pairs_harvest=False)
    assert lp.harvest_successful_pairs(None, args, tmp_path, 1, {}) == {"enabled": False}


def test_floor_is_nn_dataset_rule():
    assert lp.passes_floor(0.121, "img-classification", "cifar-10")
    assert not lp.passes_floor(0.12, "img-classification", "cifar-10")
