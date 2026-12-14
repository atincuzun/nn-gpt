"""Write successful generations to LEMUR the way NNEval does with save_to_db on.

    python -m moe_cycle.lemur_writer SPEC.json RESULT.json

SPEC is a list of {model_dir, task, dataset, metric, prm, prefix}; ``model_dir``
holds ``new_nn.py``. Per job, in a fresh process with the cycle's eval
environment:

1. nn-gpt ``Eval(save_to_db=True, save_path=model_dir)``: the interface checks,
   then nn-dataset ``check_nn``, which trains under ``prm``, applies the
   dataset's accuracy floor and only then writes the stat JSON and the database
   rows. ``allow_existing`` skips Eval's 10 GB full-table duplicate scan; the
   same check is done first, by ``nn.id``, with one indexed query.
2. nn-gpt ``copy_to_lemur``: stage the network and its statistics for
   submission, exactly as ``_write_success_outputs`` does.

A job that fails or is rejected writes ``error.txt`` and nothing else, as in
NNEval.
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path


def _write_one(job: dict) -> dict:
    from ab.gpt.util.Util import copy_to_lemur, read_py_file_as_string
    from ab.gpt.util.eval.Eval import Eval

    from moe_cycle.lemur_pairs import lemur_name_for_id, lemur_stat_accuracies, nn_id

    model_dir = Path(job["model_dir"])
    code_file = model_dir / "new_nn.py"
    code = read_py_file_as_string(str(code_file))
    existing = lemur_name_for_id(nn_id(code))
    if existing is not None:
        (model_dir / "error.txt").write_text(f"NN already exists (as {existing})\n", encoding="utf-8")
        return {"status": "duplicate", "name": existing}
    evaluator = Eval(
        model_source_package=str(model_dir),
        task=job["task"], dataset=job["dataset"], metric=job["metric"],
        prm=dict(job["prm"]), save_to_db=True, prefix=job.get("prefix"),
        save_path=str(model_dir), allow_existing=True,
    )
    try:
        result = evaluator.evaluate(str(code_file))
    except Exception as exc:  # nn-dataset's AccuracyException included
        (model_dir / "error.txt").write_text(
            f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}", encoding="utf-8")
        return {"status": "rejected", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
    name, accuracy = str(result[0]), float(result[1])
    stored = lemur_name_for_id(nn_id(code))
    if stored is None:
        # check_nn trained but did not save: nn-dataset judged it below its floor.
        (model_dir / "error.txt").write_text(
            f"Not saved by nn-dataset (accuracy {accuracy})\n", encoding="utf-8")
        return {"status": "rejected", "error": f"not saved by nn-dataset (accuracy {accuracy})",
                "accuracy": accuracy}
    copy_to_lemur(model_dir, stored, job["task"], job["dataset"], job["metric"])
    epoch = int(job["prm"].get("epoch", 1))
    return {
        "status": "saved", "name": stored, "accuracy": accuracy,
        "stat_accuracies": lemur_stat_accuracies(stored, job["dataset"], epoch),
    }


def main() -> None:
    spec, out = Path(sys.argv[1]), Path(sys.argv[2])
    results = []
    for job in json.loads(spec.read_text(encoding="utf-8")):
        try:
            outcome = _write_one(job)
        except Exception as exc:
            outcome = {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:300]}"}
            traceback.print_exc()
        print(f"[LEMUR-WRITE] {job['model_dir']}: {outcome}", flush=True)
        results.append({"model_dir": job["model_dir"], **outcome})
        out.write_text(json.dumps(results, indent=1), encoding="utf-8")
    out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
