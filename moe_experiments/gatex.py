"""Queue + report for the on-policy gate study (out/gatex).

Follow-up to the moex study. moex trained every gate on the fixed LEMUR corpus
(rendered with the *train* prompt config) and never on the model's own
outputs, so CV accuracy could reach a gate only through outer selection. Here
gates also train on an experience buffer of the LLM's own measured CV models
(``moe_cycle/experience.py``), and generation runs on int8_per_expert (~3.7x
the moex throughput, so more prompts per measurement).

    python moe_experiments/gatex.py --plan
    setsid nohup .venv/bin/python -u moe_experiments/gatex.py --stages p1 \
        > logs/gatex/dispatch.log 2>&1 < /dev/null &
    python moe_experiments/gatex.py --report        # rebuild out/gatex/report.md

p1  pilot on the 40 held-out prompts (moex seeds 24..63, never generated from;
    the experience buffer holds only seeds 0..23): does gate training on the
    model's own successes transfer to unseen prompts, against a seed-matched
    frozen model and against corpus-only training, and does a higher-capacity
    gate architecture use the experience better than the native linear router?

q*  QLoRA setting: the backbone is loaded 4-bit NF4 (bitsandbytes, double
    quantization; experts NF4), adapters are plain LoRA (never DoRA). Tuning
    data are successful (reference -> generated) pairs only
    (``moe_cycle/lemur_pairs.py``): confirmed by re-measurement against the
    reference under the same protocol, saved to LEMUR through nn-dataset's own
    ``check_nn``, read back from the database for tuning. Everything else is
    treated as nn-gpt / nn-dataset treat bad scores: never saved, never trained on.

q0  smoke test of that loop (few prompts, few steps).
q1  closed loop, 3 rounds: harvest on T2 (80 prompts) with the current model ->
    successful pairs into LEMUR -> tune on the arm's own pairs -> measure the 40
    held-out prompts. Gate architectures (native linear, catalog 02) and a QLoRA
    adapter tuned on the same kind of data, against a seed-matched 4-bit frozen model.
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import socket
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import zlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from moe_experiments.dispatch import MODEL, PYTHON, experiment_env, select_gpu  # noqa: E402

OUT = ROOT / "out" / "gatex"
LOGS = ROOT / "logs" / "gatex"
EXPERIENCE = OUT / "experience.jsonl"
HELDOUT = OUT / "seed_prompts_heldout.json"
TRAIN2 = OUT / "seed_prompts_train2.json"
VERIFY = OUT / "seed_prompts_verify.json"
LAYERS = [str(layer) for layer in range(16, 24)]

COMMON = [
    "--model", MODEL,
    "--adapter", "out/lfm25_nn_gate_adapter",
    "--gate-expert-quant", "int8_per_expert",
    "--device-map", "cuda:0",
    "--dtype", "bfloat16",
    "--dataset", "cifar-10",
    "--conf-keys", "improve_classification_only",
    "--temperature", "0.2", "--top-k", "80", "--top-p", "0.9",
    "--nn-train-epochs", "1",
    "--fixed-eval-hyperparameters", json.dumps({"batch": 64, "transform": "norm_32_flip"}),
    "--pinned-seed-prompts",
    "--generation-max-new-tokens", "3072",
    "--max-length", "4096",
    "--max-prompts", "512",
    "--batch-size", "1",
    "--validation-steps", "16",
]
#: QLoRA setting: bitsandbytes NF4 backbone (experts NF4 as well) instead of int8 experts.
#: The NN adapter is merged in bf16 *before* quantization (merge_adapter_bf16.py):
#: merging it into already-NF4 weights rounds most of it away (0/8 valid, prose
#: instead of code, measured in the first q0 smoke).
# The path string is part of the stored gate conditions (base_model.path and the
# scorer version), so on another machine point GATEX_MERGED_MODEL at a path that
# reads exactly like the original (e.g. a symlink); see HANDOFF.md.
MERGED_BF16 = Path(os.environ.get("GATEX_MERGED_MODEL", str(ROOT / "out" / "lfm25_nn_gate_merged_bf16")))
COMMON_Q = ["--model", str(MERGED_BF16), "--load-in-4bit"] + [
    arg for i, arg in enumerate(COMMON)
    if arg not in ("--gate-expert-quant", "int8_per_expert", "--model", MODEL,
                   "--adapter", "out/lfm25_nn_gate_adapter")
]
REFERENCE_RUNS = OUT / "reference_runs.json"
HELDOUT_MEASURE = ["--test-nn", "40", "--generation-batch", "20"]
SEEDS_P = ["--seed", "42", "--gen-seed", "5000", "--gate-eval-seed", "5234"]
TRAIN_P = ["--epochs", "2", "--gate-train-steps", "150", "--grad-accum", "4",
           "--gate-learning-rate", "1e-4"]
EXPERIENCE_ONLY = ["--experience-file", str(EXPERIENCE), "--experience-mix", "1.0",
                   "--experience-select", "above_median"]


@dataclass
class Arm:
    stage: str
    name: str
    args: list[str]
    seed_file: Path = HELDOUT
    notes: str = ""
    kind: str = "experiment"
    extra_env: dict = field(default_factory=dict)
    common: list = field(default_factory=lambda: COMMON)
    #: Working directory of the arm process. nn-dataset finds its database from
    #: the cwd (first ancestor with ab/ and README.md), so a smoke arm can run
    #: against a database copy; code still comes from ROOT via PYTHONPATH.
    cwd: Path | None = None
    #: labels (stage/name) of arms that must be complete before this one starts
    after: tuple = ()
    #: extra arguments resolved when the arm starts (e.g. noise picks from the bank)
    args_fn: object = None
    #: extra completion test (e.g. a bank gate already scored by an earlier shard)
    done_if: object = None

    @property
    def output(self) -> Path:
        return OUT / self.stage / self.name

    @property
    def log(self) -> Path:
        return LOGS / self.stage / f"{self.name}.log"

    def complete(self) -> bool:
        if self.done_if is not None and self.done_if():
            return True
        if self.kind == "cycle":
            return (self.output / "nngpt" / "one_cycle_results.json").is_file()
        result = self.output / "experiment_result.json"
        if not result.is_file():
            return False
        try:
            return bool(json.loads(result.read_text(encoding="utf-8")).get("complete"))
        except (OSError, ValueError):
            return False

    def command(self) -> list[str]:
        prefix = f"gx-{self.stage}-{self.name}".replace("_", "-")
        if self.kind == "cycle":
            return [PYTHON, "-u", str(ROOT / "run_moe_gate_cycle.py"), "--output", str(self.output),
                    "--nn-name-prefix", prefix, *self.common, *self.args,
                    *(self.args_fn() if self.args_fn else [])]
        return [PYTHON, "-u", str(ROOT / "run_moe_experiment.py"), "--arm", self.name, "--stage", self.stage,
                "--output", str(self.output), "--nn-name-prefix", prefix, *self.common, *self.args]


def plan() -> list[Arm]:
    L = ["--layers", *LAYERS]
    return [
        Arm("p1", "frozen", [*SEEDS_P, *HELDOUT_MEASURE, "--gate-spec", "none", "--train", "none",
                             "--measure-initial", "--epochs", "2"],
            notes="seed-matched control: rounds 0-2 without any change"),
        Arm("p1", "native_exp", [*SEEDS_P, *HELDOUT_MEASURE, *L, *TRAIN_P, *EXPERIENCE_ONLY,
                                 "--gate-spec", "native", "--train", "gate"],
            notes="native linear router trained on own above-median experience"),
        Arm("p1", "native_corpus", [*SEEDS_P, *HELDOUT_MEASURE, *L, *TRAIN_P,
                                    "--gate-spec", "native", "--train", "gate"],
            notes="moex setting: native router trained on the LEMUR corpus only"),
        Arm("p1", "cat02_exp", [*SEEDS_P, *HELDOUT_MEASURE, *L, *TRAIN_P, *EXPERIENCE_ONLY,
                                "--gate-spec", "catalog:02-bottleneck-quarter-gelu",
                                "--train", "gate"],
            notes="higher-capacity gate architecture, same experience and budget"),
        Arm("c1", "collect_t2", ["--seed", "42", "--gen-seed", "7000", "--gate-eval-seed", "7234",
                                 "--test-nn", "80", "--generation-batch", "20",
                                 "--gate-spec", "none", "--train", "none", "--measure-initial",
                                 "--epochs", "1", "--experience-file", str(EXPERIENCE),
                                 "--experience-harvest"],
            seed_file=TRAIN2, notes="frozen model on T2 x 2 seeds, harvested into the buffer"),
        *q_plan(L),
        *q3_plan(L),
        *v_plan(L),
        *x3_plan(L),
    ]


def _loop(stage: str, name: str, harvest_nn: str, passes: str = "4") -> list[str]:
    return ["--harvest-seed-file", str(TRAIN2), "--harvest-test-nn", harvest_nn,
            "--lemur-pairs", str(OUT / stage / name / "pairs.jsonl"), "--lemur-pairs-harvest",
            "--lemur-reference-runs", str(REFERENCE_RUNS),
            "--experience-mix", "1.0", "--experience-max-passes", passes]


#: q2 trains every candidate gate on one fixed set of confirmed pairs, so the
#: outer loop compares architectures, not how much data existed when each was trained.
PAIRS_SNAPSHOT = OUT / "q2" / "pairs_snapshot_q1.jsonl"


def snapshot_q1_pairs() -> int:
    """Union (by pair key) of the q1 loop arms' manifests -> PAIRS_SNAPSHOT."""
    seen, lines = set(), []
    for name in ("native_loop", "cat02_loop", "qlora_loop"):
        manifest = OUT / "q1" / name / "pairs.jsonl"
        if not manifest.is_file():
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            if line.strip() and json.loads(line)["key"] not in seen:
                seen.add(json.loads(line)["key"])
                lines.append(line)
    PAIRS_SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    PAIRS_SNAPSHOT.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return len(lines)


def q_plan(L: list[str]) -> list[Arm]:
    smoke = ["--seed", "42", "--gen-seed", "5000", "--gate-eval-seed", "5234",
             "--test-nn", "4", "--generation-batch", "8", "--epochs", "1",
             "--gate-train-steps", "6", "--grad-accum", "2", "--gate-learning-rate", "1e-4",
             "--lemur-pairs-repeats", "2"]
    train_q = ["--epochs", "3", "--gate-train-steps", "150", "--grad-accum", "4",
               "--gate-learning-rate", "1e-4"]
    q = lambda stage, name, args, notes: Arm(stage, name, args, notes=notes, common=COMMON_Q)  # noqa: E731
    # q2: candidates are scored on the held-out prompts (selection set), trained on
    # the frozen q1 pair snapshot (T2 prompts), and the winner is tested later on V.
    outer = ["--seed", "42", "--gate-eval-seed", "5234", *L,
             *HELDOUT_MEASURE,
             "--gate-outer-search", "--measure-after-training", "--epochs", "1",
             "--gate-candidates", "12", "--gate-catalog-candidates", "2",
             "--gate-reuse-policy", "evaluate", "--gate-prompt-key", "reference_best",
             "--gate-train-steps", "150", "--gate-learning-rate", "1e-4",
             "--gate-max-new-tokens", "2048", "--gate-generation-attempts", "8",
             "--lemur-pairs", str(PAIRS_SNAPSHOT), "--experience-mix", "1.0",
             "--experience-max-passes", "4"]
    return [
        q("q0", "native_loop", [*smoke, *L, *_loop("q0", "native_loop", "8", "2"),
                                "--gate-spec", "native", "--train", "gate"],
          "smoke: one harvest/confirm/save/tune/measure round, native gate"),
        q("q0", "qlora_loop", [*smoke, *_loop("q0", "qlora_loop", "8", "2"),
                               "--gate-spec", "none", "--train", "lora", "--lora-lr", "1e-4"],
          "smoke: same round with a QLoRA adapter instead of a gate"),
        q("q1", "frozen", [*SEEDS_P, *HELDOUT_MEASURE, "--gate-spec", "none", "--train", "none",
                           "--measure-initial", "--epochs", "3"],
          "4-bit seed-matched control, rounds 0-3 without any change"),
        q("q1", "native_loop", [*SEEDS_P, *HELDOUT_MEASURE, *L, *train_q,
                                *_loop("q1", "native_loop", "80"),
                                "--gate-spec", "native", "--train", "gate"],
          "closed loop, native linear router tuned on its own successful pairs"),
        q("q1", "cat02_loop", [*SEEDS_P, *HELDOUT_MEASURE, *L, *train_q,
                               *_loop("q1", "cat02_loop", "80"),
                               "--gate-spec", "catalog:02-bottleneck-quarter-gelu", "--train", "gate"],
          "closed loop, higher-capacity gate architecture"),
        q("q1", "qlora_loop", [*SEEDS_P, *HELDOUT_MEASURE, *train_q, *_loop("q1", "qlora_loop", "80"),
                               "--gate-spec", "none", "--train", "lora", "--lora-lr", "1e-4"],
          "closed loop, QLoRA adapter (r16, plain LoRA) instead of a gate"),
        # keepbest_sft ranks gates by yield (failed generations count as 0):
        # mean-of-valid ranks a gate with fewer valid models higher (plain's run:
        # 02-bottleneck 12/40 @ .636 above 01-additive 17/40 @ .611). plain ran
        # first with the default score; its LLM proposals were all invalid, so
        # the score only changed which reference its prompts showed.
        *[Arm("q2", name, [*outer, "--gate-store", str(OUT / "q2" / name / "gate_store"), *extra],
              kind="cycle", common=COMMON_Q, notes=note,
              extra_env={"NNGPT_GATE_SCORE": "yield"} if name == "keepbest_sft" else {})
          for name, extra, note in (
              ("keepbest_sft", ["--gate-carry-forward", "best", "--gate-author", "best",
                                "--gate-outer-sft", "--gate-sft-every", "3", "--gate-min-pairs", "1"],
               "outer loop: LLM-proposed gates, keep-best, QLoRA proposer SFT on gate pairs"),
              ("plain", [], "outer-loop control: proposals without keep-best or proposer SFT"),
          )],
    ]


def _gpu_free_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, check=True).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def _wait_for_gpu(min_free: int = 15000) -> None:
    if os.environ.get("GATEX_SKIP_GPU_WAIT") == "1":
        return  # e.g. under SLURM: the allocation already reserves the GPU
    while True:
        free = _gpu_free_mib()
        if free is None or free >= min_free:
            return
        print(f"[GATEX] waiting for GPU ({free} MiB free)", flush=True)
        time.sleep(60)


_REPORT_LOCK = threading.Lock()


def _run_arm(arm: Arm, env: dict, retries: int, slot: str = "") -> bool:
    """Run one arm (with retries) in its own process; True when it completed."""
    label = f"{arm.stage}/{arm.name}"
    where = (f" on GPU slot {slot} (CUDA_VISIBLE_DEVICES={env.get('CUDA_VISIBLE_DEVICES')})"
             if slot != "" else "")
    for attempt in range(retries + 1):
        if slot == "":
            _wait_for_gpu()
        arm.output.mkdir(parents=True, exist_ok=True)
        arm.log.parent.mkdir(parents=True, exist_ok=True)
        command = arm.command()
        (arm.output / "command.json").write_text(json.dumps(
            {"command": command, "seed_file": str(arm.seed_file),
             "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES")}, indent=1), encoding="utf-8")
        started = time.monotonic()
        print(f"[GATEX] {datetime.now():%Y-%m-%d %H:%M:%S} start {label} (attempt {attempt + 1}){where} "
              f"-> {arm.log}", flush=True)
        with open(arm.log, "a", encoding="utf-8") as log:
            log.write(f"\n##### {datetime.now():%Y-%m-%d %H:%M:%S} attempt {attempt + 1}{where}\n")
            log.flush()
            code = subprocess.run(command, cwd=arm.cwd or ROOT, env=env, stdout=log,
                                  stderr=subprocess.STDOUT).returncode
        hours = (time.monotonic() - started) / 3600
        if code == 0 and arm.complete():
            print(f"[GATEX] done {label} in {hours:.2f} h{where}", flush=True)
            return True
        print(f"[GATEX] {label} exited {code} after {hours:.2f} h{where}", flush=True)
        time.sleep(60)
    return False


def _update_report() -> None:
    with _REPORT_LOCK:
        try:
            write_report()
        except Exception as exc:  # a report problem must never stop the queue
            print(f"[GATEX] report not updated ({type(exc).__name__}: {exc})", flush=True)


def run(arms: list[Arm], retries: int, gpus: list[str] | None = None, *,
        claim: bool = False, all_arms: list[Arm] | None = None) -> None:
    """Run the arms one after another, or with ``gpus`` one arm per GPU at a time.

    Gate measurements are independent, so a job with two GPUs scores two arms at
    once: each arm process runs its whole inner loop (gate training, CV-model
    generation, CV training) on one GPU of the job, exactly as on a single GPU,
    so the scores do not depend on how many GPUs the job had. ``gpus`` index the
    job's GPUs (the inherited CUDA_VISIBLE_DEVICES), like GATEX_GPU.

    With ``claim`` every GPU of every job (several SLURM jobs may run gatex at
    once) takes the next arm whose ``after`` arms are complete from one shared
    queue, claimed through ``<arm>/.claim``; see _claim_next.
    """
    base_env = experiment_env()
    inherited = os.environ.get("CUDA_VISIBLE_DEVICES")
    by_label = {f"{a.stage}/{a.name}": a for a in (all_arms or arms)}
    done, failed, pending = [], [], []
    for arm in arms:
        label = f"{arm.stage}/{arm.name}"
        if arm.complete():
            print(f"[GATEX] skip {label} (complete)", flush=True)
            done.append(label)
        else:
            pending.append(arm)
    slots = list(gpus or [""])
    work: queue.Queue = queue.Queue()
    for arm in pending:
        work.put(arm)
    lock = threading.Lock()

    def deps_done(arm: Arm) -> bool:
        return all(by_label[d].complete() for d in arm.after if d in by_label)

    def deps_failed(arm: Arm) -> bool:
        return any(d in by_label and _arm_failed(by_label[d]) for d in arm.after)

    def next_arm(slot: str, skip: frozenset = frozenset()) -> Arm | None:
        if not claim:
            try:
                return work.get_nowait()
            except queue.Empty:
                return None
        while True:
            arm = _claim_next(pending, deps_done, slot, skip)
            if arm is not None:
                return arm
            remaining = [a for a in pending if not a.complete() and not _arm_failed(a)]
            waiting = [a for a in remaining if not deps_done(a) and not deps_failed(a)]
            takeable = [a for a in remaining if deps_done(a) and _claim_state(a) != "held"
                        and f"{a.stage}/{a.name}" not in skip]
            if not waiting and not takeable:
                return None  # everything left is complete, failed or running elsewhere
            time.sleep(120)

    def worker(slot: str) -> None:
        slot_env = {"CUDA_VISIBLE_DEVICES": select_gpu(inherited, slot)} if slot != "" else {}
        quick_failures = 0
        quick_failed: set[str] = set()  # arms that failed within minutes on this GPU
        while True:
            arm = next_arm(slot, frozenset(quick_failed))
            if arm is None:
                return
            env = {**base_env, **slot_env, "NNGPT_SEED_FILE": str(arm.seed_file), **arm.extra_env}
            started = time.monotonic()
            ok = False
            stop = threading.Event()
            if claim:
                threading.Thread(target=_claim_heartbeat, args=(arm, stop), daemon=True).start()
            try:
                ok = _run_arm(arm, env, retries, slot)
            except Exception as exc:  # a launch error fails this arm, not the GPU worker
                print(f"[GATEX] {arm.stage}/{arm.name} could not run on slot {slot}: "
                      f"{type(exc).__name__}: {exc}", flush=True)
            finally:
                stop.set()
                quick = not ok and (time.monotonic() - started) < 360 * (retries + 1)
                if claim:
                    _claim_release(arm, ok, quick)
            label = f"{arm.stage}/{arm.name}"
            # count quick failures of DIFFERENT arms: one broken arm must not retire a GPU
            quick_failures = quick_failures + (label not in quick_failed) if quick else 0
            if quick:
                quick_failed.add(label)
            if quick_failures >= 2 and len(slots) > 1:
                # e.g. an uncorrectable ECC error: every arm on this GPU dies while
                # loading. Stop feeding it and leave the arm to the healthy GPUs.
                print(f"[GATEX] GPU slot {slot}: {quick_failures} arms in a row failed within "
                      f"minutes; retiring this slot (check the GPU)", flush=True)
                if not claim:
                    work.put(arm)
                return
            with lock:
                (done if ok else failed).append(f"{arm.stage}/{arm.name}")
            _update_report()

    if len(slots) == 1:
        worker(slots[0])
    else:
        print(f"[GATEX] {len(pending)} arm(s) over GPU slots {slots} (one arm per GPU at a time"
              f"{', shared claim queue' if claim else ''})", flush=True)
        threads = []
        for slot in slots:
            thread = threading.Thread(target=worker, args=(slot,), name=f"gpu-slot-{slot}")
            thread.start()
            threads.append(thread)
            time.sleep(20)  # stagger the LLM loads
        for thread in threads:
            thread.join()
    print(f"[GATEX] queue finished: {len(done)} done, {len(failed)} failed {failed}", flush=True)


# ---------------------------------------------------------------- shared claim queue

#: a claim whose heartbeat is older than this belongs to a job that died or hit its limit
CLAIM_STALE_SECONDS = 900
CLAIM_HEARTBEAT_SECONDS = 60
#: an arm that failed this many times is not claimed again (remove <arm>/.failed to retry)
CLAIM_MAX_ATTEMPTS = 3


@contextlib.contextmanager
def _claims_locked():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / ".claims.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _claim_state(arm: Arm) -> str:
    """'free', 'held' (fresh heartbeat) or 'stale'."""
    try:
        age = time.time() - (arm.output / ".claim").stat().st_mtime
    except FileNotFoundError:
        return "free"
    return "held" if age < CLAIM_STALE_SECONDS else "stale"


def _arm_failed(arm: Arm) -> bool:
    return (arm.output / ".failed").is_file()


def _claim_next(pending: list[Arm], deps_done, slot: str, skip: frozenset = frozenset()) -> Arm | None:
    """Claim the first arm (plan order) that is not complete, not failed, not held and ready."""
    with _claims_locked():
        for arm in pending:
            if f"{arm.stage}/{arm.name}" in skip:
                continue
            if arm.complete() or _arm_failed(arm) or not deps_done(arm):
                continue
            state = _claim_state(arm)
            if state == "held":
                continue
            arm.output.mkdir(parents=True, exist_ok=True)
            if state == "stale":
                print(f"[GATEX] taking over stale claim of {arm.stage}/{arm.name}: "
                      f"{(arm.output / '.claim').read_text(encoding='utf-8', errors='replace')[:200]}",
                      flush=True)
            (arm.output / ".claim").write_text(json.dumps({
                "job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
                "pid": os.getpid(), "slot": slot,
                "since": datetime.now().isoformat(timespec="seconds")}), encoding="utf-8")
            return arm
    return None


def _claim_heartbeat(arm: Arm, stop: threading.Event) -> None:
    while not stop.wait(CLAIM_HEARTBEAT_SECONDS):
        try:
            os.utime(arm.output / ".claim")
        except OSError:
            pass


def _claim_release(arm: Arm, ok: bool, quick: bool) -> None:
    """Drop the claim; count a real failure (not a broken-GPU quick failure) toward .failed."""
    with _claims_locked():
        (arm.output / ".claim").unlink(missing_ok=True)
        if ok or quick:
            return
        attempts_path = arm.output / ".attempts"
        try:
            attempts = int(attempts_path.read_text(encoding="utf-8").strip() or 0) + 1
        except (OSError, ValueError):
            attempts = 1
        attempts_path.write_text(str(attempts), encoding="utf-8")
        if attempts >= CLAIM_MAX_ATTEMPTS:
            (arm.output / ".failed").write_text(
                f"failed {attempts} times; see {arm.log}\n", encoding="utf-8")
            print(f"[GATEX] {arm.stage}/{arm.name} failed {attempts} times: not claimed again", flush=True)


# ---------------------------------------------------------------- report

# q3: the gate bank and the closed gate loop on LEMUR (moe_cycle/gate_lemur.py).
# One fixed set of scoring conditions for every gate: 30 CV models from the
# held-out prompts, 1 CV epoch, gate trained 150 steps on the frozen q1 pair
# snapshot, scored by yield; gates are saved to LEMUR (task moe-gate) when they
# pass nn-dataset's good(). The proposer trains on LEMUR gate pairs.
#: Smoke runs use a copy of the LEMUR database here (needs ab -> nn-gpt/ab symlink,
#: README.md and db/ab.nn.db; see HANDOFF.md). Override with GATEX_SMOKE_ROOT.
SMOKE_ROOT = Path(os.environ.get("GATEX_SMOKE_ROOT", "/tmp/claude-1002/s/178615092583/scratchpad/gsmoke"))


def _q3_scoring(L: list[str], mode: str, *, smoke: bool = False) -> list[str]:
    size = (["--test-nn", "8", "--generation-batch", "8", "--gate-train-steps", "6"] if smoke else
            ["--test-nn", "40", "--generation-batch", "20", "--gate-train-steps", "150"])
    return ["--seed", "42", "--gate-eval-seed", "5234", *L, *size,
            "--gate-outer-search", "--measure-after-training", "--epochs", "1",
            "--gate-reuse-policy", "evaluate", "--gate-learning-rate", "1e-4",
            # Gate training data: nn-gpt's NNGenPrompt corpus from LEMUR
            # (--train-prompt-config, default NN_gen.json), as Tune builds it;
            # no pre-saved pair file.
            "--gate-score-objective", "yield", "--gate-lemur-save",
            "--gate-scoring-adapters", mode]


def _q3_loop(stage: str, name: str, *, smoke: bool = False, sft: bool = True,
             persist: str = "none") -> list[str]:
    """Outer loop arm: 3 cycles x 18 gate designs (smoke: 2 x 2), LEMUR data.

    Every loop trains only on the bank, the noise re-measures and its own
    gates (--gate-lemur-sources), so loops are compared on equal data.
    """
    cycle = (["--gate-candidates", "4", "--gate-sft-every", "2", "--gate-sft-steps", "4",
              "--gate-generation-attempts", "2", "--gate-confirm-repeats", "1"] if smoke else
             ["--gate-candidates", "54", "--gate-sft-every", "18", "--gate-generation-attempts", "8",
              "--gate-confirm-repeats", "2"])
    if smoke and persist != "none":
        # the untuned LLM's designs are nearly always invalid at smoke size, so the
        # first cycle uses two catalog gates as designs to exercise promotion
        cycle += ["--gate-catalog-candidates", "2", "--gate-seed-list", "5", "9"]
    else:
        cycle += ["--gate-catalog-candidates", "0"]
    # The LoRA learns from every gate in LEMUR, as nn-gpt learns from all of LEMUR:
    # the only filters are Gate_improve.json's nn_prefixes ("gate-") and equal
    # measurement conditions (nn-gpt's keep_same). No run-name filter.
    return [*cycle, *(["--gate-outer-sft", "--gate-sft-at-start"] if sft else []),
            "--gate-pairs-source", "lemur",
            "--gate-author", "native", "--gate-prompt-key", "reference_best",
            "--gate-max-new-tokens", "2048", "--gate-persist", persist,
            "--gate-store", str(OUT / stage / name / "gate_store")]


NOISE_SEEDS = (("noise_r0", 42, 5234), ("noise_r1", 1042, 6234), ("noise_r2", 2042, 7234),
               ("noise_r3", 3042, 8234), ("noise_r4", 4042, 9234))
#: (seed, gate-eval seed) of the repeats of the original-router step check
ROUTER_SEEDS = ((42, 5234), (1042, 6234), (2042, 7234))
#: (seed, gate-eval seed) of the q4c confirmation repeats 3..7 (q4t used ROUTER_SEEDS[:2])
Q4C_SEEDS = ((2042, 7234), (3042, 8234), (4042, 9234), (5042, 10234), (6042, 11234))
#: (seed, gate-eval seed) of the two runs of every outer-loop arm
LOOP_SEEDS = ((42, 5234), (5042, 10234))
#: the bank is scored in two shards so a two-GPU job scores both halves at once
BANK_SHARDS = ("bank_a", "bank_b")


def _arm_dirs(stage: str, arm: str) -> list[Path]:
    """Output directories holding an arm's gates; 'bank' and 'noise' cover all their arms."""
    root = OUT / stage
    if arm == "bank":
        return ([root / name for name in ("bank", *BANK_SHARDS)]
                + sorted(d for d in root.glob("bank_g*") if "__" not in d.name))
    if arm == "noise":
        return sorted(d for d in root.glob("noise_r*") if d.is_dir() and "__" not in d.name)
    return [root / arm]


def _scored_in(stage: str, shards: tuple[str, ...], gate: str):
    """done_if for a per-gate bank arm: the gate already has a score in an earlier bank shard."""
    def done() -> bool:
        for shard in shards:
            for path in (OUT / stage / shard / "gate_store").glob("*/record.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if record.get("seed_name") == gate and _score(record) is not None:
                    return True
        return False
    return done


def _noise_pick_args(stage: str, pick: int, bank_picks: int):
    """Arguments of a noise arm, resolved at its start: pick 0 = original router,
    1.. = bank gates spread from the lowest to the highest bank score."""
    def args() -> list[str]:
        gates = ["baseline", *noise_gate_names(stage, bank_picks)]
        return ["--gate-seed-list", gates[pick]]
    return args


def _loop_runs(stage: str, bases: tuple[str, ...]) -> list[str]:
    """Run names of outer-loop arms: replicates <base>_s1, <base>_s2 (older single runs: <base>)."""
    root = OUT / stage
    runs = []
    for base in bases:
        runs += [base] if (root / base).is_dir() else []
        runs += sorted(d.name for d in root.glob(f"{base}_s*") if d.is_dir())
    return runs


def noise_gate_names(stage: str, count: int) -> list[str]:
    """Bank gates spread over the score range (lowest .. highest) for re-measuring."""
    scored = []
    for path in (p for d in _arm_dirs(stage, "bank") for p in (d / "gate_store").glob("*/record.json")):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        score = (record.get("score") or {}).get("accuracy")
        if record.get("kind") == "seed" and record.get("seed_name") and isinstance(score, float):
            scored.append((score, record["seed_name"]))
    scored.sort()
    if not scored:
        from moe_cycle.gate_catalog import GATE_CATALOG

        return [name for name, _ in GATE_CATALOG[:count]]
    picks = sorted({round(i * (len(scored) - 1) / max(count - 1, 1)) for i in range(count)})
    return [scored[i][1] for i in picks]


def q3_plan(L: list[str]) -> list[Arm]:
    from moe_cycle.gate_catalog import GATE_CATALOG

    def arm(stage, name, args, notes, smoke, *, draw=None, after=(), args_fn=None, done_if=None):
        if smoke:  # keep smoke gates out of the real gate archive
            args = [*args, "--gate-archive-dir", str(SMOKE_ROOT / "gate_archive")]
        # CV-model prompts: nn-gpt's own seed draw (Seed.pin_generation_seeds): a random
        # LEMUR draw made when the arm starts, kept for the rest of that run (also on
        # resume) and recorded in the arm's directory. Arms sharing ``draw`` (one bank
        # half, one router repeat, one noise repeat) get the same prompts, so their
        # gates are compared on equal prompts.
        key = draw or f"{stage}/{name}"
        return Arm(stage, name, args, kind="cycle", common=COMMON_Q, notes=notes,
                   seed_file=OUT / stage / name / "generation_seeds.json",
                   extra_env={"NNGPT_SEED_FILE_EXTERNAL": "0",
                              "NNGPT_SEED_SHUFFLE": str(zlib.crc32(key.encode()) % 100000)},
                   cwd=SMOKE_ROOT if smoke else None, after=tuple(after), args_fn=args_fn,
                   done_if=done_if)

    arms = []
    for stage, smoke in (("q3s", True), ("q3", False)):
        store = lambda name: ["--gate-store", str(OUT / stage / name / "gate_store")]  # noqa: E731
        catalog = [entry[0] for entry in GATE_CATALOG][:2 if smoke else 50]
        half = len(catalog) // 2
        # Bank: one arm per catalog gate, so any free GPU of any job can take one. The
        # gates of each half share one prompt draw (as the two-shard bank did); gates
        # already scored by the bank_a/bank_b shards count as done.
        bank_labels = []
        for index, gate in enumerate(catalog):
            run_name = f"bank_g{index + 1:02d}"
            bank_labels.append(f"{stage}/{run_name}")
            arms.append(arm(stage, run_name, [*_q3_scoring(L, "off", smoke=smoke),
                                              "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                              "--gate-seed-list", gate, *store(run_name)],
                            f"gate bank: {gate} scored once and saved to LEMUR", smoke,
                            draw=f"{stage}/{BANK_SHARDS[0] if index < half else BANK_SHARDS[1]}",
                            done_if=_scored_in(stage, BANK_SHARDS, gate)))
        # Inner-loop check: the original router trained 0 / 150 / 600 steps (smoke 0 / 6),
        # 3 repeats; each repeat's step counts share one prompt draw (paired comparison).
        for rep, (seed, eval_seed) in enumerate(ROUTER_SEEDS[:1 if smoke else 3]):
            for steps in (("0", "6") if smoke else ("0", "150", "600")):
                run_name = f"router_s{steps}_r{rep}"
                arms.append(arm(stage, run_name, [*_q3_scoring(L, "off", smoke=smoke),
                                                  "--gate-train-steps", steps, "--seed", str(seed),
                                                  "--gate-eval-seed", str(eval_seed),
                                                  "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                                  "--gate-seed-list", "baseline", *store(run_name)],
                                f"original router, {steps} gate-training steps, repeat {rep}", smoke,
                                draw=f"{stage}/router_r{rep}"))
        # Noise: the original router + bank gates spread from the lowest to the highest
        # bank score (picked when the arm starts, after the whole bank), each re-measured in
        # every repeat; one arm per (repeat, pick), one prompt draw per repeat.
        picks = 3 if smoke else 6
        noise_labels = []
        for rep, (_, seed, eval_seed) in enumerate(NOISE_SEEDS):
            for pick in range(picks):
                run_name = f"noise_r{rep}_p{pick}"
                noise_labels.append(f"{stage}/{run_name}")
                arms.append(arm(stage, run_name, [*_q3_scoring(L, "off", smoke=smoke),
                                                  "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                                  "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                                  *store(run_name)],
                                f"noise: repeat {rep}, pick {pick} (0 = original router, then bank gates "
                                "lowest..highest)", smoke, draw=f"{stage}/noise_r{rep}",
                                after=bank_labels, args_fn=_noise_pick_args(stage, pick, picks - 1)))
        for name, mode, sft, persist, note in (
            ("loop_nosft", "off", False, "none", "L0 control: the LLM designs gates without any fine-tuning"),
            ("loop_off", "off", True, "none", "L1: fine-tuned on LEMUR pairs, designer adapter OFF while scoring"),
            ("loop_frozen", "frozen", True, "none", "L2: as L1 but the designer adapter stays on (frozen) while scoring"),
            ("loop_persist", "off", True, "design", "L3: as L1 + promotion with confirmation; designs under the persisted gate"),
            ("loop_stack", "off", True, "stack", "L4: as L3 + new gates inherit the persisted gate (stacking)"),
            ("loop_full", "frozen", True, "stack", "L5: everything kept: as L4 + designer adapter on (frozen) while scoring"),
        ):
            for rep, (seed, eval_seed) in enumerate(LOOP_SEEDS[:1 if smoke else 2]):
                run_name = f"{name}_s{rep + 1}"
                arms.append(arm(stage, run_name, [*_q3_scoring(L, mode, smoke=smoke),
                                                  "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                                  *_q3_loop(stage, run_name, smoke=smoke, sft=sft,
                                                            persist=persist)],
                                f"{note} (run {rep + 1})", smoke, after=[*bank_labels, *noise_labels]))
    # Throughput check of the GPU-slot scheduler (smoke database): the same 4 catalog
    # gates scored on one GPU (bench_1gpu) and split over two GPUs at once (bench_a + bench_b).
    bench_names = [entry[0] for entry in GATE_CATALOG][:4]
    bench_size = ["--test-nn", "8", "--generation-batch", "8", "--gate-train-steps", "30"]
    for bench, part in (("bench_1gpu", bench_names), ("bench_a", bench_names[:2]), ("bench_b", bench_names[2:])):
        arms.append(arm("q3b", bench, [*_q3_scoring(L, "off", smoke=True), *bench_size,
                                       "--gate-candidates", str(len(part)),
                                       "--gate-catalog-candidates", str(len(part)),
                                       "--gate-seed-list", *part,
                                       "--gate-store", str(OUT / "q3b" / bench / "gate_store")],
                        f"throughput check: {len(part)} gates", True))
    # Outer-loop LoRA SFT smoke under parallel arms (smoke database): an L1-like arm
    # (designer adapter off while scoring) and L5-like arms (adapter frozen while scoring
    # + stack). Each scores 4 catalog gates, runs one QLoRA SFT batch on pairs of those
    # gates, then scores 2 LLM designs. Pairs come from the run's own gate store
    # ('store'): the smoke database holds no gate above nn-dataset's floor, so the LEMUR
    # query (covered by test/test_gate_lemur.py) would leave SFT with nothing.
    # loop_full_b: as loop_full with its own prompt draw (loop_full's draw gave 0 valid
    # CV models for every gate, so it had no pairs and never ran SFT).
    loop_smoke = ["--test-nn", "8", "--generation-batch", "8", "--gate-train-steps", "30",
                  "--gate-candidates", "6", "--gate-catalog-candidates", "4",
                  "--gate-seed-list", *bench_names, "--gate-sft-every", "4", "--gate-sft-steps", "8",
                  "--gate-min-pairs", "1", "--gate-generation-attempts", "2",
                  "--gate-confirm-repeats", "1", "--gate-pairs-source", "store"]
    for name, mode, persist in (("loop_off", "off", "none"), ("loop_full", "frozen", "stack"),
                                ("loop_full_b", "frozen", "stack")):
        arms.append(arm("q3l", name, [*_q3_scoring(L, mode, smoke=True),
                                      *_q3_loop("q3l", name, smoke=True, sft=True, persist=persist),
                                      *loop_smoke, "--gate-store", str(OUT / "q3l" / name / "gate_store")],
                        f"outer-loop LoRA SFT smoke ({name}, scoring adapters {mode}, persist {persist})",
                        True))
    # q4t: are the new gates worse than the original router, or does the inner-loop gate
    # training hide them? The same 6 gates under 3 gate-training settings, 2 repeats, 100 CV
    # models per measurement, one shared prompt draw (comparisons are paired), plus the
    # untrained original router as reference.
    gate_files = OUT / "q4t_gates"
    test_gates = {"router": ["--gate-seed-list", "baseline"],
                  "hw38": ["--gate-seed-list", "38-bottleneck-layernorm"],
                  "hw09": ["--gate-seed-list", "09-grouped-experts"],
                  **{key: ["--gate-seed-list", str(gate_files / f"{key}.py")]
                     for key in ("llm_a990", "llm_6412", "llm_2eb8")}}
    settings = {"cur": [],                                         # NN_gen.json, lr 1e-4 (as in q3)
                "lowlr": ["--gate-learning-rate", "1e-5"],          # same data, 10x smaller steps
                "own": ["--train-prompt-config", "NN_gen_own.json"]}  # the LLM's own working CV models
    size = ["--test-nn", "100", "--generation-batch", "25"]
    for rep, (seed, eval_seed) in enumerate(ROUTER_SEEDS[:2]):
        runs = [(f"{gate}_{setting}_r{rep}", [*picked, *extra])
                for gate, picked in test_gates.items() for setting, extra in settings.items()]
        runs.append((f"router_untrained_r{rep}", ["--gate-seed-list", "baseline", "--gate-train-steps", "0"]))
        for run_name, extra in runs:
            arms.append(arm("q4t", run_name, [*_q3_scoring(L, "off"), *size,
                                              "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                              "--gate-candidates", "1",
                                              "--gate-catalog-candidates", "1", *extra,
                                              "--gate-store", str(OUT / "q4t" / run_name / "gate_store")],
                            f"training-settings test: {run_name}", False, draw="q4t/prompts"))
    # q4c: confirmation of the q4t leader. Fixed before any q4c result: LLM-designed 6412 at
    # lr 1e-5, the untrained original router and the router at lr 1e-5, 5 more repeats each
    # (7 with q4t's two), on q4t's CV prompts (same draw), settings identical to q4t. The test
    # is the paired difference 6412 - untrained router per repeat (same seeds); confirmed if
    # its 95 % interval lies above 0.
    contenders = {"llm_6412_lowlr": ["--gate-seed-list", str(gate_files / "llm_6412.py"),
                                     "--gate-learning-rate", "1e-5"],
                  "router_untrained": ["--gate-seed-list", "baseline", "--gate-train-steps", "0"],
                  "router_lowlr": ["--gate-seed-list", "baseline", "--gate-learning-rate", "1e-5"]}
    for rep, (seed, eval_seed) in enumerate(Q4C_SEEDS, start=2):
        for name, extra in contenders.items():
            run_name = f"{name}_r{rep}"
            arms.append(arm("q4c", run_name, [*_q3_scoring(L, "off"), *size,
                                              "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                              "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                              *extra, "--gate-store", str(OUT / "q4c" / run_name / "gate_store")],
                            f"confirmation: {run_name}", False, draw="q4t/prompts"))
    # q6t (18 Dec 2026): gate training with float32 master weights (--gate-master-weights
    # fp32). Every earlier gate was trained by AdamW directly on its bf16 parameters, which
    # rounds most updates away: in q4t/q4c only ~13 % of the router weights changed at all at
    # lr 1e-5 (relative change 0.0024), ~77 % at lr 1e-4, unevenly by weight size. The q4t/q4c
    # measurement repeated with the fix: 3 gates x 4 settings x 3 repeats, 100 CV models, on
    # q4t's CV prompts with the seeds of q4t r0/r1 and q4c r2, so every run pairs with an
    # untrained-router run of the same seeds (q4t/router_untrained_r0, r1, q4c/..._r2).
    # Fixed before the results: the setting with the highest mean paired difference to the
    # untrained router over its 9 runs is the gate training of the next stages.
    q6_settings = {"m5": ["--gate-learning-rate", "1e-5"],
                   "m4": ["--gate-learning-rate", "1e-4"],
                   "m5own": ["--gate-learning-rate", "1e-5", "--train-prompt-config", "NN_gen_own.json"],
                   "m4own": ["--gate-learning-rate", "1e-4", "--train-prompt-config", "NN_gen_own.json"]}
    for rep, (seed, eval_seed) in enumerate(ROUTER_SEEDS):
        for gate in ("router", "llm_6412", "hw09"):
            for setting, extra in q6_settings.items():
                run_name = f"{gate}_{setting}_r{rep}"
                arms.append(arm("q6t", run_name, [*_q3_scoring(L, "off"), *size,
                                                  "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                                  "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                                  *test_gates[gate], *extra, "--gate-master-weights", "fp32",
                                                  "--gate-store", str(OUT / "q6t" / run_name / "gate_store")],
                                f"fp32 gate-training test: {run_name}", False, draw="q4t/prompts"))
    # q6c (18 Dec 2026): confirmation at the setting q6t chose (fp32 master weights, lr 1e-5,
    # NN_gen). In q6t's 3 repeats the new designs scored above the router trained the same
    # way (6412 +0.019, 3 of 3; hand-written 09 +0.018, 2 of 3). 4 more repeats each with the
    # seeds of q4c r3..r6, for which untrained-router runs exist, so with q6t r0..r2 there are
    # 7 paired repeats per gate. Rule fixed before any q6c result: a design is confirmed
    # better than the router trained the same way if the 95 % interval of the paired
    # difference (design - router at this setting) lies above 0, Holm-corrected for the 2
    # designs; the difference to the untrained router is reported alongside.
    for rep, (seed, eval_seed) in enumerate(Q4C_SEEDS[1:], start=3):
        for gate in ("router", "llm_6412", "hw09"):
            run_name = f"{gate}_m5_r{rep}"
            arms.append(arm("q6c", run_name, [*_q3_scoring(L, "off"), *size,
                                              "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                              "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                              *test_gates[gate], "--gate-learning-rate", "1e-5",
                                              "--gate-master-weights", "fp32",
                                              "--gate-store", str(OUT / "q6c" / run_name / "gate_store")],
                            f"confirmation at fp32 lr 1e-5: {run_name}", False, draw="q4t/prompts"))
    # q6r (19 Dec 2026): independent replication for LLM gate 6412 at the chosen gate training
    # (fp32 master weights, lr 1e-5, NN_gen). q6c (7 pairs) gave 6412 - untrained router
    # +0.010 (95 % interval -0.005 to +0.026) and 6412 - router trained the same way +0.010
    # (-0.004 to +0.024), not confirmed; the sd of the paired differences (~0.017) needs
    # about 27 pairs for 80 % power at +0.010. 28 new repeats with new seeds on a new CV-prompt
    # draw (q6r/prompts), the three gates paired per repeat; no earlier data enters the test.
    # Rule fixed before any q6r result: primary test 6412 - untrained router, confirmed if
    # the 95 % interval of the mean paired difference lies above 0; only if it is, secondary
    # test 6412 - router trained the same way, same criterion (fixed-sequence, alpha 0.05).
    Q6R_REPEATS = 28
    q6r_gates = {"llm_6412": [*test_gates["llm_6412"], "--gate-learning-rate", "1e-5"],
                 "router_untrained": ["--gate-seed-list", "baseline", "--gate-train-steps", "0"],
                 "router": ["--gate-seed-list", "baseline", "--gate-learning-rate", "1e-5"]}
    for rep in range(Q6R_REPEATS):
        seed, eval_seed = 20_000 + 1_000 * rep, 70_000 + 1_000 * rep
        for gate, extra in q6r_gates.items():
            run_name = f"{gate}_r{rep:02d}"
            arms.append(arm("q6r", run_name, [*_q3_scoring(L, "off"), *size,
                                              "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                              "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                              *extra, "--gate-master-weights", "fp32",
                                              "--gate-store", str(OUT / "q6r" / run_name / "gate_store")],
                            f"replication: {run_name}", False, draw="q6r/prompts"))
    # q6p and q5 (18 Dec 2026) use the gate training and the designer LoRA chosen by the
    # rules fixed before the q6t and q5t results (moe_experiments/q3_scripts/q6_decide.py,
    # which writes out/gatex/q6_choice.json); without that file neither stage is planned.
    # q6p: the q5 start pool measured under that gate training, once per gate on q4t's CV
    # prompts with the seeds of q4t r0 (pairs with the untrained router r0): the 50
    # hand-written gates and the 20 best LLM-designed gates in LEMUR (export_pool_gates.py),
    # without hand-written 09 and LLM 6412, which q6t measured. Saved to LEMUR.
    # q5: conditions L0 (control), L1 and L3, 10 cycles x 200 designs, after the pool.
    choice = q6_choice()
    if choice is not None:
        seed, eval_seed = ROUTER_SEEDS[0]
        entries = ([(f"hw{name[:2]}", name) for name, _ in GATE_CATALOG if name != "09-grouped-experts"]
                   + [(path.stem[:12], str(path)) for path in sorted((OUT / "q6p_gates").glob("llm_*.py"))
                      if not path.stem.startswith("llm_6412")])
        pool_runs = []
        for short, entry in entries:
            run_name = f"{short}_{choice['setting']}"
            arms.append(arm("q6p", run_name, [*_q3_scoring(L, "off"), *size,
                                              "--seed", str(seed), "--gate-eval-seed", str(eval_seed),
                                              "--gate-candidates", "1", "--gate-catalog-candidates", "1",
                                              "--gate-seed-list", entry, *choice["gate_args"],
                                              "--gate-master-weights", "fp32",
                                              "--gate-store", str(OUT / "q6p" / run_name / "gate_store")],
                            f"start pool ({choice['setting']}): {entry}", False, draw="q4t/prompts"))
            pool_runs.append(f"q6p/{run_name}")
        # q5 only after q6_go.py found a real spread between the pool gates (rule fixed
        # before the q6p results: estimated sd of the true gate scores >= 0.01); with all
        # gates scoring alike q5 could not show architectural improvement.
        if choice.get("q5_go"):
            arms += q5_arms(L, arm, conditions=("L0", "L1", "L3"),
                            extra=[*choice["gate_args"], *choice["lora_args"]], after=tuple(pool_runs))
    # q5t (18 Dec 2026): the outer loop at test size before q5, with the designer LoRA at
    # nn-gpt's iterative-pipeline defaults (lr 1e-5, 5 epochs; cli.py). 40 designs each for
    # L0 (no LoRA) and L1; q5ta = L1 with LoRA on every linear layer of LFM2 instead of the
    # Tune names. Checks that the LLM writes valid <hp> with its gates and that the LoRA
    # raises the share of working designs (q3: 0 of 108 without LoRA). Gate training as in
    # the stored bank (bf16, --gate-master-weights none) so that the existing LEMUR gates
    # are the prompt references and LoRA pairs; 4 CV models per gate, nothing saved.
    q5t_size = ["--test-nn", "4", "--generation-batch", "4", "--gate-train-steps", "150"]
    arms += q5_arms(L, arm, stage="q5t", conditions=("L0", "L1"), cycles=1, parts=2, designs=20,
                    size=q5t_size, extra=["--gate-master-weights", "none"], save=False)
    arms += q5_arms(L, arm, stage="q5ta", conditions=("L1",), cycles=1, parts=2, designs=20,
                    size=q5t_size, save=False,
                    extra=["--gate-master-weights", "none", "--gate-sft-target-modules",
                           "q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"])
    # q5s: the same stage at test size on the real LEMUR without saving to it (4 CV models
    # per gate pool with every other count): checks adapter hand-over, kept-gate import,
    # re-measurement and LoRA continuation across steps before q5 runs at full size.
    arms += q5_arms(L, arm, stage="q5s", conditions=("L1", "L2", "L4"), cycles=2, parts=2,
                    designs=2, size=["--test-nn", "4", "--generation-batch", "4",
                                     "--gate-train-steps", "150"],
                    extra=["--gate-sft-steps", "4", "--gate-confirm-repeats", "1"], save=False,
                    # a hand-written gate as each part's first design, so the end steps have a
                    # scored design to import and re-measure even if every LLM design fails
                    part_extra=["--gate-catalog-candidates", "1", "--gate-seed-list", "09-grouped-experts"])
    return arms


# ---------------------------------------------------------------- q5: L0-L5 at scale
#
# The outer-loop conditions of q3 with more data: 10 cycles x 200 gate designs per
# condition, 100 CV models per gate measurement. A cycle is spread over all GPUs:
#
#   <cond>_init       LoRA training on all comparable LEMUR gate pairs (L1-L5); with a
#                     kept gate (L3-L5) the original router is first measured 3 times
#   <cond>_cKK_pPP    10 parts x 20 designs, each on its own GPU, all with the cycle's
#                     LoRA adapter (and kept gate); every scored gate goes to LEMUR
#   <cond>_cKK_end    L3-L5: the cycle's best design (over all parts) is re-measured
#                     twice and kept if its mean beats the kept gate; then the next LoRA
#                     training (L1-L5), which the next cycle's parts start from
#
# All conditions share LEMUR, as nn-gpt does: every prompt draw and every LoRA training
# sees the gates of every condition measured under its conditions. The CV-model prompts
# are one nn-gpt draw for the whole stage, so every gate is measured on the same prompts.
Q5_CYCLES, Q5_PARTS, Q5_DESIGNS = 10, 10, 20
Q5_CONDITIONS = (
    ("L0", "off", False, "none", "no LoRA training (control)"),
    ("L1", "off", True, "none", "LoRA training; LoRA off while scoring"),
    ("L2", "frozen", True, "none", "LoRA training; LoRA on (not trained) while scoring"),
    ("L3", "off", True, "design", "as L1; keeps a gate once it wins re-measurement and designs under it"),
    ("L4", "off", True, "stack", "as L3; new gates start from the kept gate's weights"),
    ("L5", "frozen", True, "stack", "as L4 with the LoRA on while scoring"),
)
# 20 CV-model prompts per generation batch: at 25, prompts of up to ~14,500 tokens ran out of GPU
# memory (q4t), and Chatbot.chat_batch then generated that batch one prompt at a time.
Q5_SIZE = ["--test-nn", "100", "--generation-batch", "20", "--gate-train-steps", "150"]
#: GPU allocator setting for q5 runs: lets PyTorch reuse reserved but fragmented memory
#: (6 GiB of it at the q4t out-of-memory errors); no effect on what is computed.
Q5_ENV = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
#: --gate-sft-every larger than any part: a part never trains the LoRA itself
Q5_NO_BOUNDARY = "1000000"


Q6_CHOICE = OUT / "q6_choice.json"


def q6_choice() -> dict | None:
    """Gate training and designer LoRA for q6p/q5, written by q6_decide.py (None before)."""
    if not Q6_CHOICE.is_file():
        return None
    return json.loads(Q6_CHOICE.read_text(encoding="utf-8"))


def _q5_store(name: str, stage: str = "q5") -> Path:
    return OUT / stage / name / "gate_store"


def _q5_import_gate(source: Path, source_id: int, store: Path, *, kind: str,
                    outer_cycle: int | None) -> int:
    """Copy one measured gate (code, record, trained weights) into another gate store."""
    from moe_cycle.gate_store import (_checkpoint_path, _load_index, _write_index, gate_dir,
                                      next_gate_id)

    source_dir = gate_dir(source, source_id)
    record = json.loads((source_dir / "record.json").read_text(encoding="utf-8"))
    new_id = next_gate_id(store)
    target = store / source_dir.name
    if target.exists():
        target = store / f"{source_dir.name}-g{new_id}"
    target.mkdir(parents=True)
    for name in ("gate.py", "stats.json", "proposal_prompt.txt"):
        if (source_dir / name).is_file():
            shutil.copy2(source_dir / name, target / name)
    weights = _checkpoint_path(source_dir)
    if weights is not None:
        shutil.copytree(weights, target / "weights")
    record.update(gate_id=new_id, kind=kind, outer_cycle=outer_cycle,
                  imported_from={"store": str(source), "gate_id": source_id, "directory": source_dir.name})
    (target / "record.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    index = _load_index(store)
    entry = dict(_load_index(source).get(str(source_id)) or {})
    entry.update(directory=target.name, name=target.name, kind=kind)
    index[str(new_id)] = entry
    _write_index(store, index)
    return new_id


def _q5_best_design(stores: list[Path]) -> tuple[Path, int, float] | None:
    """The highest-scoring measured design over the parts of a cycle."""
    from moe_cycle.gate_persist import _score, finished_records

    best = None
    for store in stores:
        for record in finished_records(store):
            if record.get("kind") not in ("llm", "pool", "seed") or record.get("failure"):
                continue
            if not isinstance((record.get("score") or {}).get("accuracy"), float):
                continue
            if best is None or _score(record) > best[2]:
                best = (store, record["gate_id"], _score(record))
    return best


def q5_prepare(store: Path, source: Path | None, *, persist: bool,
               parts: list[Path] = ()) -> int:
    """Set up a q5 gate store from the condition's previous step (once; resumes keep it).

    Copies the LoRA adapter (proposer/) and, with a kept gate, its state and the
    kept gate itself; for an end-of-cycle step also the cycle's best design.
    Returns the number of designs imported for re-measurement (0 or 1).
    """
    from moe_cycle.gate_persist import load_state, save_state
    from moe_cycle.gate_store import latest_trained_checkpoint

    marker = store / ".q5_prepared.json"
    if marker.is_file():
        return int(json.loads(marker.read_text(encoding="utf-8")).get("designs", 0))
    store.mkdir(parents=True, exist_ok=True)
    note: dict = {"source": str(source) if source else None}
    if source is not None:
        if (source / "proposer" / "adapter").is_dir():
            shutil.copytree(source / "proposer", store / "proposer", dirs_exist_ok=True)
            note["proposer"] = json.loads((source / "proposer" / "lineage.json").read_text(encoding="utf-8")) \
                if (source / "proposer" / "lineage.json").is_file() else True
        state = load_state(source) if persist else None
        if state is not None:
            state = dict(state)
            if state.get("gate_id") is not None:
                kept = _q5_import_gate(source, state["gate_id"], store, kind="kept", outer_cycle=None)
                weights = latest_trained_checkpoint(store, kept)
                state.update(gate_id=kept, weights=str(weights) if weights else None)
            state["baseline_gate_id"] = None  # an id of the source store, meaningless here
            save_state(store, state)
            note["kept_gate"] = state.get("name")
    designs = 0
    best = _q5_best_design(list(parts)) if parts else None
    if best is not None:
        _q5_import_gate(best[0], best[1], store, kind="llm", outer_cycle=0)
        designs = 1
        note["best_design"] = {"store": str(best[0]), "gate_id": best[1], "score": best[2]}
    note["designs"] = designs
    marker.write_text(json.dumps(note, indent=2, default=str), encoding="utf-8")
    return designs


def _q5_part_args(store: Path, source: Path | None, persist: bool):
    def args() -> list[str]:
        q5_prepare(store, source, persist=persist)
        return []
    return args


def _q5_end_args(store: Path, source: Path, persist: bool, parts: list[Path]):
    def args() -> list[str]:
        if q5_prepare(store, source, persist=persist, parts=parts if persist else []):
            # the imported design completes "cycle 0" of this store: its boundary
            # re-measures it (promotion), then trains the LoRA
            return ["--gate-candidates", "1", "--gate-sft-every", "1"]
        return ["--gate-candidates", "0", "--gate-sft-at-start", "--gate-sft-every", Q5_NO_BOUNDARY]
    return args


def q5_arms(L: list[str], arm, *, stage: str = "q5", conditions: tuple = (), cycles: int = Q5_CYCLES,
            parts: int = Q5_PARTS, designs: int = Q5_DESIGNS, size: list = Q5_SIZE,
            extra: list = (), part_extra: list = (), save: bool = True,
            after: tuple = ()) -> list[Arm]:
    """The q5 steps; ``after``: arms that must be complete before any condition starts."""
    steps, parts_list = [], []
    store = lambda name: _q5_store(name, stage)  # noqa: E731
    for index, (cond, mode, sft, persist, note) in enumerate(Q5_CONDITIONS):
        if conditions and cond not in conditions:
            continue
        kept = persist != "none"
        # Gate training hyperparameters as nn-gpt handles a CV model's prm (gate_hparams.py):
        # LLM designs carry their own <hp> (lr, momentum); gates without an LLM answer (the
        # original router as kept gate, imported/seed gates) use lr 1e-5, the best setting
        # for every gate in q4t (lr 1e-4 held new gates back: 0.086 vs 0.137 on average).
        common = ["--seed", "42", "--gate-eval-seed", "5234", *L, "--gate-outer-search",
                  "--measure-after-training", "--epochs", "1", "--gate-reuse-policy", "evaluate",
                  "--gate-hparams", "llm", "--gate-learning-rate", "1e-5",
                  "--gate-score-objective", "yield",
                  *(["--gate-lemur-save"] if save else []), "--gate-scoring-adapters", mode, *size,
                  "--gate-generation-attempts", "8", "--gate-confirm-repeats", "2",
                  "--gate-catalog-candidates", "0", *(["--gate-outer-sft"] if sft else []),
                  "--gate-pairs-source", "lemur", "--gate-author", "native",
                  "--gate-prompt-key", "reference_best", "--gate-max-new-tokens", "2048",
                  "--gate-persist", persist, *extra]
        source = None
        previous_parts: list[str] = []
        if sft:
            init = f"{cond}_init"
            steps.append(arm(stage, init, [*common, "--gate-candidates", "0", "--gate-sft-at-start",
                                          "--gate-sft-every", Q5_NO_BOUNDARY,
                                          "--gate-store", str(store(init))],
                             f"{stage} {cond} ({note}): first LoRA training"
                             + ("; original router measured 3 times as the kept gate" if kept else ""),
                             False, draw=f"{stage}/prompts", after=list(after)))
            source = store(init)
        start_after = [f"{stage}/{cond}_init"] if sft else list(after)
        for cycle in range(cycles):
            names = [f"{cond}_c{cycle:02d}_p{part:02d}" for part in range(parts)]
            for part, name in enumerate(names):
                seed = 10_000 + 1_000 * index + 100 * cycle + part
                parts_list.append((cycle, part, index, arm(
                    stage, name, [*common, "--seed", str(seed), "--gate-eval-seed", str(seed + 50_000),
                                 "--gate-candidates", str(designs), "--gate-sft-every", Q5_NO_BOUNDARY,
                                 *part_extra, "--gate-store", str(store(name))],
                    f"{stage} {cond} ({note}): cycle {cycle}, part {part}: {designs} gate designs",
                    False, draw=f"{stage}/prompts", after=start_after or previous_parts,
                    args_fn=_q5_part_args(store(name), source, kept) if (sft or kept) else None)))
            previous_parts = [f"{stage}/{name}" for name in names]
            last = cycle == cycles - 1
            if sft and (kept or not last):
                end = f"{cond}_c{cycle:02d}_end"
                steps.append(arm(stage, end, [*common, "--gate-store", str(store(end))],
                                 f"{stage} {cond} ({note}): end of cycle {cycle}"
                                 + (": best design re-measured, then" if kept else ":") + " LoRA training",
                                 False, draw=f"{stage}/prompts", after=previous_parts,
                                 args_fn=_q5_end_args(store(end), source, kept,
                                                      [store(name) for name in names])))
                source = store(end)
                start_after = [f"{stage}/{end}"]
            else:
                start_after = []
    # blocking steps first: a free GPU takes a ready LoRA/end step before more parts;
    # parts by cycle, then part, then condition, so the conditions advance together
    parts_list.sort(key=lambda item: item[:3])
    arms = [*steps, *(item[3] for item in parts_list)]
    for a in arms:
        a.extra_env.update(Q5_ENV)
    return arms


def _gate_dir_with_weights(store: Path, record_path: Path) -> tuple[Path, Path] | None:
    gate = record_path.parent
    weights = gate / "weights"
    if (gate / "gate.py").is_file() and (weights / "gate_weights.pt").is_file():
        return gate / "gate.py", weights
    return None


def exam_contenders(stage: str) -> list[tuple[str, list[str], str]]:
    """(arm name, gate args, note) for the final exam of a q3 stage's results."""
    root = OUT / stage
    contenders = [("frozen", ["--gate-spec", "none"], "the LLM with its original router, untouched")]

    def best_in(arm: str, kinds: tuple[str, ...], name: str | None = None):
        best = None
        for arm_dir in _arm_dirs(stage, arm):
            for path in (arm_dir / "gate_store").glob("*/record.json"):
                try:
                    record = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                score = (record.get("score") or {}).get("accuracy")
                if record.get("failure") or record.get("kind") not in kinds or not isinstance(score, float):
                    continue
                if name is not None and record.get("seed_name") != name:
                    continue
                files = _gate_dir_with_weights(arm_dir / "gate_store", path)
                if files and (best is None or score > best[0]):
                    best = (score, files, record.get("gate_id"))
        return best

    def gate_arm(label, found, note):
        if found is None:
            return
        score, (gate_py, weights), gate_id = found
        contenders.append((label, ["--gate-spec", f"file:{gate_py}", "--gate-weights", str(weights)],
                           f"{note} (gate {gate_id}, inner-loop score {score:.4f})"))

    gate_arm("baseline_retrained", best_in("noise", ("seed",), name="00-baseline-native"),
             "original router architecture, retrained like every gate")
    gate_arm("bank_best", best_in("bank", ("seed",)), "best hand-designed gate of the bank")
    for arm in _loop_runs(stage, ("loop_nosft", "loop_off", "loop_frozen")):
        gate_arm(f"{arm}_best", best_in(arm, ("llm", "pool")), f"best gate designed in {arm}")
    for arm in _loop_runs(stage, ("loop_persist", "loop_stack", "loop_full")):
        export = root / arm / "persisted_gate"
        if (export / "gate.py").is_file() and (export / "weights" / "gate_weights.pt").is_file():
            contenders.append((f"{arm}_persisted", ["--gate-spec", f"file:{export / 'gate.py'}",
                                                    "--gate-weights", str(export / "weights")],
                               f"gate persisted by {arm} (promotion with confirmation)"))
    if stage == "q3":
        contenders.append(("q1_native_loop", ["--gate-spec", "native", "--gate-weights",
                                              str(OUT / "q1" / "native_loop" / "final_gate")],
                           "q1: original router tuned on the LLM's own successful CV models"))
    return contenders


def x3_plan(L: list[str]) -> list[Arm]:
    """Final exam of q3 (x3) and its smoke (x3s): V prompts, measure only."""
    arms = []
    for stage, source, smoke in (("x3s", "q3s", True), ("x3", "q3", False)):
        size = (["--test-nn", "4", "--generation-batch", "4", "--train", "none", "--measure-initial",
                 "--epochs", "0"] if smoke else [*V_MEASURE, *MEASURE_ONLY_V])
        for name, gate_args, note in exam_contenders(source):
            layers = [] if gate_args[1] == "none" else L
            arms.append(Arm(stage, name, [*SEEDS_V, *size, *layers, *gate_args], seed_file=VERIFY,
                            notes=note, common=COMMON_Q, cwd=SMOKE_ROOT if smoke else None))
    return arms


# v1: the final test on V (48 prompts never used for generation, tuning or
# selection), every contender re-measured from its saved weights with no further
# training, 3 sampling seed sets each (rounds 0-2 = gen seeds 9000-9002).
V_MEASURE = ["--test-nn", "48", "--generation-batch", "24"]
SEEDS_V = ["--seed", "42", "--gen-seed", "9000", "--gate-eval-seed", "5234"]
MEASURE_ONLY_V = ["--train", "none", "--measure-initial", "--epochs", "2"]
Q2_ARMS = ("keepbest_sft", "plain")


def q2_winner() -> dict | None:
    """Best q2 gate by yield on the held-out selection prompts, with trained weights.

    Scored gates are archived per arm under gate_archive/<model>/<arm>/; the
    score's ``mean_of_epoch_yields`` is recorded whatever objective the arm used.
    """
    best = None
    for archive in sorted((ROOT / "gate_archive").glob("*lfm25_nn_gate_merged_bf16")):
        for arm in Q2_ARMS:
            for record_path in sorted((archive / arm).glob("*/record.json")):
                gate_dir = record_path.parent
                if not (gate_dir / "weights" / "gate_weights.pt").is_file():
                    continue
                try:
                    score = json.loads(record_path.read_text(encoding="utf-8")).get("score") or {}
                except (OSError, ValueError):
                    continue
                value = score.get("mean_of_epoch_yields")
                if not isinstance(value, float):
                    continue
                if best is None or value > best["yield"]:
                    best = {"arm": arm, "dir": gate_dir, "yield": value,
                            "n_measured": score.get("n_measured"), "n_attempted": score.get("n_attempted")}
    return best


def v_plan(L: list[str]) -> list[Arm]:
    q1 = OUT / "q1"
    v = lambda name, args, notes: Arm("v1", name, [*SEEDS_V, *V_MEASURE, *args, *MEASURE_ONLY_V],  # noqa: E731
                                      seed_file=VERIFY, notes=notes, common=COMMON_Q)
    arms = [
        v("frozen", ["--gate-spec", "none"], "4-bit model, no change"),
        v("native_loop", [*L, "--gate-spec", "native", "--gate-weights", str(q1 / "native_loop" / "final_gate")],
          "q1 native router after 3 loop rounds (saved weights)"),
        v("cat02_loop", [*L, "--gate-spec", "catalog:02-bottleneck-quarter-gelu",
                         "--gate-weights", str(q1 / "cat02_loop" / "final_gate")],
          "q1 catalog-02 router after 3 loop rounds (saved weights)"),
        v("qlora_loop", ["--gate-spec", "none", "--lora-weights", str(q1 / "qlora_loop" / "final_lora.pt")],
          "q1 QLoRA adapter after 3 loop rounds (saved weights)"),
    ]
    winner = q2_winner()
    if winner is not None:
        arms.append(v("q2_best", [*L, "--gate-spec", f"file:{winner['dir'] / 'gate.py'}",
                                  "--gate-weights", str(winner["dir"] / "weights")],
                      f"q2 winner by held-out yield: {winner['arm']}/{winner['dir'].name} "
                      f"(yield {winner['yield']:.4f}, {winner['n_measured']}/{winner['n_attempted']})"))
    return arms


#: Which pair set each arm was tuned on (for the copy check); frozen has none.
TRAINED_ON = {
    "q1/native_loop": OUT / "q1" / "native_loop" / "pairs.jsonl",
    "q1/cat02_loop": OUT / "q1" / "cat02_loop" / "pairs.jsonl",
    "q1/qlora_loop": OUT / "q1" / "qlora_loop" / "pairs.jsonl",
    "v1/native_loop": OUT / "q1" / "native_loop" / "pairs.jsonl",
    "v1/cat02_loop": OUT / "q1" / "cat02_loop" / "pairs.jsonl",
    "v1/qlora_loop": OUT / "q1" / "qlora_loop" / "pairs.jsonl",
    "v1/q2_best": PAIRS_SNAPSHOT,
}


def novelty_rows(arms: dict, rows: list[dict]) -> list[dict]:
    """Slot rows where a measured model only counts if it is new.

    A valid model whose code is an exact copy of a pair the arm was tuned on, of
    a network that was in LEMUR before the study (not ``gx-``), or of an earlier
    slot in the same arm and round counts as a failure.  The generated networks
    of this model always look alike, so only exact copies are flagged.
    """
    import sqlite3

    from moe_cycle.lemur_pairs import lemur_db_file, nn_id

    with sqlite3.connect(lemur_db_file()) as db:
        pre_study = {row[0] for row in db.execute("select id from nn where name not like 'gx-%'")}
    trained_on = dict(TRAINED_ON)
    for key in arms:
        if key.startswith("x3/") and key != "x3/frozen":
            # every gate was trained on the q1 pair snapshot; the q1 router on q1's own pairs
            trained_on[key] = (OUT / "q1" / "native_loop" / "pairs.jsonl" if key == "x3/q1_native_loop"
                               else PAIRS_SNAPSHOT)
    trained: dict[str, set] = {}
    for key, path in trained_on.items():
        ids = set()
        if Path(path).is_file():
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    ids.add(json.loads(line).get("gen_id"))
        trained[key] = ids
    paths = {}
    for key, data in arms.items():
        for record in data.get("rounds", []):
            measured_path = (record.get("measurement") or {}).get("path")
            if measured_path:
                paths[(key, record.get("round"))] = Path(measured_path)
    seen: dict[tuple, set] = {}
    out = []
    for row in rows:
        row = dict(row)
        if row["accuracy"] is not None:
            code_file = paths.get((row["arm"], row["round"]), Path("/nonexistent")) / "synth_nn" / str(row["slot"]) / "new_nn.py"
            try:
                identity = nn_id(code_file.read_text(encoding="utf-8"))
            except OSError:
                identity = None
            bucket = seen.setdefault((row["arm"], row["round"]), set())
            if identity is None or identity in pre_study or identity in trained.get(row["arm"], ()) \
                    or identity in bucket:
                row["accuracy"] = None
            if identity is not None:
                bucket.add(identity)
        out.append(row)
    return out


def write_report() -> Path:
    from moe_experiments.analyze import contrast_line, load_arms, slot_table

    arms = load_arms(OUT)
    rows = slot_table(arms)
    lines = ["# On-policy gate study (out/gatex)", "",
             "Paired per (sampling seed, prompt); cells: mean A−B, 95% bootstrap CI over prompts, "
             "sign-flip permutation p, n. **yield** = accuracy with failures as 0, **valid** = "
             "trained-and-measured rate, **acc** = accuracy where both arms produced a model.", "",
             "## Arms by round", "",
             "| arm | round | valid | mean acc | yield | train loss first→last | experience rows | min |",
             "|---|---|---|---|---|---|---|---|"]
    for key, data in sorted(arms.items()):
        for record in data.get("rounds", []):
            summary = (record.get("measurement") or {}).get("summary") or {}
            training = record.get("training") or {}
            exp = training.get("experience") or {}
            fmt = lambda v: "—" if v is None else f"{v:.4f}"  # noqa: E731
            loss = (f"{training['loss_first10']:.3f}→{training['loss_last10']:.3f}"
                    if training.get("loss_first10") is not None else "—")
            minutes = round(((summary.get("seconds") or 0) + (training.get("seconds") or 0)) / 60)
            lines.append(f"| {key} | {record.get('round')} | {fmt(summary.get('valid_rate'))} | "
                         f"{fmt(summary.get('mean_accuracy'))} | {fmt(summary.get('yield_accuracy'))} | "
                         f"{loss} | {exp.get('rows', '—')} | {minutes} |")
    lines += ["", "## p1 — held-out prompts (rounds 1–2 pooled)", "",
              "| contrast (A − B) | yield | valid | acc |", "|---|---|---|---|"]
    trained = {1, 2}
    for label, a, b in (
        ("native_exp − frozen", "p1/native_exp", "p1/frozen"),
        ("native_corpus − frozen", "p1/native_corpus", "p1/frozen"),
        ("native_exp − native_corpus", "p1/native_exp", "p1/native_corpus"),
        ("cat02_exp − frozen", "p1/cat02_exp", "p1/frozen"),
        ("cat02_exp − native_exp", "p1/cat02_exp", "p1/native_exp"),
    ):
        line = contrast_line(rows, label, a, b, trained)
        if line:
            lines.append(line)
    lines += ["", "### round 2 only", "", "| contrast (A − B) | yield | valid | acc |", "|---|---|---|---|"]
    for label, a, b in (
        ("native_exp − frozen", "p1/native_exp", "p1/frozen"),
        ("cat02_exp − frozen", "p1/cat02_exp", "p1/frozen"),
        ("cat02_exp − native_exp", "p1/cat02_exp", "p1/native_exp"),
    ):
        line = contrast_line(rows, label, a, b, {2})
        if line:
            lines.append(line)
    lines += ["", "## q-stages — closed loop on successful LEMUR pairs (4-bit NF4, plain LoRA)", "",
              "Harvest = generation on the T2 prompts with the arm's current model; a pair is "
              "kept only if confirmed against the reference re-measured under the same protocol "
              "and saved to LEMUR by nn-dataset. Tuning uses the arm's accumulated pairs.", "",
              "| arm | round | harvest valid | candidates | successful (new in LEMUR) | "
              "pairs trained on | steps | held-out valid | held-out mean | held-out yield |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for key, data in sorted(arms.items()):
        if not key.startswith("q"):
            continue
        for record in data.get("rounds", []):
            harvest = record.get("harvest") or {}
            hsum = harvest.get("summary") or {}
            pairs = harvest.get("lemur_pairs") or {}
            training = record.get("training") or {}
            exp = training.get("experience") or {}
            summary = (record.get("measurement") or {}).get("summary") or {}
            fmt = lambda v: "—" if v is None else f"{v:.4f}"  # noqa: E731
            hv = (f"{hsum.get('n_measured')}/{hsum.get('n_slots')}" if hsum else "—")
            succ = (f"{pairs.get('successful_saved')} ({pairs.get('new_in_lemur')})"
                    if pairs.get("successful_saved") is not None else "—")
            lines.append(
                f"| {key} | {record.get('round')} | {hv} | {pairs.get('candidates', '—')} | {succ} | "
                f"{exp.get('rows', '—')} | {training.get('steps', '—')} | "
                f"{fmt(summary.get('valid_rate'))} | {fmt(summary.get('mean_accuracy'))} | "
                f"{fmt(summary.get('yield_accuracy'))} |")
    lines += ["", "### q1 — held-out prompts, rounds 1–3 pooled", "",
              "| contrast (A − B) | yield | valid | acc |", "|---|---|---|---|"]
    for label, a, b in (
        ("native_loop − frozen", "q1/native_loop", "q1/frozen"),
        ("cat02_loop − frozen", "q1/cat02_loop", "q1/frozen"),
        ("qlora_loop − frozen", "q1/qlora_loop", "q1/frozen"),
        ("cat02_loop − native_loop", "q1/cat02_loop", "q1/native_loop"),
        ("native_loop − qlora_loop", "q1/native_loop", "q1/qlora_loop"),
    ):
        line = contrast_line(rows, label, a, b, {1, 2, 3})
        if line:
            lines.append(line)
    lines += ["", "### q1 — round 3 only (after the most self-generated data)", "",
              "| contrast (A − B) | yield | valid | acc |", "|---|---|---|---|"]
    for label, a, b in (
        ("native_loop − frozen", "q1/native_loop", "q1/frozen"),
        ("cat02_loop − frozen", "q1/cat02_loop", "q1/frozen"),
        ("qlora_loop − frozen", "q1/qlora_loop", "q1/frozen"),
    ):
        line = contrast_line(rows, label, a, b, {3})
        if line:
            lines.append(line)
    novel = novelty_rows(arms, rows)
    lines += ["", "### q1 — NEW networks only, rounds 1–3 pooled", "",
              "A valid model that is an exact copy of a pair the arm was tuned on, of a "
              "pre-study LEMUR network, or of an earlier slot in the same round counts as a failure.", "",
              "| contrast (A − B) | yield | valid | acc |", "|---|---|---|---|"]
    for label, a, b in (
        ("native_loop − frozen", "q1/native_loop", "q1/frozen"),
        ("cat02_loop − frozen", "q1/cat02_loop", "q1/frozen"),
        ("qlora_loop − frozen", "q1/qlora_loop", "q1/frozen"),
        ("native_loop − qlora_loop", "q1/native_loop", "q1/qlora_loop"),
    ):
        line = contrast_line(novel, label, a, b, {1, 2, 3})
        if line:
            lines.append(line)
    for stage in ("q3", "q3s"):
        lines += _gate_section(stage)
    for exam in ("v1", "x3"):
        lines += _exam_section(exam, arms, rows, novel)
    report = OUT / "report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def _gate_records(stage: str, arm: str) -> list[dict]:
    out = []
    for path in (p for d in _arm_dirs(stage, arm) for p in (d / "gate_store").glob("*/record.json")):
        try:
            out.append(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return sorted(out, key=lambda r: r.get("gate_id") or 0)


def _score(record: dict) -> float | None:
    if record.get("failure"):
        return None
    value = (record.get("score") or {}).get("accuracy")
    return value if isinstance(value, float) else None


def _gate_section(stage: str) -> list[str]:
    """Gate-level results of a q3 stage: bank, noise, outer loops (inner-loop scores = yield)."""
    import statistics as st

    root = OUT / stage
    if not root.is_dir():
        return []
    lines = ["", f"## {stage} — gates (inner-loop score = yield over the CV models written with the gate)"]
    bank = [(r.get("seed_name"), _score(r)) for r in _gate_records(stage, "bank") if r.get("kind") == "seed"]
    scored = sorted([v for _, v in bank if v is not None])
    if bank:
        lines += ["", f"**bank**: {len(scored)}/{len(bank)} gates scored; "
                  + (f"min {scored[0]:.4f}, median {st.median(scored):.4f}, max {scored[-1]:.4f}, "
                     f"sd {st.pstdev(scored):.4f}; saved to LEMUR: "
                     f"{sum(1 for r in _gate_records(stage, 'bank') if (r.get('lemur') or {}).get('status') == 'saved')}"
                     if scored else "none scored")]
        top = sorted([b for b in bank if b[1] is not None], key=lambda b: -b[1])[:5]
        lines.append("top: " + ", ".join(f"{n} {v:.4f}" for n, v in top))
    router: dict[int, list[dict]] = {}
    for arm_dir in sorted(d for d in root.glob("router_s*_r*") if "__" not in d.name):
        router.setdefault(int(arm_dir.name.split("_")[1][1:]), []).extend(_gate_records(stage, arm_dir.name))
    if router:
        lines += ["", "**original router, gate-training steps** (inner-loop score per repeat; valid CV models):", "",
                  "| steps | scores | valid CV models | mean | sd |", "|---|---|---|---|---|"]
        for steps, recs in sorted(router.items()):
            recs = [r for r in recs if _score(r) is not None]  # failed measurements are not scores
            if not recs:
                continue
            values = [_score(r) for r in recs]
            valid = [f"{(r.get('score') or {}).get('n_measured')}/{(r.get('score') or {}).get('n_attempted')}"
                     for r in recs]
            lines.append(f"| {steps} | {', '.join(f'{v:.3f}' for v in values)} | {', '.join(valid)} | "
                         f"{st.mean(values):.4f} | {st.pstdev(values):.4f} |")
    yields: dict[str, list[float]] = {}
    means: dict[str, list[float]] = {}
    for arm in [d.name for d in _arm_dirs(stage, "noise")]:
        for r in _gate_records(stage, arm):
            if r.get("kind") == "seed" and _score(r) is not None:
                yields.setdefault(r.get("seed_name"), []).append(_score(r))
                mean_valid = (r.get("score") or {}).get("mean_of_epoch_means")
                if isinstance(mean_valid, float):
                    means.setdefault(r.get("seed_name"), []).append(mean_valid)
    if yields:
        lines += ["", "**noise** (the same gate measured again with new seeds and new LEMUR prompts):", "",
                  "| gate | yield per repeat | yield mean | yield sd | mean-of-valid mean | mean-of-valid sd |",
                  "|---|---|---|---|---|---|"]
        for name, values in sorted(yields.items()):
            valid_means = means.get(name) or []
            lines.append(f"| {name} | {', '.join(f'{v:.3f}' for v in values)} | {st.mean(values):.4f} | "
                         f"{st.pstdev(values):.4f} | "
                         + (f"{st.mean(valid_means):.4f} | {st.pstdev(valid_means):.4f} |" if valid_means else "— | — |"))

        def separation(groups: dict[str, list[float]]) -> str:
            groups = {k: v for k, v in groups.items() if len(v) >= 2}
            if len(groups) < 2:
                return "n/a"
            between = st.pstdev([st.mean(v) for v in groups.values()])
            within = st.mean([st.pstdev(v) for v in groups.values()])
            return f"{between / within:.2f}" if within > 0 else "inf"

        lines += ["", "separation of gates (sd of the gate means / mean sd of repeats of one gate; "
                  f"higher = the score tells gates apart better): yield {separation(yields)}, "
                  f"mean-of-valid {separation(means)}"]
    loops = sorted(d.name for d in root.iterdir()
                   if d.name.startswith("loop_") and (d / "gate_store").is_dir())
    if loops:
        lines += ["", "**outer loops** — per cycle: gate designs attempted / valid (scored) / saved; "
                  "score mean and best of the valid designs; bank median for reference "
                  + (f"{st.median(scored):.4f}" if scored else "n/a"), "",
                  "| loop | cycle | designs | valid | saved | mean | best | > bank median |", "|---|---|---|---|---|---|---|---|"]
        for arm in loops:
            designs = [r for r in _gate_records(stage, arm) if r.get("kind") in ("llm", "pool")]
            for cycle in sorted({r.get("outer_cycle") for r in designs if r.get("outer_cycle") is not None}):
                group = [r for r in designs if r.get("outer_cycle") == cycle]
                values = [v for v in (_score(r) for r in group) if v is not None]
                saved = sum(1 for r in group if (r.get("lemur") or {}).get("status") == "saved")
                above = sum(1 for v in values if scored and v > st.median(scored))
                lines.append(f"| {arm} | {cycle} | {len(group)} | {len(values)} | {saved} | "
                             f"{st.mean(values):.4f} | {max(values):.4f} | {above} |" if values else
                             f"| {arm} | {cycle} | {len(group)} | 0 | 0 | — | — | 0 |")
        for arm in [a for a in loops if a.startswith(("loop_persist", "loop_stack", "loop_full"))]:
            state_path = root / arm / "gate_store" / "persisted_gate.json"
            if state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                lines.append("")
                lines.append(f"{arm} persisted gate: {state.get('name')} (mean {state.get('mean', 0):.4f}); "
                             f"promotions: {len(state.get('history') or [])}; "
                             f"rejected: {len(state.get('rejected') or [])}")
    return lines


def _exam_section(exam: str, arms: dict, rows: list[dict], novel: list[dict]) -> list[str]:
    from moe_experiments.analyze import contrast_line

    lines: list[str] = []
    v_arms = sorted(key for key in arms if key.startswith(f"{exam}/"))
    if v_arms:
        v_rounds = {0, 1, 2}
        lines += ["", f"## {exam} — final test on V (48 never-used prompts × 3 sampling seed sets)", "",
                  "Every contender re-measured from saved weights, no further training.", "",
                  "| arm | valid (all) | NEW valid | mean acc (NEW) | yield (NEW) |", "|---|---|---|---|---|"]
        for key in v_arms:
            all_rows = [r for r in rows if r["arm"] == key and r["round"] in v_rounds]
            new_rows = [r for r in novel if r["arm"] == key and r["round"] in v_rounds]
            n = len(all_rows) or 1
            new_acc = [r["accuracy"] for r in new_rows if r["accuracy"] is not None]
            lines.append(
                f"| {key} | {sum(r['accuracy'] is not None for r in all_rows)}/{len(all_rows)} | "
                f"{len(new_acc)}/{len(new_rows)} | "
                f"{(sum(new_acc) / len(new_acc)) if new_acc else 0:.4f} | {sum(new_acc) / n:.4f} |")
        for title, table in (("all valid models", rows), ("NEW models only", novel)):
            lines += ["", f"### v1 contrasts — {title}", "",
                      "| contrast (A − B) | yield | valid | acc |", "|---|---|---|---|"]
            for reference in (f"{exam}/frozen", f"{exam}/baseline_retrained"):
                if reference not in arms:
                    continue
                for key in v_arms:
                    if key in (f"{exam}/frozen", reference):
                        continue
                    line = contrast_line(table, f"{key.split('/')[1]} − {reference.split('/')[1]}",
                                         key, reference, v_rounds)
                    if line:
                        lines.append(line)
            if f"{exam}/q2_best" in arms and f"{exam}/native_loop" in arms:
                line = contrast_line(table, "q2_best − native_loop", f"{exam}/q2_best",
                                     f"{exam}/native_loop", v_rounds)
                if line:
                    lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--report", action="store_true")
    parser.add_argument("--stages", default="p1")
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--retries", type=int, default=1)
    parser.add_argument("--claim", action="store_true",
                        help="share one dependency-aware queue with every other gatex (all jobs)")
    parser.add_argument("--first", nargs="*", default=[],
                        help="arm labels (stage/name) to take before the others")
    parser.add_argument("--gpus", default=os.environ.get("GATEX_GPUS"),
                        help="GPU slots of the job (e.g. 0,1): run one arm per GPU at a time")
    args = parser.parse_args()
    everything = plan()
    arms = [arm for arm in everything if arm.stage in set(args.stages.split(","))]
    if args.only:
        arms = [arm for arm in arms if f"{arm.stage}/{arm.name}" in set(args.only)]
    if args.report:
        print(write_report())
        return
    if args.plan:
        for arm in arms:
            state = "complete" if arm.complete() else "pending"
            print(f"{arm.stage}/{arm.name:16s} [{state}] {arm.notes}\n    {' '.join(arm.args)}"
                  + (" + <resolved at start>" if arm.args_fn else "")
                  + (f"\n    after: {len(arm.after)} arm(s)" if arm.after else ""))
        return
    os.chdir(ROOT)
    if any(arm.stage == "q2" for arm in arms):
        # Every q2 candidate trains on one frozen pair set: q1's confirmed pairs.
        count = snapshot_q1_pairs()
        print(f"[GATEX] q2 pair snapshot: {count} confirmed pair(s) -> {PAIRS_SNAPSHOT}", flush=True)
        if count == 0:
            print("[GATEX] no confirmed pairs from q1; q2 not started", flush=True)
            arms = [arm for arm in arms if arm.stage != "q2"]
    if args.first:
        first = set(args.first)
        arms = ([a for a in arms if f"{a.stage}/{a.name}" in first]
                + [a for a in arms if f"{a.stage}/{a.name}" not in first])
    run(arms, args.retries,
        [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else None,
        claim=args.claim, all_arms=everything)


if __name__ == "__main__":
    main()
