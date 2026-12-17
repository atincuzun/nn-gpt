"""Outer gate search orchestration for the MoE gate cycle."""

from __future__ import annotations

import json
import shutil
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

from .candidates import (
    _install_and_verify,
    _install_author_gate,
    _prepare_gate_candidate,
    _prepare_rematch_candidate,
    _prepare_catalog_candidate,
    _prepare_confirm_candidate,
    _select_author_gate_id,
)
from .context import (
    RunContext,
    _prepare_model_for_generation,
    _release_cuda_memory,
    _ts,
)
from .epochs import _run_epochs
from .gate_store import find_reusable_gate, protocol_metadata, structural_hash
from .morphism import _model_logits
from .phase_b_runner import _run_sft_batch_under_best_gate
from .records import _record_failed_candidate, _write_gate_record
from .gate_lemur import scorer_version, scoring_context
from .gate_persist import persisted_gate_id as _persisted_gate_id
from .phase_b_runner import _after_sft_checks


def _propose_gate(ctx: RunContext, gate_id: int, seen_hashes: set[str],
                  source: str | None = None) -> None:
    """Propose the next gate under the currently installed routing.

    With ``--gate-author native`` (and for round 0) that is the native router.
    With ``last``/``best`` the caller has already installed the corresponding
    trained gate, so the proposal is authored by the improved composite.

    With LEMUR as the data source the prompt is built as nn-gpt builds its
    generation prompts: a gate drawn at random from LEMUR (one per prompt, a
    fresh draw every outer cycle) with its score as the reference, and the
    highest score as the goal. Without LEMUR, the run's best gate is the
    reference. An empty store bootstraps from the baseline contract.

    With the ``pair`` prompt variant the framing is the one the Phase B
    proposer SFT trains on: the lower-scoring member of the best measured pair
    is the baseline and the higher member's accuracy is the goal.
    """
    from .gate_prompt import BASELINE_GATE_CODE
    from .gate_store import best_gate

    from .gate_hparams import hparams_from_record

    reference_source = ""
    reference_accuracy = None
    goal_accuracy = None
    reference_hparams = None
    ctx.reference_gate_id = None
    # With LEMUR as the data source the reference comes from the database too,
    # except when the successor inherits a local gate's trained weights
    # (carry-forward): then the shown reference must be that local gate.
    from_lemur = (getattr(ctx.args, "gate_pairs_source", "store") == "lemur"
                  and getattr(ctx.args, "gate_carry_forward", None) is None)
    persisted_reference = getattr(ctx.args, "gate_carry_forward", None) == "persisted"
    if getattr(ctx.args, "gate_prompt_key", "reference_best") == "pair":
        from .gate_pairs import build_gate_pairs

        if from_lemur:
            from .gate_lemur import lemur_gate_pairs

            pairs = lemur_gate_pairs(ctx)
        else:
            pairs = build_gate_pairs(ctx.gate_root)
        if pairs:
            pair = pairs[0]
            reference_source = pair["lower_source"]
            reference_accuracy = pair["lower_accuracy"]
            goal_accuracy = pair["higher_accuracy"]
            reference_hparams = pair.get("lower_hparams")
            ctx.reference_gate_id = pair["lower_gate_id"]
    elif persisted_reference:
        # --gate-persist stack: the new gate inherits the persisted gate, so the
        # prompt shows exactly that gate (or the original router) and its mean.
        from .gate_persist import baseline_gate_source, load_state

        state = load_state(ctx.gate_root) or {}
        if state.get("gate_id") is not None:
            from .gate_store import gate_dir

            reference_source = (gate_dir(ctx.gate_root, state["gate_id"]) / "gate.py").read_text(encoding="utf-8")
            ctx.reference_gate_id = state["gate_id"]
            try:
                kept = json.loads((gate_dir(ctx.gate_root, state["gate_id"]) / "record.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                kept = None
            reference_hparams = hparams_from_record(kept)
        else:
            reference_source = baseline_gate_source()
        if isinstance(state.get("mean"), float):
            reference_accuracy = goal_accuracy = state["mean"]
    elif from_lemur:
        # As nn-gpt's generation prompt (test/NN_gen.json, Tune.nn_gen): a gate drawn
        # at random from LEMUR, shown with its score, and the task to reach the
        # highest score, without a target value.
        from .gate_lemur import next_reference_gate

        try:
            reference = next_reference_gate(ctx)
        except Exception as exc:  # the database must not fail every proposal
            print(f"[GATE LEMUR] reference draw failed ({type(exc).__name__}: {exc}); "
                  "using this run's best gate as the reference")
            reference = None
            fallback = best_gate(ctx.gate_root)
            if fallback is not None:
                reference_source = fallback.get("gate_code") or ""
                ctx.reference_gate_id = fallback.get("gate_id")
                fallback_score = (fallback.get("score") or {}).get("accuracy")
                if isinstance(fallback_score, float):
                    reference_accuracy = fallback_score
                reference_hparams = hparams_from_record(fallback)
        if reference is not None:
            reference_source = reference["code"]
            ctx.reference_gate_id = reference["name"]
            reference_accuracy = reference["accuracy"]
            reference_hparams = reference.get("hparams")
    else:
        reference = best_gate(ctx.gate_root)
        if reference is not None:
            reference_source = reference.get("gate_code") or ""
            ctx.reference_gate_id = reference.get("gate_id")
            score = (reference.get("score") or {}).get("accuracy")
            if isinstance(score, float):
                reference_accuracy = score
                goal_accuracy = score
            reference_hparams = hparams_from_record(reference)
    if not reference_source and gate_id > 0:
        # No eligible prior gate yet: fall back to the baseline contract so the
        # model still has an explicit reference to diverge from.
        reference_source = BASELINE_GATE_CODE
    ctx.reference_accuracy = reference_accuracy
    ctx.goal_accuracy = goal_accuracy
    ctx.reference_hparams = reference_hparams

    _prepare_gate_candidate(
        ctx,
        gate_id,
        reference_source=reference_source,
        reference_accuracy=reference_accuracy,
        goal_accuracy=goal_accuracy,
        dataset=ctx.args.dataset,
        seen_hashes=seen_hashes,
        source=source,
        reference_hparams=reference_hparams,
    )
    print(
        f"[GATE SEARCH] proposed gate {gate_id:03d} "
        f"(reference={ctx.reference_gate_id if ctx.reference_gate_id is not None else 'baseline'}, "
        f"distinct architectures so far={len(seen_hashes)})"
    )


def _measure_candidate(ctx: RunContext, gate_id: int, seed: bool) -> list[Path]:
    """Install check, then reuse a measured seed or run the inner loop."""
    args = ctx.args
    _install_and_verify(ctx)
    epoch_paths: list[Path] = []
    reusable = None
    if seed and getattr(args, "gate_reuse_policy", "reuse") == "reuse":
        reusable = find_reusable_gate(
            ctx.gate_root, ctx.gate_source,
            llm_version=scorer_version(ctx),
            protocol=protocol_metadata(args),
        )
    if reusable is not None:
        cached, cached_path = reusable
        weights = cached_path / "weights"
        ctx.session.load_weights(weights)
        ctx.gate_epoch_metrics = [
            dict(epoch) for epoch in cached.get("epochs") or []
        ]
        ctx.reused_from = cached.get("gate_id")
        if ctx.candidate_root != cached_path:
            shutil.copytree(weights, ctx.candidate_root / "weights", dirs_exist_ok=True)
        print(
            f"[GATE SEARCH] gate {gate_id:03d} reuses measured seed "
            f"gate_{ctx.reused_from:03d} ({cached_path.name})"
        )
    else:
        epoch_paths = _run_epochs(ctx)
    return epoch_paths


def _run_candidate_once(
    ctx: RunContext, gate_id: int, seen_hashes: set[str], *,
    rematch_for: int | None = None, seed: bool = False,
    seed_entry: tuple[str, str] | None = None,
    confirm_of: int | None = None, confirm_repeat: int | None = None,
    baseline: bool = False,
) -> list[Path]:
    """One outer candidate: author selection, proposal, install, inner loop.

    ``rematch_for`` re-runs a prior gate's code without a new proposal
    (king-of-the-hill re-measure after a Phase B batch). Failures never
    propagate: the candidate is recorded as failed and an empty list returns
    so the search continues.
    """
    args = ctx.args
    ctx.rematch_for = rematch_for
    ctx.confirm_of = confirm_of
    ctx.confirm_repeat = confirm_repeat
    measure_only = confirm_of is not None or baseline
    # Reset per-candidate state: a failed proposal must not leave the previous
    # candidate's code/id in the failed record.
    ctx.gate_source = None
    ctx.reference_gate_id = None
    ctx.reference_accuracy = None
    ctx.goal_accuracy = None
    ctx.gate_hparams = None
    ctx.reference_hparams = None
    ctx.gate_epoch_metrics = []
    ctx.seeded = False
    ctx.seed_name = None
    ctx.gate_kind = "llm"
    ctx.reused_from = None
    ctx.carry_source_id = None
    ctx.parent_logits = None
    ctx.carry_forward_metrics = None
    ctx.install_metrics = None
    ctx.proposal_prompt = None
    ctx.proposal_attempts = []
    ctx.created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    carry_mode = getattr(args, "gate_carry_forward", None)
    author_mode = carry_mode or args.gate_author
    author_gate_id = (
        None if rematch_for is not None or measure_only or seed
        else _select_author_gate_id(author_mode, gate_id, ctx.gate_root)
    )
    ctx.author_gate_id = author_gate_id
    if author_mode == "best" and gate_id > 0 and author_gate_id is None:
        print("[GATE AUTHOR] no eligible best gate yet; proposing under native routing")
    pooled_source = None
    if not seed and not measure_only and rematch_for is None and ctx.gate_pool:
        pooled_source = ctx.gate_pool.pop(0)
        print(
            f"[GATE SEARCH] gate {gate_id:03d} taken from proposal pool "
            f"({len(ctx.gate_pool)} still waiting)"
        )
    try:
        with ctx.session:
            if rematch_for is not None:
                _prepare_rematch_candidate(ctx, gate_id, rematch_for)
                if carry_mode is not None:
                    # Function-carry verification needs the parent's logits:
                    # reinstall the re-measured gate with its trained weights,
                    # capture, and restore before the successor is installed.
                    try:
                        _install_author_gate(ctx, rematch_for, mode=carry_mode)
                    except FileNotFoundError:
                        pass
                    else:
                        _prepare_model_for_generation(ctx)
                        with scoring_context(ctx):
                            ctx.parent_logits = _model_logits(
                                ctx.session.model, ctx.sample_input
                            )
                        ctx.session.restore()
            elif confirm_of is not None:
                # Re-measure of a gate with new seeds (promotion confirmation).
                _prepare_confirm_candidate(ctx, gate_id, confirm_of, confirm_repeat)
                persisted_id = _persisted_gate_id(ctx.gate_root)
                if carry_mode == "persisted" and persisted_id is not None:
                    # Same start as the gate's first measurement: the persisted
                    # gate's trained weights; capture its logits for the carry check.
                    _install_author_gate(ctx, persisted_id, mode=carry_mode, purpose="carry check")
                    _prepare_model_for_generation(ctx)
                    with scoring_context(ctx):
                        ctx.parent_logits = _model_logits(ctx.session.model, ctx.sample_input)
                    ctx.session.restore()
            elif baseline:
                from .gate_persist import BASELINE_NAME, baseline_gate_source

                _prepare_catalog_candidate(ctx, gate_id, name=BASELINE_NAME,
                                           source=baseline_gate_source(), kind="baseline")
            elif seed:
                # Cold-start bootstrap: built-in compliant gates fill the store
                # with scored references before the proposer is trusted.
                if seed_entry is not None:
                    _prepare_catalog_candidate(ctx, gate_id, name=seed_entry[0], source=seed_entry[1])
                else:
                    _prepare_catalog_candidate(ctx, gate_id)
            else:
                if author_gate_id is not None:
                    try:
                        _install_author_gate(ctx, author_gate_id, mode=author_mode)
                    except FileNotFoundError as exc:
                        print(
                            f"[GATE AUTHOR] trained gate {author_gate_id:03d} unavailable "
                            f"({exc}); proposing under native routing instead"
                        )
                        author_gate_id = None
                        ctx.author_gate_id = None
                    else:
                        _prepare_model_for_generation(ctx)
                        with scoring_context(ctx):
                            ctx.parent_logits = _model_logits(
                                ctx.session.model, ctx.sample_input
                            )
                        _propose_gate(ctx, gate_id, seen_hashes, source=pooled_source)
                        ctx.session.restore()
                if author_gate_id is None:
                    # Round 0 and native mode: the proposal is authored with the
                    # native router active, outside the session.
                    _propose_gate(ctx, gate_id, seen_hashes, source=pooled_source)
            if carry_mode is not None:
                # Weight-carry source: the incumbent for fresh proposals, or the
                # re-measured gate itself for a rematch. Seeds bootstrap from the
                # native copy like every first-generation gate.
                if rematch_for is not None:
                    ctx.carry_source_id = rematch_for
                elif confirm_of is not None:
                    ctx.carry_source_id = (
                        _persisted_gate_id(ctx.gate_root) if carry_mode == "persisted" else None
                    )
                elif not seed and not baseline:
                    ctx.carry_source_id = author_gate_id
            # One consolidated header per candidate: kind, routing it was
            # authored under, weight-carry source, and the proposer version —
            # everything a post-run log analysis needs on a single line.
            candidate_kind = (
                f"rematch of gate_{rematch_for:03d}" if rematch_for is not None
                else f"confirm {confirm_repeat} of gate_{confirm_of:03d}" if confirm_of is not None
                else "baseline (original router)" if baseline
                else "seed" if seed
                else "pool" if pooled_source is not None
                else "llm-proposal"
            )
            print(
                f"[{_ts()}] [CYCLE] gate_{gate_id:03d} START: {candidate_kind}, "
                f"author={'native' if author_gate_id is None else f'gate_{author_gate_id:03d}'}, "
                f"carry={'none' if ctx.carry_source_id is None else f'gate_{ctx.carry_source_id:03d}'}, "
                f"proposer={ctx.llm_version}"
            )
            # Everything below measures the gate: under --gate-scoring-adapters
            # off the proposer adapter is disabled, so the scorer is the base LLM.
            with scoring_context(ctx):
                epoch_paths = _measure_candidate(ctx, gate_id, seed)
        record = _write_gate_record(ctx)

        score = record["score"]
        accuracy = score.get("accuracy")
        print(
            f"[GATE SEARCH] gate {gate_id:03d} finished: "
            f"mean CV accuracy "
            f"{f'{accuracy:.4f}' if isinstance(accuracy, float) else 'unavailable'} "
            f"({score.get('n_measured', 0)}/{score.get('n_attempted', 0)} measured)"
            + (f" [rematch of {rematch_for:03d}]" if rematch_for is not None else "")
        )
        return epoch_paths
    except Exception as exc:
        _record_failed_candidate(ctx, gate_id, exc)
        return []
    finally:
        # Whether the candidate succeeded or was rejected, hand fragmented
        # CUDA reserve back to the driver so the next install-verification
        # forward is not doomed by this candidate's peak usage.
        _release_cuda_memory()


def _run_outer_search(ctx: RunContext, args: Namespace) -> list[list[Path]]:
    """Self-improving gate search: propose, replace, train inner loop, measure, repeat.

    Bad candidates are rejected and recorded, never fatal. With
    ``--gate-outer-sft`` the proposer itself is fine-tuned every
    ``--gate-sft-every`` candidates — under the best trained gate's routing —
    followed by a king-of-the-hill re-measure of the incumbent under the new
    proposer version.
    """
    from .gate_store import best_gate, load_gate_summaries, next_gate_id, summarize_gate

    candidate_epochs: list[list[Path]] = []
    # A persistent store carries dedup history across runs; a fresh store only
    # knows the baseline contract, so the first proposal cannot echo it.
    seen_hashes = {
        summary["structural_hash"]
        for summary in load_gate_summaries(ctx.gate_root)
        if summary.get("structural_hash")
    }
    from .gate_prompt import BASELINE_GATE_CODE

    seen_hashes.add(structural_hash(BASELINE_GATE_CODE))
    # Seed architectures are also off-limits for verbatim LLM re-emission.
    from .gate_catalog import GATE_CATALOG, catalog_gate_source

    for index in range(len(GATE_CATALOG)):
        seen_hashes.add(structural_hash(catalog_gate_source(index)))
    from .gate_persist import (
        apply_state, ensure_incumbent, load_progress, promote_after_cycle,
        resolve_seed_entries, resume_counts, save_progress,
    )

    every = max(1, int(getattr(args, "gate_sft_every", 10)))
    persist = getattr(args, "gate_persist", "none") != "none"
    seed_entries = resolve_seed_entries(args)
    # Resume: a restarted run (gatex retries crashed arms on the same store)
    # continues where the store says it stopped instead of starting over.
    counts = resume_counts(ctx.gate_root)
    progress = load_progress(ctx.gate_root)
    candidates_run = counts["candidates"]
    seeds_done = set(counts["seed_names"])
    sft_batch = int(progress.get("sft_batches", 0))
    if candidates_run or sft_batch:
        print(f"[GATE SEARCH] resuming: {candidates_run} candidate(s), {len(seeds_done)} seed(s), "
              f"{sft_batch} proposer SFT batch(es) and boundaries {progress.get('boundaries_done')} "
              "already in the store", flush=True)

    def run_sft_batch() -> None:
        nonlocal sft_batch
        sft_batch += 1
        try:
            new_version = _run_sft_batch_under_best_gate(ctx, sft_batch)
        except Exception as exc:
            # A broken batch must not take the whole search down with it.
            _release_cuda_memory()
            print(
                f"[GATE SEARCH] proposer SFT batch {sft_batch} failed "
                f"({type(exc).__name__}: {exc}); continuing with proposer "
                f"{ctx.llm_version}"
            )
            new_version = None
        # Native routers are restored here (the SFT session has exited): remove
        # the trainer's forward wrapper and check the scorer is unchanged. A
        # ScorerChangedError stops the run: later scores would be invalid.
        _after_sft_checks(ctx, sft_batch)
        progress["sft_batches"] = sft_batch
        save_progress(ctx.gate_root, progress)
        if new_version is None:
            return
        ctx.llm_version = new_version
        if getattr(args, "gate_scoring_adapters", "off") == "off":
            print("[GATE SEARCH] proposer updated; gates are scored by the base LLM "
                  "(--gate-scoring-adapters off), so earlier scores stay comparable "
                  "and no incumbent re-match is needed")
        elif not getattr(args, "gate_no_rematch", False) and not persist:
            incumbent = best_gate(ctx.gate_root)
            if incumbent is not None:
                candidate_epochs.append(
                    _run_candidate_once(
                        ctx, next_gate_id(ctx.gate_root),
                        seen_hashes, rematch_for=incumbent["gate_id"],
                    )
                )

    def boundary(after: int) -> None:
        """End of an outer cycle: promotion (persist modes), then proposer SFT."""
        if after in progress.get("boundaries_done", []):
            return
        if persist:
            try:
                promote_after_cycle(ctx, _run_candidate_once, seen_hashes, cycle=after // every - 1)
            except Exception as exc:
                _release_cuda_memory()
                print(f"[GATE PERSIST] promotion after cycle {after // every - 1} failed "
                      f"({type(exc).__name__}: {exc}); persisted gate unchanged")
        if getattr(args, "gate_outer_sft", False):
            run_sft_batch()
        progress.setdefault("boundaries_done", []).append(after)
        save_progress(ctx.gate_root, progress)

    candidate_epochs = []
    if persist:
        apply_state(ctx)
        ensure_incumbent(ctx, _run_candidate_once, seen_hashes)
    if (getattr(args, "gate_outer_sft", False) and getattr(args, "gate_sft_at_start", False)
            and sft_batch == 0):
        # Existing gate data (e.g. a LEMUR gate bank) trains the proposer before
        # its first proposal instead of after --gate-sft-every of them.
        run_sft_batch()
    if candidates_run and candidates_run % every == 0:
        boundary(candidates_run)  # a crash may have interrupted the last boundary

    pending_seeds = [entry for entry in seed_entries if entry[0] not in seeds_done]
    while candidates_run < args.gate_candidates:
        is_seed = candidates_run < getattr(args, "gate_catalog_candidates", 0)
        seed_entry = None
        if is_seed:
            if not pending_seeds:
                print("[GATE SEARCH] every requested seed gate is already measured; "
                      "no seed candidates left", flush=True)
                break
            seed_entry = pending_seeds.pop(0)
        ctx.outer_cycle = candidates_run // every
        # Fresh id each iteration: rematch/confirm candidates also consume ids.
        candidate_epochs.append(
            _run_candidate_once(
                ctx, next_gate_id(ctx.gate_root), seen_hashes,
                seed=is_seed, seed_entry=seed_entry,
            )
        )
        candidates_run += 1
        # Fire after the batch completes, not before the next one starts:
        # with candidates == sft_every the "before" placement never triggers.
        if candidates_run % every == 0:
            boundary(candidates_run)
        _update_outer_summary(ctx, args)
    _update_outer_summary(ctx, args)
    return candidate_epochs


def _update_outer_summary(ctx: RunContext, args: Namespace) -> None:
    from .gate_store import best_gate, summarize_gate

    record_probe = best_gate(ctx.gate_root)
    ctx.outer_summary = {
        "gate_root": str(ctx.gate_root),
        "gate_candidates": args.gate_candidates,
        "llm_version": ctx.llm_version,
        "best": (summarize_gate(record_probe) if record_probe else None),
        "phase_b_ready": _phase_b_status(ctx.gate_root),
    }


def _phase_b_status(gate_root: Path) -> str:
    """How close Phase A is to having usable Phase B training pairs."""
    from .gate_pairs import build_gate_pairs, describe_pairs

    return describe_pairs(build_gate_pairs(gate_root))
