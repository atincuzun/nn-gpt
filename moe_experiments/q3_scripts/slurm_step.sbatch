#!/bin/bash
# One SLURM job running gate-study arms on the job's GPUs (one gatex process per GPU).
# TEMPLATE: fill the TODO lines with julia2's values (ask the user / `sinfo -o "%P %G %l"`).
#
# Submit from the nn-gpt root, e.g. 3 noise arms on 2 L40S:
#   sbatch --export=ALL,STAGE=q3,ARMS_GPU0="q3/noise_r0 q3/noise_r1",ARMS_GPU1="q3/noise_r2" \
#          moe_experiments/q3_scripts/slurm_step.sbatch
# Finished arms are skipped and an interrupted arm resumes from its gate store, so a
# job killed at its time limit is continued by submitting the same command again
# (or chain jobs with --dependency=afterany:<jobid>).
#
#SBATCH --job-name=gatex
#SBATCH --partition=TODO_PARTITION
#SBATCH --gres=gpu:l40s:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=TODO_HH:MM:SS
#SBATCH --output=logs/gatex/slurm-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:?submit from the nn-gpt root}"
mkdir -p logs/gatex
# TODO environment: activate the venv / load modules / or run inside the Apptainer image
source .venv/bin/activate
export MOEX_OVERLAY="${MOEX_OVERLAY:-$PWD/../overlays/transformers-5.17}"
export GATEX_MERGED_MODEL="${GATEX_MERGED_MODEL:-/home/atincuzun/dev_nngpt/nn-gpt/out/lfm25_nn_gate_merged_bf16}"
export GATEX_SKIP_GPU_WAIT=1          # the allocation reserves the GPUs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
STAGE="${STAGE:-q3}"
python moe_experiments/q3_scripts/check_conditions.py || { echo "conditions differ from the stored bank: stop"; exit 2; }
pids=()
for i in 0 1 2 3 4 5 6 7; do
  var="ARMS_GPU$i"; arms="${!var:-}"
  [ -z "$arms" ] && continue
  echo "[SLURM] $(date '+%F %T') GPU index $i: $arms"
  GATEX_GPU=$i python -u moe_experiments/gatex.py --stages "$STAGE" --only $arms --retries 1 \
      > "logs/gatex/slurm-${SLURM_JOB_ID}-gpu$i.log" 2>&1 &
  pids+=($!)
done
wait "${pids[@]}"
echo "[SLURM] $(date '+%F %T') done"
