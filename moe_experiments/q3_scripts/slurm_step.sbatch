#!/bin/bash
# One SLURM job running gate-study arms on julia2: one arm per GPU at a time
# (gatex --gpus), so a two-GPU job scores two arms at once.
#
# Submit from the nn-gpt root, e.g.:
#   sbatch --export=ALL,STAGE=q3,ARMS="q3/bank_a q3/bank_b",GATEX_MERGED_MODEL=<LLM dir> \
#          moe_experiments/q3_scripts/slurm_step.sbatch
# Without ARMS every pending arm of STAGE runs. Finished arms are skipped and an
# interrupted arm resumes from its gate store, so a job killed at its time limit is
# continued by submitting the same command again (or --dependency=afterany:<jobid>).
# For the outer loops (6-10 h each) use --partition=gpu_computervision_long (4 days).
#
#SBATCH --job-name=gatex
#SBATCH --partition=gpu_computervision
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/gatex/slurm-%j.out
set -u
cd "${SLURM_SUBMIT_DIR:?submit from the nn-gpt root}"
mkdir -p logs/gatex
source .venv/bin/activate
export MOEX_OVERLAY="${MOEX_OVERLAY:-$PWD/../overlays/transformers-5.17}"
export GATEX_MERGED_MODEL="${GATEX_MERGED_MODEL:?set GATEX_MERGED_MODEL to the LLM directory}"
export GATEX_SKIP_GPU_WAIT=1          # the allocation reserves the GPUs
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$MOEX_OVERLAY:$PWD"
STAGE="${STAGE:-q3}"
python moe_experiments/q3_scripts/check_conditions.py || { echo "conditions differ from the stored bank: stop"; exit 2; }
NGPU=$(echo "${CUDA_VISIBLE_DEVICES:-0}" | tr ',' '\n' | grep -c .)
GPUS=$(seq -s, 0 $((NGPU - 1)))
echo "[SLURM] $(date '+%F %T') job ${SLURM_JOB_ID:-?} on $(hostname), GPU slots $GPUS: ${ARMS:-all pending arms of $STAGE}"
python -u moe_experiments/gatex.py --stages "$STAGE" ${ARMS:+--only $ARMS} --retries 1 --gpus "$GPUS"
echo "[SLURM] $(date '+%F %T') done"
