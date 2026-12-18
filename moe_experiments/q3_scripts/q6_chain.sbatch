#!/bin/bash
# After q6t/q5t/q5ta: apply the rules fixed before their results (q6_decide.py), then submit
# the start-pool measurement q6p and q5 (L0, L1, L3) as 8 lanes of 2-GPU jobs, each lane a
# chain of 1-day jobs (a new one starts when the previous ends; the shared claim queue
# resumes interrupted runs). Submit with --dependency=afterany:<the q6t jobs>.
#SBATCH --job-name=gx-q6-chain
#SBATCH --partition=cpu_standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gatex/q6_chain-%j.out
set -eu
cd "${SLURM_SUBMIT_DIR:?submit from the nn-gpt root}"
source .venv/bin/activate
export PYTHONPATH="$PWD/../overlays/transformers-5.17:$PWD"
export GATEX_MERGED_MODEL="$PWD/out/lfm25_nn_gate_merged_bf16"
if [ -f out/gatex/q6_choice.json ]; then
  echo "q6_choice.json exists already (decided earlier): keeping it"; cat out/gatex/q6_choice.json
else
  python moe_experiments/q3_scripts/q6_decide.py
fi
echo "planned q6p runs: $(python moe_experiments/gatex.py --plan --stages q6p | grep -c '^q6p/')"
echo "planned q5 steps: $(python moe_experiments/gatex.py --plan --stages q5 | grep -c '^q5/')"
# the new jobs must not inherit this CPU job's SLURM settings
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
export STAGE=q6p,q5
OPTS="--export=ALL --partition=standard,gpu_computervision,gpu_computervision_long --qos=computervision \
      --time=1-00:00:00 --exclude=jnfat06,jn[001-020],jn[101-120]"
for lane in 1 2 3 4 5 6 7 8; do
  prev=$(sbatch --parsable $OPTS --job-name=gx-q5-$lane moe_experiments/q3_scripts/slurm_step.sbatch)
  echo "lane $lane: $prev"
  for k in 2 3 4 5 6 7; do
    prev=$(sbatch --parsable $OPTS --dependency=afterany:$prev --job-name=gx-q5-$lane \
           moe_experiments/q3_scripts/slurm_step.sbatch)
  done
done
squeue -u "$USER" -o "%.10i %.12j %.8T %R" | head -30
