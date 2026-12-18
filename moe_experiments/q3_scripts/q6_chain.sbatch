#!/bin/bash
# After q6t/q5t/q5ta: apply the rules fixed before their results (q6_decide.py), submit the
# start-pool measurement q6p as 8 two-GPU jobs, and after them q6_go.sbatch, which applies
# the spread rule and submits q5 only on 'go'. Submit with --dependency=afterany:<q6t jobs>.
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
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
export STAGE=q6p
OPTS="--export=ALL --partition=standard,gpu_computervision,gpu_computervision_long --qos=computervision \
      --time=1-00:00:00 --exclude=jnfat06,jn[001-020],jn[101-120]"
jobs=""
for lane in 1 2 3 4 5 6 7 8; do
  id=$(sbatch --parsable $OPTS --job-name=gx-q6p-$lane moe_experiments/q3_scripts/slurm_step.sbatch)
  jobs="$jobs:$id"; echo "q6p job $lane: $id"
done
sbatch --dependency=afterany$jobs moe_experiments/q3_scripts/q6_go.sbatch
squeue -u "$USER" -o "%.10i %.12j %.8T %R" | head -30
