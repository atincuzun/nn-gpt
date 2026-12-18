#!/bin/bash
# After q6p: apply the spread rule (q6_go.py); on 'go' submit q5 (L0, L1, L3) as 8 lanes of
# 2-GPU jobs, each a chain of 7 one-day jobs. Submitted by q6_chain.sbatch with
# --dependency=afterany on the q6p jobs.
#SBATCH --job-name=gx-q6-go
#SBATCH --partition=cpu_standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/gatex/q6_go-%j.out
set -eu
cd "${SLURM_SUBMIT_DIR:?submit from the nn-gpt root}"
source .venv/bin/activate
export PYTHONPATH="$PWD/../overlays/transformers-5.17:$PWD"
export GATEX_MERGED_MODEL="$PWD/out/lfm25_nn_gate_merged_bf16"
python moe_experiments/q3_scripts/q6_go.py
if ! python -c "import json,sys; sys.exit(0 if json.load(open('out/gatex/q6_choice.json')).get('q5_go') else 1)"; then
  echo "no go: q5 not submitted"; exit 0
fi
echo "planned q5 steps: $(python moe_experiments/gatex.py --plan --stages q5 | grep -c '^q5/')"
for v in $(env | grep -o '^SLURM_[A-Z_]*'); do unset "$v"; done
export STAGE=q5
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
