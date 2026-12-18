#!/bin/bash
#SBATCH --job-name="beamanim"
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=5
#SBATCH --gres=gpu:1,VRAM:24G
#SBATCH --mem=32G
#SBATCH --time=09:00:00
#SBATCH --exclude=node22
#SBATCH --output=/storage/slurm/logs/slurm-%j.out
#SBATCH --error=/storage/slurm/logs/slurm-%j.out

# ---------------------------------------------------------------------------
# Trains the beam-animation models one after another in a single allocation:
# for every "T:MODEL" in PAIRS, runs benchmark_encoder_decoder.ipynb on the
# sphere beam with final time BEAM_T=T, saving the test predictions.
#
#   PAIRS="0.05:Ours-ED+skip-LT 0.05:Ours-ED+skip-osc" \
#       sbatch --export=ALL run_beamanim.sbatch
#
# A run whose prediction file exists is skipped, so a requeued job continues.
# ---------------------------------------------------------------------------

set -uo pipefail
cd /storage/user/sany/graphs_benchmark

export NOTEBOOK=benchmark_encoder_decoder.ipynb DOMAINS=Sphere SYSTEMS=Beam SAVE_PREDICTIONS=1 \
       OSC_ZERO_INIT=1 SCALE_LEARNING_RATE=1e-2 N_MODES=all

for pair in ${PAIRS}; do
    export BEAM_T="${pair%%:*}" MODELS="${pair#*:}"
    export RUN_TAG="beamanim_T${BEAM_T}"
    safe_model="${MODELS//+/_}"
    if ls results/ed_predictions_${RUN_TAG}_noise_*_Sphere_Beam_${safe_model}.npz >/dev/null 2>&1; then
        echo "skip ${pair}: predictions exist"
        continue
    fi
    echo "=== BEAM_T=${BEAM_T} MODELS=${MODELS} ($(date)) ==="
    bash run_benchmark.sbatch || echo "!!! ${pair} failed"
done
