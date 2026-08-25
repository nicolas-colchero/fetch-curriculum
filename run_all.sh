#!/usr/bin/env bash
# Sequential sweep across conditions and seeds for the curriculum experiment.
#
# Run from the project directory (the one containing run_experiment.py,
# curriculum_wrapper.py, and stage_thresholds.json).
#
# This is a LONG-RUNNING job (many hours total) -- run it inside tmux or
# screen so it survives you closing the terminal / laptop lid:
#
#   tmux new -s experiment
#   bash run_all.sh
#   (Ctrl+B then D to detach; `tmux attach -t experiment` to check back in)
#
# Runs sequentially (not in parallel) so all runs get the full GPU rather
# than contending with each other -- change to background (&) only if you've
# confirmed your GPU has enough memory headroom for concurrent runs.

set -e  # stop on first failure rather than silently continuing past it

SEEDS=(0 1 2 3 4)
CONDITIONS=("baseline" "curriculum")
TOTAL_TIMESTEPS=300000

for condition in "${CONDITIONS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "=== Running condition=${condition} seed=${seed} ==="
        python run_experiment.py \
            --condition "${condition}" \
            --seed "${seed}" \
            --total_timesteps "${TOTAL_TIMESTEPS}"
    done
done

echo "All runs complete."
