"""
Aggregate SB3 EvalCallback results (evaluations.npz) across seeds, per condition.

Each run_experiment.py run writes logs/{condition}/seed_{seed}/evaluations.npz,
containing (per eval checkpoint):
    timesteps    : (n_checkpoints,)                  -- training step at each eval
    results      : (n_checkpoints, n_eval_episodes)   -- episode rewards
    ep_lengths   : (n_checkpoints, n_eval_episodes)   -- episode lengths
    successes    : (n_checkpoints, n_eval_episodes)   -- 0/1 success per episode

This script loads all seeds for a condition, checks they share the same
eval checkpoints (they should, given identical eval_freq/total_timesteps),
computes per-checkpoint success rate for each seed, and saves a combined
array per condition: timesteps, success_rate_per_seed (n_seeds x n_checkpoints),
plus the mean/std across seeds.

Usage:
    python aggregate_results.py \
        --log_root ./logs \
        --conditions baseline curriculum \
        --seeds 0 1 2 3 4 \
        --output_dir ./results

Output:
    results/aggregated_baseline.npz
    results/aggregated_curriculum.npz
each containing: timesteps, success_rate_per_seed, mean_success_rate, std_success_rate
"""

import argparse
import os

import numpy as np


def load_seed_success_rate(log_root, condition, seed):
    """Load one run's evaluations.npz and return (timesteps, success_rate_per_checkpoint)."""
    path = os.path.join(log_root, condition, f"seed_{seed}", "evaluations.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing evaluations.npz for condition={condition!r} seed={seed}: {path}\n"
            f"(Did this run finish? Check run_manifest.json in the same folder.)"
        )
    data = np.load(path)
    timesteps = data["timesteps"]
    if "successes" not in data:
        raise KeyError(
            f"{path} has no 'successes' key. This means the eval env's info dict "
            f"didn't contain 'is_success' -- double check the environment is "
            f"FetchPickAndPlace-v4 (or another goal-conditioned env that reports it)."
        )
    success_rate_per_checkpoint = data["successes"].mean(axis=1)  # mean over eval episodes
    return timesteps, success_rate_per_checkpoint


def aggregate_condition(log_root, condition, seeds):
    all_timesteps = []
    all_success_rates = []

    for seed in seeds:
        timesteps, success_rate = load_seed_success_rate(log_root, condition, seed)
        all_timesteps.append(timesteps)
        all_success_rates.append(success_rate)

    # Sanity check: all seeds should share the same eval checkpoints, since
    # they were run with the same eval_freq/total_timesteps. If not, something
    # about the runs was inconsistent (different total_timesteps, a run that
    # crashed early, etc.) and that needs investigating before proceeding.
    reference = all_timesteps[0]
    for seed, ts in zip(seeds, all_timesteps):
        if not np.array_equal(ts, reference):
            raise ValueError(
                f"Timestep checkpoints for condition={condition!r} seed={seed} "
                f"don't match seed={seeds[0]} (shape {ts.shape} vs {reference.shape}). "
                f"This usually means one run used different eval_freq/total_timesteps, "
                f"or a run stopped early. Check run_manifest.json for each seed."
            )

    success_rate_per_seed = np.stack(all_success_rates, axis=0)  # (n_seeds, n_checkpoints)

    return {
        "timesteps": reference,
        "success_rate_per_seed": success_rate_per_seed,
        "mean_success_rate": success_rate_per_seed.mean(axis=0),
        "std_success_rate": success_rate_per_seed.std(axis=0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=str, default="./logs")
    parser.add_argument("--conditions", nargs="+", default=["baseline", "curriculum"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output_dir", type=str, default="./results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for condition in args.conditions:
        print(f"Aggregating condition={condition!r} across seeds={args.seeds}...")
        agg = aggregate_condition(args.log_root, condition, args.seeds)

        out_path = os.path.join(args.output_dir, f"aggregated_{condition}.npz")
        np.savez(out_path, **agg)

        final_mean = agg["mean_success_rate"][-1]
        final_std = agg["std_success_rate"][-1]
        print(
            f"  -> saved {out_path}  "
            f"(final success rate: {final_mean:.1%} +/- {final_std:.1%} "
            f"across {len(args.seeds)} seeds)"
        )

    print("Done.")


if __name__ == "__main__":
    main()
