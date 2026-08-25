import argparse
import os

import numpy as np
import scipy.stats as stats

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

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=str, default="./logs")
    parser.add_argument("--conditions", nargs="+", default=["baseline", "curriculum"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--threshold", type=float, default=0.9)
    args = parser.parse_args()
    
    steps_to_reach_threshold = {}
    for condition in args.conditions:
        steps_to_reach_threshold[condition] = np.full(len(args.seeds), -1, dtype=np.int64)
        n_reached = 0
        for idx,seed in enumerate(args.seeds):
            timesteps, success_rate_per_checkpoint = load_seed_success_rate(args.log_root, condition, seed)
            reached = False
            for timestep, success_rate in zip(timesteps, success_rate_per_checkpoint):
                if success_rate >= args.threshold:
                    steps_to_reach_threshold[condition][idx] = timestep
                    reached = True
                    n_reached += 1
                    break
            if not reached:
                final_timestep = timesteps[-1]
                final_success_rate = success_rate_per_checkpoint[-1]
                print(
                    f"Model ({condition} seed={seed}) never reached "
                    f"{args.threshold:.0%} success rate. Using final timestep "
                    f"{final_timestep} as a fallback (success rate at that point: "
                    f"{final_success_rate:.1%})."
                )
                steps_to_reach_threshold[condition][idx] = final_timestep
        vals = steps_to_reach_threshold[condition]
        print(
            f"{condition}: steps to reach {args.threshold:.0%} threshold per seed = {vals}\n"
            f"  Reached threshold: {n_reached}/{len(args.seeds)} seeds\n"
            f"  Mean steps to threshold: {vals.mean():.0f} +/- {vals.std():.0f}\n"
        )
    if 'baseline' in args.conditions and 'curriculum' in args.conditions:
        ttest_results = stats.ttest_ind(steps_to_reach_threshold['baseline'],steps_to_reach_threshold['curriculum'],equal_var=False)
        print(f"Welch's t-test on steps-to-threshold (baseline vs. curriculum): "
              f"t={ttest_results.statistic:.3f}, p={ttest_results.pvalue:.4f}")

if __name__ == "__main__":
    main()