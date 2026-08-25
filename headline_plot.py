import argparse
import os

import numpy as np
import matplotlib.pyplot as plt

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--conditions", nargs="+", default=["baseline", "curriculum"])
    parser.add_argument("--results_dir", type=str, default="./results")
    parser.add_argument("--output_path", type=str, default="comparison_plot.png")
    args = parser.parse_args()

    fig, ax = plt.subplots(figsize=(8, 5))
    
    for condition in args.conditions:
        results_path = os.path.join(args.results_dir, f"aggregated_{condition}.npz")
        results = np.load(results_path)
        timesteps = results["timesteps"]
        mean = results["mean_success_rate"]
        std = results["std_success_rate"]

        line, = ax.plot(timesteps, mean, label=condition, linewidth=2)
        ax.fill_between(timesteps, mean - std, mean + std, color=line.get_color(), alpha=0.2)

    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Success rate")
    ax.set_title("Curriculum vs. Baseline: SAC+HER on FetchPickAndPlace-v4")
    ax.legend()
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(args.output_path, dpi=150)
    plt.show()
    print(f"Saved plot to {args.output_path}")


if __name__ == "__main__":
    main()