import json
import os
import argparse

import numpy as np

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_root", type=str, default="./logs")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--stage_threshold_file", type=str, default="./stage_thresholds.json")
    args = parser.parse_args()
    with open(args.stage_threshold_file) as f:
        stages = json.load(f)["stages"]
    n_stages = len(stages)

    stage_change_episodes = []
    for seed in args.seeds:
        stage_change_episode = [0] * n_stages
        path = os.path.join(args.log_root, "curriculum", f"seed_{seed}", "run_manifest.json")
        with open(path) as f:
            stage_history = json.load(f)["stage_history"]
        j = 0
        for i in range(1, n_stages):
            while stage_history[j][1] < i:
                j += 1
            stage_change_episode[i] = stage_history[j][0]
        stage_change_episodes.append(stage_change_episode)
    stage_change_episodes = np.array(stage_change_episodes)
    print(stage_change_episodes.mean(axis=0), stage_change_episodes.std(axis=0))

if __name__ == "__main__":
    main()