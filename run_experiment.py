"""
Parameterized training script for the curriculum-vs-baseline experiment.
One call = one (condition, seed) run, writing to its own directory so
multiple runs never collide or overwrite each other.

Usage:
    python run_experiment.py --condition baseline --seed 0
    python run_experiment.py --condition curriculum --seed 0 --total_timesteps 300000

Each run writes to:
    logs/{condition}/seed_{seed}/    (TensorBoard events, evaluations.npz, run_manifest.json)
    models/{condition}/seed_{seed}/  (best_model.zip, final_model.zip)

evaluations.npz (written by SB3's EvalCallback) contains, per eval checkpoint:
    timesteps, results (episode rewards), ep_lengths, successes
This is the file the later analysis/aggregation script will read across seeds.
"""

import argparse
import json
import os

import gymnasium as gym
import gymnasium_robotics
import torch

from stable_baselines3 import SAC
from stable_baselines3.her import HerReplayBuffer
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.utils import set_random_seed

from curriculum_wrapper import CurriculumWrapper

gym.register_envs(gymnasium_robotics)

ENV_ID = "FetchPickAndPlace-v4"


def build_train_env(condition, seed, stage_thresholds_path,
                     success_window_size, success_threshold,
                     min_episodes_before_advance):
    env = gym.make(ENV_ID)

    if condition == "curriculum":
        with open(stage_thresholds_path) as f:
            stages = json.load(f)["stages"]
        env = CurriculumWrapper(
            env,
            stages=stages,
            success_window_size=success_window_size,
            success_threshold=success_threshold,
            min_episodes_before_advance=min_episodes_before_advance,
        )
    elif condition != "baseline":
        raise ValueError(f"Unknown condition: {condition!r} (expected 'baseline' or 'curriculum')")

    env = Monitor(env)
    env.action_space.seed(seed)
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", choices=["baseline", "curriculum"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--total_timesteps", type=int, default=300_000)
    parser.add_argument("--eval_freq", type=int, default=5_000)
    parser.add_argument("--n_eval_episodes", type=int, default=20)
    # Curriculum-only params (ignored for baseline runs, kept here so both
    # conditions can be launched from the same script/CLI).
    parser.add_argument("--success_window_size", type=int, default=100)
    parser.add_argument("--success_threshold", type=float, default=0.7)
    parser.add_argument("--min_episodes_before_advance", type=int, default=100)
    parser.add_argument("--stage_thresholds_path", type=str, default="stage_thresholds.json")
    parser.add_argument("--log_root", type=str, default="./logs")
    parser.add_argument("--model_root", type=str, default="./models")
    args = parser.parse_args()

    run_name = f"{args.condition}/seed_{args.seed}"
    log_dir = os.path.join(args.log_root, run_name)
    model_dir = os.path.join(args.model_root, run_name)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    set_random_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{run_name}] device={device}")

    train_env = build_train_env(
        args.condition, args.seed,
        stage_thresholds_path=args.stage_thresholds_path,
        success_window_size=args.success_window_size,
        success_threshold=args.success_threshold,
        min_episodes_before_advance=args.min_episodes_before_advance,
    )
    train_env.reset(seed=args.seed)

    # Eval env is ALWAYS the plain, unwrapped task, regardless of condition.
    # This is what makes curriculum vs. baseline comparable -- both are
    # scored on the same fixed task distribution, never on curriculum-easy
    # episodes.
    eval_env = Monitor(gym.make(ENV_ID))
    eval_env.reset(seed=args.seed + 10_000)  # offset so eval episodes != train episodes

    model = SAC(
        policy="MultiInputPolicy",
        env=train_env,
        replay_buffer_class=HerReplayBuffer,
        replay_buffer_kwargs=dict(n_sampled_goal=4, goal_selection_strategy="future"),
        learning_rate=1e-3,
        buffer_size=100_000,
        batch_size=256,
        gamma=0.95,
        tau=0.05,
        seed=args.seed,
        device=device,
        verbose=1,
        tensorboard_log=log_dir,
    )

    eval_callback = EvalCallback(
        eval_env,
        eval_freq=args.eval_freq,
        n_eval_episodes=args.n_eval_episodes,
        log_path=log_dir,
        best_model_save_path=model_dir,
        deterministic=True,
        verbose=1,
    )

    model.learn(
        total_timesteps=args.total_timesteps,
        callback=eval_callback,
        progress_bar=True,
    )

    model.save(os.path.join(model_dir, "final_model"))

    # Manifest of exact args used, for reproducibility and later bookkeeping
    # when you have 10 runs' worth of logs to keep straight.
    manifest = vars(args)
    manifest["run_name"] = run_name
    if args.condition == "curriculum":
        curriculum_env = train_env.env  # unwrap Monitor
        manifest["final_curriculum_stage"] = curriculum_env.current_stage
        manifest["stage_history"] = curriculum_env.stage_history
    with open(os.path.join(log_dir, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"[{run_name}] done. Logs: {log_dir}  Models: {model_dir}")


if __name__ == "__main__":
    main()
