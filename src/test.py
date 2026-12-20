"""Tests the best run of each model: python -m src.test --env Acrobot-v1 --video 3

Run src.sweep first: it records which run was the best.
"""
import argparse
import json
import os

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wandb

from src.agents import AGENTS
from src.train import ENVS


def test(env_name, algo, episodes, video, project, run_name=None):
    if run_name is None:
        best_path = f"results/sweep/{algo}_{env_name}_best.json"
        if not os.path.exists(best_path):
            raise SystemExit(f"{best_path} not found: run src.sweep first or pass --run-name")
        with open(best_path) as f:
            run_name = json.load(f)["run_name"]
    agent = AGENTS[algo].from_checkpoint(f"models/{run_name}_best.pt")

    env = gym.make(env_name, render_mode="rgb_array" if video else None)
    if video:
        env = gym.wrappers.RecordVideo(
            env, video_folder="videos", name_prefix=run_name,
            episode_trigger=lambda e: e < video)

    with wandb.init(project=project, name=f"test_{run_name}", group=env_name,
                    job_type="test", config={"env": env_name, "algo": algo,
                                             "run_name": run_name}) as run:
        durations, rewards = [], []
        for i in range(episodes):
            state, _ = env.reset(seed=1000 + i)   # same 100 starts for every model
            done, steps, total = False, 0, 0.0
            while not done:
                action = agent.select_action(state, greedy=True)
                state, reward, terminated, truncated, _ = env.step(action)
                steps += 1
                total += reward
                done = terminated or truncated
            durations.append(steps)
            rewards.append(total)
            run.log({"test_episode_duration": steps, "test_episode_reward": total}, step=i)
        env.close()

        summary = {
            "env": env_name, "algo": algo, "run_name": run_name, "episodes": episodes,
            "duration_mean": float(np.mean(durations)),
            "duration_std": float(np.std(durations)),
            "duration_min": min(durations), "duration_max": max(durations),
            "reward_mean": float(np.mean(rewards)), "reward_std": float(np.std(rewards)),
        }
        run.summary.update(summary)

        # Chart: duration per test episode + mean line
        os.makedirs("results/test", exist_ok=True)
        base = f"results/test/{run_name}"
        mean, std = summary["duration_mean"], summary["duration_std"]
        plt.figure(figsize=(8, 4))
        plt.plot(durations, marker="o", markersize=3, linewidth=1)
        plt.axhline(mean, color="red", linestyle="--",
                    label=f"mean = {mean:.1f} (std {std:.1f})")
        plt.xlabel("Test episode")
        plt.ylabel("Episode duration (steps)")
        plt.title(f"{algo.upper()} on {env_name}: {episodes} test episodes")
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"{base}.png", dpi=120)
        plt.close()
        run.log({"test_duration_chart": wandb.Image(f"{base}.png")})

    with open(f"{base}.json", "w") as f:
        json.dump({**summary, "durations": durations}, f, indent=2)
    print(json.dumps(summary, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--algos", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--video", type=int, default=0, metavar="N",
                   help="record the first N test episodes to videos/ (0 = no video)")
    p.add_argument("--run-name", default=None,
                   help="test this run instead of the sweep's best (needs one --algos)")
    p.add_argument("--project", default="rl-assignment-4")
    args = p.parse_args()
    if args.run_name and len(args.algos) != 1:
        raise SystemExit("--run-name needs exactly one model in --algos")
    for algo in args.algos:
        test(args.env, algo, args.episodes, args.video, args.project, args.run_name)


if __name__ == "__main__":
    main()
