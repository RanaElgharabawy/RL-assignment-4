"""Trains one agent: python -m src.train --env CartPole-v1 --algo ppo --gamma 0.9 --lr 1e-3

MountainCar with reward shaping: add --shaping 300 (training only; see train()).
"""
import argparse
import json
import os
import random
import time

import gymnasium as gym
import numpy as np
import torch
import wandb

from src.agents import AGENTS

ENVS = ["CartPole-v1", "Acrobot-v1", "MountainCar-v0"]


def add_common_args(p):
    """Settings that must be the same in every run for the comparison to be fair."""
    p.add_argument("--steps", type=int, default=100_000, help="environment steps per run")
    p.add_argument("--sac-train-freq", type=int, default=4,
                   help="SAC only: environment steps per update")
    p.add_argument("--shaping", type=float, default=0.0,
                   help="MountainCar only: velocity reward-shaping scale (0 = off)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--project", default="rl-assignment-4")


def make_run_name(algo, env, gamma, lr, seed, shaping=0.0):
    name = f"{algo}_{env}_g{gamma:g}_lr{lr:g}_s{seed}"
    return name + (f"_sh{shaping:g}" if shaping else "")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(env_name, algo, gamma, lr, steps, sac_train_freq, seed, project, shaping=0.0):
    """Runs one training and returns its summary, also saved to results/train/."""
    if shaping and env_name != "MountainCar-v0":
        raise SystemExit("--shaping is only defined for MountainCar-v0")
    # The networks are tiny: one thread is faster, and lets several runs share the CPU.
    torch.set_num_threads(1)
    set_seed(seed)
    run_name = make_run_name(algo, env_name, gamma, lr, seed, shaping)
    config = {"env": env_name, "algo": algo, "gamma": gamma, "lr": lr,
              "steps": steps, "seed": seed, "shaping": shaping}
    extra = {}
    if algo == "sac":
        config["train_freq"] = extra["train_freq"] = sac_train_freq

    env = gym.make(env_name)
    agent = AGENTS[algo](
        env.observation_space.shape[0], env.action_space.n, gamma=gamma, lr=lr, **extra)
    os.makedirs("models", exist_ok=True)
    os.makedirs("results/train", exist_ok=True)

    with wandb.init(project=project, name=run_name, group=env_name, job_type="train",
                    config=config) as run:
        rewards, lengths, end_steps, losses = [], [], [], []
        best_avg = -float("inf")
        episode_reward, episode_length = 0.0, 0
        start_time = time.time()
        state, _ = env.reset(seed=seed)

        for step in range(1, steps + 1):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            # Potential-based shaping, phi(s) = shaping * |velocity| (same as Assignment 3):
            # rewards building speed without changing which policy is optimal. Only the
            # agent sees it; every logged and reported reward is the real one.
            train_reward = reward
            if shaping:
                next_phi = 0.0 if terminated else abs(next_state[1])
                train_reward += shaping * (gamma * next_phi - abs(state[1]))
            agent.store(state, action, train_reward, next_state, terminated, truncated)
            metrics = agent.learn()
            if metrics is not None:
                losses.append(metrics)

            state = next_state
            episode_reward += reward
            episode_length += 1
            if not (terminated or truncated):
                continue

            rewards.append(episode_reward)
            lengths.append(episode_length)
            end_steps.append(step)
            avg100 = float(np.mean(rewards[-100:]))
            if len(rewards) >= 100 and avg100 > best_avg:
                best_avg = avg100
                agent.save(f"models/{run_name}_best.pt")

            log = {"episode": len(rewards), "episode_reward": episode_reward,
                   "episode_length": episode_length, "avg_reward_100": avg100,
                   "elapsed_sec": time.time() - start_time}
            if losses:   # average over the updates made during this episode
                log.update({f"train/{k}": float(np.mean([m[k] for m in losses]))
                            for k in losses[0]})
            run.log(log, step=step)
            if len(rewards) % 50 == 0:
                print(f"[{run_name}] step {step}/{steps} episode {len(rewards)} "
                      f"avg100 {avg100:.1f}", flush=True)

            losses = []
            episode_reward, episode_length = 0.0, 0
            state, _ = env.reset()

        train_time = time.time() - start_time
        env.close()
        if not rewards:
            raise SystemExit("No episode finished: increase --steps")

        final_avg = float(np.mean(rewards[-100:]))
        agent.save(f"models/{run_name}.pt")
        if len(rewards) < 100:   # very short runs never reach a 100-episode average
            best_avg = final_avg
            agent.save(f"models/{run_name}_best.pt")

        summary = {**config, "run_name": run_name, "episodes": len(rewards),
                   "best_avg_reward_100": best_avg, "final_avg_reward_100": final_avg,
                   "train_time_sec": train_time}
        run.summary.update(summary)

    with open(f"results/train/{run_name}.json", "w") as f:
        # The per-episode curves are kept so the report charts can be redrawn offline.
        json.dump({**summary, "episode_rewards": rewards, "episode_lengths": lengths,
                   "episode_end_steps": end_steps}, f)
    print(f"[{run_name}] best avg100 {best_avg:.1f}, final avg100 {final_avg:.1f}, "
          f"{train_time:.0f}s", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="CartPole-v1", choices=ENVS)
    p.add_argument("--algo", default="ppo", choices=list(AGENTS))
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--lr", type=float, default=1e-3)
    add_common_args(p)
    args = p.parse_args()
    train(args.env, args.algo, args.gamma, args.lr,
          args.steps, args.sac_train_freq, args.seed, args.project, args.shaping)


if __name__ == "__main__":
    main()
