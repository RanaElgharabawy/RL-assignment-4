"""Grid search over gamma and learning rate: python -m src.sweep --env Acrobot-v1

Runs one training at a time, so training times stay comparable. If it is stopped, run the
same command again: finished runs with the same settings are skipped.

--extra-gammas adds reference runs (for example 0.99, the value used in Assignment 3) with
every learning rate. They are listed in the table but never chosen as the best run, so the
best run always comes from the required grid.
"""
import argparse
import csv
import itertools
import json
import os

from src.agents import AGENTS
from src.train import ENVS, add_common_args, make_run_name, train

TABLE_KEYS = ("run_name", "algo", "env", "gamma", "lr", "steps", "seed", "shaping",
              "episodes", "best_avg_reward_100", "final_avg_reward_100", "train_time_sec")


def sweep_name(algo, env, shaping):
    return f"{algo}_{env}" + (f"_sh{shaping:g}" if shaping else "")


def finished_run(algo, env, gamma, lr, args):
    """Returns the saved summary if this exact run was already done, else None."""
    path = f"results/train/{make_run_name(algo, env, gamma, lr, args.seed, args.shaping)}.json"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        summary = json.load(f)
    same = summary["steps"] == args.steps
    if algo == "sac":
        same = same and summary["train_freq"] == args.sac_train_freq
    return summary if same else None


def pick_best(rows):
    """Highest best_avg_reward_100. A tie keeps the first run in the grid and is flagged."""
    top = max(r["best_avg_reward_100"] for r in rows)
    winners = [r for r in rows if r["best_avg_reward_100"] == top]
    return {**{k: winners[0][k] for k in TABLE_KEYS}, "tied_runs": len(winners)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--env", required=True, choices=ENVS)
    p.add_argument("--algos", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    p.add_argument("--gammas", nargs="+", type=float, default=[0.5, 0.7, 0.9])
    p.add_argument("--lrs", nargs="+", type=float, default=[1e-3, 1e-4, 1e-5])
    p.add_argument("--extra-gammas", nargs="*", type=float, default=[],
                   help="reference gammas, run but never picked as best")
    add_common_args(p)
    args = p.parse_args()

    os.makedirs("results/sweep", exist_ok=True)
    grid = [(g, lr, True) for g, lr in itertools.product(args.gammas, args.lrs)]
    grid += [(g, lr, False) for g, lr in itertools.product(args.extra_gammas, args.lrs)]
    for algo in args.algos:
        rows = []
        for i, (gamma, lr, in_grid) in enumerate(grid, 1):
            print(f"=== {args.env} {algo} {i}/{len(grid)}: gamma={gamma:g} lr={lr:g}"
                  + ("" if in_grid else " (reference)"), flush=True)
            summary = finished_run(algo, args.env, gamma, lr, args)
            if summary:
                print("already done, skipping")
            else:
                summary = train(args.env, algo, gamma, lr, args.steps,
                                args.sac_train_freq, args.seed, args.project, args.shaping)
            rows.append({**{k: summary[k] for k in TABLE_KEYS}, "in_grid": in_grid})

        # One table and one "best" file per model, so test.py knows what to load.
        base = f"results/sweep/{sweep_name(algo, args.env, args.shaping)}"
        with open(f"{base}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        best = pick_best([r for r in rows if r["in_grid"]])
        with open(f"{base}_best.json", "w") as f:
            json.dump(best, f, indent=2)
        print(f"BEST {algo} on {args.env}: gamma={best['gamma']:g} lr={best['lr']:g} "
              f"avg100={best['best_avg_reward_100']:.1f}")
        if best["tied_runs"] > 1:
            print(f"  note: {best['tied_runs']} runs tied, so this choice is arbitrary")


if __name__ == "__main__":
    main()
