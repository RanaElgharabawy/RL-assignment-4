"""Builds the report charts and tables from results/: python -m src.report

Reads results/sweep, results/train, results/test and results/ddqn_baseline, and writes
charts/*.png and results/summary.md. Nothing is retrained or re-tested.
"""
import csv
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ALGOS = ["a2c", "ppo", "sac"]
# Categorical slots 1-3 of the reference palette (colorblind-validated, fixed order).
COLORS = {"a2c": "#257de0", "ppo": "#f47230", "sac": "#00b894"}
DDQN_COLOR = "#666666"
TEXT = "#191919"
MUTED = "#666666"

# One "setting" per sweep: MountainCar was swept with and without reward shaping.
SETTINGS = [
    ("CartPole-v1", "CartPole-v1", 0),
    ("Acrobot-v1", "Acrobot-v1", 0),
    ("MountainCar-v0", "MountainCar-v0", 0),
    ("MountainCar-v0_sh300", "MountainCar-v0 (shaping 300)", 300),
]
# Assignment 3 DDQN results used for comparison (best checkpoint, 100 test episodes).
DDQN = {
    "CartPole-v1": ["test_ddqn_CartPole-v1_s0.json", "test_ddqn_CartPole-v1_s1.json"],
    "Acrobot-v1": ["test_ddqn_Acrobot-v1.json"],
    "MountainCar-v0": ["test_ddqn_MountainCar-v0_default_s0.json"],
    "MountainCar-v0_sh300": ["test_ddqn_MountainCar-v0_s0.json",
                             "test_ddqn_MountainCar-v0_s1.json"],
}
GOAL = {"CartPole-v1": "higher is better, 500 = perfect",
        "Acrobot-v1": "lower is better, 500 = failure",
        "MountainCar-v0": "lower is better, 200 = failure"}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
})


def load_json(path):
    with open(path) as f:
        return json.load(f)


def load_sweep(key, algo):
    path = f"results/sweep/{algo}_{key}.csv"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("gamma", "lr", "best_avg_reward_100", "final_avg_reward_100",
                  "train_time_sec"):
            r[k] = float(r[k])
        r["in_grid"] = r["in_grid"] == "True"
    return rows


def best_reference(rows):
    """Best of the gamma = 0.99 reference runs (not part of the required grid)."""
    ref = [r for r in rows if not r["in_grid"]]
    return max(ref, key=lambda r: r["best_avg_reward_100"]) if ref else None


def test_result(run_name):
    path = f"results/test/{run_name}.json"
    return load_json(path) if os.path.exists(path) else None


def ddqn_results(key):
    return [load_json(f"results/ddqn_baseline/{f}") for f in DDQN[key]]


def t_lr(run_name):
    return load_json(f"results/train/{run_name}.json")["lr"]


def env_of(key):
    return key.split("_")[0]


def fmt_lr(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


# --------------------------------------------------------------------------- charts

def chart_sweep(key, title, sweeps):
    """Heatmap of best 100-episode training average per (gamma, lr), one panel per model."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    all_vals = [r["best_avg_reward_100"] for a in ALGOS for r in sweeps[a]]
    vmin, vmax = min(all_vals), max(all_vals)
    for ax, algo in zip(axes, ALGOS):
        rows = sweeps[algo]
        gammas = sorted({r["gamma"] for r in rows})
        lrs = sorted({r["lr"] for r in rows}, reverse=True)
        grid = np.array([[next(r["best_avg_reward_100"] for r in rows
                               if r["gamma"] == g and r["lr"] == lr) for lr in lrs]
                         for g in gammas])
        im = ax.imshow(grid, cmap="Blues", vmin=vmin, vmax=vmax, aspect="auto")
        best = next(r for r in rows if r["run_name"] == sweeps["_best"][algo]["run_name"])
        for i, g in enumerate(gammas):
            for j, lr in enumerate(lrs):
                v = grid[i, j]
                dark = (v - vmin) / ((vmax - vmin) or 1) > 0.55
                is_best = g == best["gamma"] and lr == best["lr"]
                ax.text(j, i, f"{v:.0f}" + (" ★" if is_best else ""), ha="center",
                        va="center", fontsize=9, color="white" if dark else TEXT,
                        fontweight="bold" if is_best else "normal")
        ax.set_xticks(range(len(lrs)), [fmt_lr(lr) for lr in lrs])
        ax.set_yticks(range(len(gammas)),
                      [f"{g:g}" + (" (ref)" if g not in (0.5, 0.7, 0.9) else "")
                       for g in gammas])
        if 0.99 in gammas:   # separate the reference row from the required grid
            ax.axhline(gammas.index(0.99) - 0.5, color="white", linewidth=3)
        ax.grid(False)
        ax.set_xlabel("learning rate")
        if algo == "a2c":
            ax.set_ylabel("discount factor γ")
        ax.set_title(algo.upper())
    fig.colorbar(im, ax=axes, shrink=0.9, label="best 100-episode avg reward")
    fig.suptitle(f"{title}: hyperparameter sweep (★ = best of the required grid)",
                 color=TEXT)
    fig.savefig(f"charts/{key}_sweep.png", dpi=130)
    plt.close(fig)


def chart_curves(key, title, sweeps):
    """100-episode average training reward: best grid run (solid) and best γ = 0.99
    reference run (dashed) of each model."""
    fig, ax = plt.subplots(figsize=(8, 4.4), constrained_layout=True)
    for algo in ALGOS:
        runs = [(sweeps["_best"][algo]["run_name"], "-", "grid best"),
                (best_reference(sweeps[algo])["run_name"], "--", "ref")]
        for run, style, kind in runs:
            tr = load_json(f"results/train/{run}.json")
            r = np.array(tr["episode_rewards"])
            avg = [r[max(0, i - 99): i + 1].mean() for i in range(len(r))]
            x = np.array(tr["episode_end_steps"]) / 1000
            ax.plot(x, avg, color=COLORS[algo], linewidth=2 if style == "-" else 1.6,
                    linestyle=style,
                    label=f"{algo.upper()} {kind} (γ={tr['gamma']:g}, lr={fmt_lr(tr['lr'])})")
    ax.set_xlabel("environment steps (thousands)")
    ax.set_ylabel("avg reward, last 100 episodes")
    ax.set_title(f"{title}: training curves (solid = best of grid, dashed = γ 0.99 reference)",
                 fontsize=10)
    ax.legend(frameon=False, loc="best", fontsize=8, ncol=2)
    fig.savefig(f"charts/{key}_train_curves.png", dpi=130)
    plt.close(fig)


def chart_tests(key, title, sweeps, reference=False):
    """Duration of each of the 100 test episodes, one panel per model, shared y-axis.
    reference=True plots the best γ = 0.99 reference run instead of the grid's best."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, constrained_layout=True)
    ddqn = ddqn_results(key)
    ddqn_mean = np.mean([d["duration_mean"] for d in ddqn])
    for ax, algo in zip(axes, ALGOS):
        run = (best_reference(sweeps[algo])["run_name"] if reference
               else sweeps["_best"][algo]["run_name"])
        t = test_result(run)
        if t is None:
            continue
        d = t["durations"]
        ax.plot(range(1, len(d) + 1), d, color=COLORS[algo], linewidth=1.2, marker="o",
                markersize=3)
        ax.axhline(t["duration_mean"], color=COLORS[algo], linestyle="-", linewidth=1,
                   alpha=0.6)
        ax.axhline(ddqn_mean, color=DDQN_COLOR, linestyle="--", linewidth=1.2)
        ax.text(len(d), ddqn_mean, f"DDQN (A3) {ddqn_mean:.0f}", ha="right", va="center",
                color=MUTED, fontsize=8,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
        label = f"γ 0.99, lr {fmt_lr(t_lr(run))}" if reference else "grid best"
        ax.set_title(f"{algo.upper()} ({label}): {t['duration_mean']:.1f} ± "
                     f"{t['duration_std']:.1f}", fontsize=10)
        ax.set_xlabel("test episode")
    axes[0].set_ylabel("episode duration (steps)")
    fig.suptitle(f"{title}: 100 greedy test episodes ({GOAL[env_of(key)]})", color=TEXT)
    fig.savefig(f"charts/{key}_test_durations{'_ref' if reference else ''}.png", dpi=130)
    plt.close(fig)


def chart_train_time(all_sweeps):
    """Mean training time of the 9 grid runs per model and environment."""
    keys = [k for k, _, _ in SETTINGS if k in all_sweeps]
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    width = 0.26
    for i, algo in enumerate(ALGOS):
        means = [np.mean([r["train_time_sec"] for r in all_sweeps[k][algo] if r["in_grid"]])
                 for k in keys]
        xs = np.arange(len(keys)) + (i - 1) * width
        ax.bar(xs, means, width - 0.02, color=COLORS[algo], label=algo.upper())
        for x, m in zip(xs, means):
            ax.text(x, m, f"{m:.0f}", ha="center", va="bottom", fontsize=8, color=TEXT)
    ax.set_xticks(range(len(keys)),
                  [t.replace(" (", "\n(") for k, t, _ in SETTINGS if k in all_sweeps])
    ax.set_ylabel("seconds per run (mean of 9 grid runs)")
    ax.set_title("Training time per run (100k steps; MountainCar 200k)")
    ax.legend(frameon=False)
    ax.grid(axis="x", visible=False)
    fig.savefig("charts/train_time.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- tables

def summary_tables(all_sweeps):
    out = ["# Results summary", "",
           "Generated by `python -m src.report`. Durations are over 100 greedy test "
           "episodes (seeds 1000-1099) of the best checkpoint.", ""]
    for key, title, _ in SETTINGS:
        if key not in all_sweeps:
            continue
        sw = all_sweeps[key]
        out += [f"## {title}", "",
                "| Model | Best γ | Best lr | Best train avg100 | Train time (s) "
                "| Test duration mean ± std | Min-max |",
                "|---|---|---|---|---|---|---|"]
        for algo in ALGOS:
            b = sw["_best"][algo]
            t = test_result(b["run_name"])
            test = (f"{t['duration_mean']:.1f} ± {t['duration_std']:.1f}",
                    f"{t['duration_min']}-{t['duration_max']}") if t else ("not run", "")
            out.append(f"| {algo.upper()} | {b['gamma']:g} | {fmt_lr(b['lr'])} | "
                       f"{b['best_avg_reward_100']:.1f} | {b['train_time_sec']:.0f} | "
                       f"{test[0]} | {test[1]} |")
        for d, f in zip(ddqn_results(key), DDQN[key]):
            out.append(f"| DDQN (A3, `{f[10:-5]}`) | 0.99 | - | - | - | "
                       f"{d['duration_mean']:.1f} ± {d['duration_std']:.1f} | "
                       f"{d['duration_min']}-{d['duration_max']} |")
        out += ["", "Reference runs with γ = 0.99 (best learning rate, not part of the grid):",
                "", "| Model | lr | Best train avg100 | Test duration mean ± std |",
                "|---|---|---|---|"]
        for algo in ALGOS:
            r = best_reference(sw[algo])
            if r is None:
                continue
            t = test_result(r["run_name"])
            test = f"{t['duration_mean']:.1f} ± {t['duration_std']:.1f}" if t else "not run"
            out.append(f"| {algo.upper()} | {fmt_lr(r['lr'])} | "
                       f"{r['best_avg_reward_100']:.1f} | {test} |")
        out += ["", "Full grid (best 100-episode training average / train time):", "",
                "| Model | γ | lr=1e-3 | lr=1e-4 | lr=1e-5 |", "|---|---|---|---|---|"]
        for algo in ALGOS:
            for g in sorted({r["gamma"] for r in sw[algo]}):
                cells = []
                for lr in (1e-3, 1e-4, 1e-5):
                    r = next(r for r in sw[algo] if r["gamma"] == g and r["lr"] == lr)
                    cells.append(f"{r['best_avg_reward_100']:.1f} / {r['train_time_sec']:.0f}s")
                out.append(f"| {algo.upper()} | {g:g}{'' if g < 0.95 else ' (ref)'} | "
                           + " | ".join(cells) + " |")
        out.append("")
    with open("results/summary.md", "w", encoding="utf-8") as f:
        f.write("\n".join(out))


def main():
    os.makedirs("charts", exist_ok=True)
    all_sweeps = {}
    for key, title, _ in SETTINGS:
        sweeps = {a: load_sweep(key, a) for a in ALGOS}
        if any(v is None for v in sweeps.values()):
            print(f"skipping {key}: sweep not finished")
            continue
        sweeps["_best"] = {a: load_json(f"results/sweep/{a}_{key}_best.json") for a in ALGOS}
        all_sweeps[key] = sweeps
        chart_sweep(key, title, sweeps)
        chart_curves(key, title, sweeps)
        chart_tests(key, title, sweeps)
        chart_tests(key, title, sweeps, reference=True)
    if all_sweeps:
        chart_train_time(all_sweeps)
        summary_tables(all_sweeps)
    print("charts:", sorted(glob.glob("charts/*.png")))


if __name__ == "__main__":
    main()
