"""Publishes the experiment charts as a Weights & Biases report: python -m src.wandb_report

Run after src.sweep and src.test. Prints the report URL. Each environment gets:
training curves of each model's best run and its gamma = 0.99 reference run, a parallel-
coordinates view of the whole sweep, training time, and the 100 test-episode durations.
"""
import argparse
import csv
import json

import wandb
import wandb_workspaces.reports.v2 as wr

from src.report import ALGOS, SETTINGS


def sweep_runs(key):
    """(best grid run, best reference run) names per model, from results/sweep."""
    out = {}
    for algo in ALGOS:
        with open(f"results/sweep/{algo}_{key}_best.json") as f:
            best = json.load(f)["run_name"]
        with open(f"results/sweep/{algo}_{key}.csv") as f:
            ref = [r for r in csv.DictReader(f) if r["in_grid"] == "False"]
        ref = max(ref, key=lambda r: float(r["best_avg_reward_100"]))["run_name"]
        out[algo] = (best, ref)
    return out


def name_filter(names):
    return "Name in [" + ", ".join(f"'{n}'" for n in names) + "] and State = 'finished'"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project", default="rl-assignment-4")
    p.add_argument("--entity", default=None, help="defaults to your W&B default entity")
    args = p.parse_args()
    entity = args.entity or wandb.Api().default_entity

    def runset(name, filters, groupby=None):
        return wr.Runset(entity=entity, project=args.project, name=name, filters=filters,
                         groupby=groupby or [])

    blocks = [
        wr.TableOfContents(),
        wr.P("A2C, PPO and SAC trained on CartPole-v1, Acrobot-v1 and MountainCar-v0 with a "
             "grid search over the discount factor γ ∈ {0.5, 0.7, 0.9} and learning rate ∈ "
             "{1e-3, 1e-4, 1e-5}, plus reference runs with γ = 0.99 (the Assignment 3 "
             "value). MountainCar was also trained with potential-based reward shaping. "
             "Every reported reward and test duration uses the real environment reward."),
    ]
    for key, title, shaping in SETTINGS:
        env = key.split("_")[0]
        runs = sweep_runs(key)
        best = [b for b, _ in runs.values()]
        refs = [r for _, r in runs.values()]
        shaping_filter = f"Config('shaping') = {float(shaping)}"
        blocks += [
            wr.H1(title),
            wr.P("Training curves: the best run of the required grid for each model "
                 "(and, below, the γ = 0.99 reference runs). Step = environment step."),
            wr.PanelGrid(
                runsets=[runset("best of grid", name_filter(best)),
                         runset("γ = 0.99 reference", name_filter(refs))],
                panels=[
                    wr.LinePlot(title="avg reward of last 100 episodes", x="Step",
                                y=["avg_reward_100"], smoothing_factor=0.0,
                                layout=wr.Layout(w=12, h=8)),
                    wr.LinePlot(title="episode length", x="Step", y=["episode_length"],
                                smoothing_factor=0.6, layout=wr.Layout(w=12, h=8)),
                ]),
            wr.P("The whole sweep: each line is one training run (γ, learning rate) and its "
                 "best 100-episode average reward."),
            wr.PanelGrid(
                runsets=[runset("all sweep runs",
                                f"Config('env') = '{env}' and {shaping_filter} "
                                f"and State = 'finished'")],
                panels=[
                    wr.ParallelCoordinatesPlot(
                        title="sweep: γ and learning rate vs best avg reward",
                        columns=[wr.ParallelCoordinatesPlotColumn(metric="c::algo"),
                                 wr.ParallelCoordinatesPlotColumn(metric="c::gamma"),
                                 wr.ParallelCoordinatesPlotColumn(metric="c::lr", log=True),
                                 wr.ParallelCoordinatesPlotColumn(
                                     metric="best_avg_reward_100")],
                        layout=wr.Layout(w=16, h=9)),
                    wr.BarPlot(title="training time (s), mean of the sweep",
                               metrics=["train_time_sec"], groupby="config.algo",
                               groupby_aggfunc="mean", groupby_rangefunc="minmax",
                               layout=wr.Layout(w=8, h=9)),
                ]),
            wr.P("100 greedy test episodes of each model's best run (and the γ = 0.99 "
                 "reference): duration of each episode."),
            wr.PanelGrid(
                runsets=[runset("tests", name_filter([f"test_{n}" for n in best + refs]))],
                panels=[
                    wr.LinePlot(title="test episode duration", x="Step",
                                y=["test_episode_duration"], smoothing_factor=0.0,
                                layout=wr.Layout(w=24, h=8)),
                ]),
        ]
    report = wr.Report(project=args.project, entity=entity,
                       title="Assignment 4: A2C, PPO and SAC with hyperparameter tuning",
                       description="Experiment charts for the report.", blocks=blocks)
    report.save()
    print(report.url)


if __name__ == "__main__":
    main()
