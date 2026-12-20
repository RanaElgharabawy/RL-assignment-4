# RL Assignment 4: A2C, PPO and SAC with hyperparameter tuning

Three actor-critic policy-gradient agents written in PyTorch: **A2C**, **PPO** and **SAC** (discrete-action version). They are trained and tested on three Gymnasium classic-control environments, **CartPole-v1**, **Acrobot-v1** and **MountainCar-v0**, with a grid search over the discount factor and learning rate. Every training and test run is tracked with Weights & Biases.

- **Report:** [`report/RL_Assignment4_Report.pdf`](report/RL_Assignment4_Report.pdf), with the results summary and answers to the assignment questions
- **W&B project:** https://forge.coreweave.com/wandb/omarreda-cairo-university/rl-assignment-4
- **W&B report (experiment charts):** https://forge.coreweave.com/wandb/omarreda-cairo-university/rl-assignment-4/reports/Assignment-4:-A2C,-PPO-and-SAC-with-hyperparameter-tuning--VmlldzoxODQ2MzAzMg==
- **Videos:** [`videos/`](videos)
- **All numbers:** [`results/summary.md`](results/summary.md)

## Repository layout

| Path | Contents |
|---|---|
| `src/model.py` | Networks: actor-critic (A2C/PPO), policy and Q networks (SAC). 2 hidden layers of 128 units |
| `src/agents/base.py` | Interface shared by the three agents (act, store, learn, save/load) |
| `src/agents/a2c.py` | A2C: 32-step rollouts, GAE, one gradient step per rollout |
| `src/agents/ppo.py` | PPO-Clip: 1024-step rollouts, 10 epochs of minibatches, clipped ratio |
| `src/agents/sac.py` | Discrete SAC: twin Q networks, target networks, automatic entropy temperature |
| `src/rollout_buffer.py`, `src/replay_memory.py` | On-policy rollout buffer with GAE (A2C/PPO); replay memory (SAC) |
| `src/train.py` | Trains one agent and logs it to W&B |
| `src/sweep.py` | Grid search over γ and learning rate; picks the best run |
| `src/test.py` | 100 greedy test episodes, duration chart, optional video |
| `src/report.py` | Builds `charts/*.png` and `results/summary.md` from the results |
| `src/wandb_report.py` | Publishes the experiment charts as a W&B report |
| `run_all.sh` | Every command needed to reproduce the results |
| `models/` | Trained networks: `<run>.pt` (last) and `<run>_best.pt` (best 100-episode average, the one tested) |
| `results/train/` | Summary and per-episode curves of every training run |
| `results/sweep/` | Grid table (`<algo>_<env>.csv`) and best run (`<algo>_<env>_best.json`) per model and environment |
| `results/test/` | 100-episode test results (`<run>.json`) and duration charts (`<run>.png`) |
| `results/ddqn_baseline/` | DDQN test results from Assignment 3, for comparison |
| `charts/` | Charts used in the report |
| `videos/` | Recordings of the trained agents (Gymnasium `RecordVideo`) |
| `report/` | The report (PDF and Word) |

Run names have the form `<algo>_<env>_g<gamma>_lr<lr>_s<seed>[_sh<shaping>]`, for example `ppo_Acrobot-v1_g0.99_lr0.0001_s0`.

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
wandb login            # paste your API key
```

To run without W&B, set `WANDB_MODE=disabled`.

## Usage

### Hyperparameter sweep (the main experiment)

```bash
python -m src.sweep --env <ENV> [--algos a2c ppo sac] [--extra-gammas 0.99] [--steps 100000] [--shaping 300]
```

- Trains every combination of `--gammas` (default `0.5 0.7 0.9`) and `--lrs` (default `1e-3 1e-4 1e-5`) for each model, one run at a time.
- `--extra-gammas` adds reference runs, for example `0.99`, the value used in Assignment 3. They appear in the table but are never picked as the best run.
- Writes `results/sweep/<algo>_<env>.csv` and `results/sweep/<algo>_<env>_best.json`.
- If it is stopped, run the same command again: runs that already finished are skipped.

### Train one agent

```bash
python -m src.train --env CartPole-v1 --algo ppo --gamma 0.99 --lr 1e-3 --steps 100000
```

| Option | Default | Meaning |
|---|---|---|
| `--env` | `CartPole-v1` | `CartPole-v1`, `Acrobot-v1` or `MountainCar-v0` |
| `--algo` | `ppo` | `a2c`, `ppo` or `sac` |
| `--gamma` | 0.9 | discount factor |
| `--lr` | 1e-3 | learning rate (actor and critic) |
| `--steps` | 100000 | environment steps |
| `--sac-train-freq` | 4 | SAC only: environment steps per update |
| `--shaping` | 0 (off) | MountainCar only: reward-shaping scale (see below) |
| `--seed` | 0 | random seed |

Other settings (rollout length, clip range, replay size and so on) are the defaults of each agent class in `src/agents/`.

### Test

```bash
python -m src.test --env <ENV> [--algos a2c ppo sac] [--video 3] [--reference] [--shaping 300]
```

- Runs **100 greedy episodes** (most likely action) with fixed seeds 1000–1099, on the unmodified environment. These are the same starting positions as in Assignment 3.
- By default it tests each model's best grid run. `--reference` tests the best γ = 0.99 run instead, and `--run-name` tests any run.
- Writes `results/test/<run>.json` and `results/test/<run>.png`, and logs a `test_<run>` run to W&B.
- `--video N` records the first N test episodes to `videos/`.

### Charts and report

```bash
python -m src.report         # charts/*.png and results/summary.md
python -m src.wandb_report   # W&B report with the experiment charts
```

### Reward shaping for MountainCar

MountainCar gives −1 on every step, and a random agent almost never reaches the flag. `--shaping K` adds the same potential-based shaping as in Assignment 3, during training only:

```
shaped reward = r + γ·Φ(s') − Φ(s),   Φ(s) = K · |velocity|
```

The logged rewards and all test results use the real environment reward. MountainCar was swept both without shaping, as the assignment states, and with `--shaping 300`.

## Main results (100 test episodes, duration mean ± std)

Best run of the required grid (γ ∈ {0.5, 0.7, 0.9} × lr ∈ {1e-3, 1e-4, 1e-5}), with the γ = 0.99 reference run in brackets:

| Environment | A2C | PPO | SAC | DDQN (Assignment 3) |
|---|---|---|---|---|
| CartPole-v1 (500 = perfect) | 316 ± 22 (**500 ± 0**) | 312 ± 27 (**500 ± 0**) | 359 ± 70 (498 ± 14) | 457 ± 138 / 440 ± 144 |
| Acrobot-v1 (lower is better) | 86.0 ± 30.3 (84.2 ± 14.1) | 98.5 ± 48.5 (**84.1 ± 9.3**) | 394 ± 122 (103 ± 35) | 80.5 ± 13.4 |
| MountainCar-v0, no shaping (200 = fail) | 200 ± 0 (200 ± 0) | 200 ± 0 (**130 ± 34**) | 200 ± 0 (200 ± 0) | 200 ± 0 |
| MountainCar-v0, shaping 300 | 181 ± 19 (140 ± 4) | 200 ± 0 (116 ± 3) | 187 ± 18 (**108 ± 18**) | 102 ± 14 / 99 ± 9 |

Training time per run (mean of the 9 grid runs): A2C 80–160 s, PPO 140–280 s, SAC 255–540 s (100k steps; MountainCar 200k).

Main findings:
- The required γ values are too short-sighted. On every environment the γ = 0.99 reference beat the best grid run, which agrees with Assignment 3.
- A2C and PPO tolerate a low γ far better than the Q-value-based SAC (and DQN in Assignment 3).
- PPO was the only model that solved MountainCar without reward shaping, and the most consistent model overall.

The report has the full results and answers to the assignment questions.
