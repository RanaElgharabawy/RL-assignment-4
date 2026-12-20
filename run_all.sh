#!/usr/bin/env bash
# Reproduces every result in the report, one command at a time.
# The sweeps take a few hours on a laptop CPU. Independent lines (different environments
# or models) can be run in parallel terminals: each sweep skips runs that already finished.
set -e

# 1. Hyperparameter sweeps: gamma in {0.5, 0.7, 0.9} x lr in {1e-3, 1e-4, 1e-5},
#    plus gamma = 0.99 reference runs (the Assignment 3 value, never picked as best).
for env in CartPole-v1 Acrobot-v1; do
  python -m src.sweep --env $env --extra-gammas 0.99 --steps 100000
done
# MountainCar: without help, as the assignment states, and with the same potential-based
# reward shaping as Assignment 3. 200k steps because the reward is sparse.
python -m src.sweep --env MountainCar-v0 --extra-gammas 0.99 --steps 200000
python -m src.sweep --env MountainCar-v0 --extra-gammas 0.99 --steps 200000 --shaping 300

# 2. 100 greedy test episodes of each model's best run, recording the first 3 as video.
for env in CartPole-v1 Acrobot-v1 MountainCar-v0; do
  python -m src.test --env $env --video 3
done
python -m src.test --env MountainCar-v0 --shaping 300 --video 3

# 3. The best gamma = 0.99 reference run of each model, for the comparison with Assignment 3.
for env in CartPole-v1 Acrobot-v1 MountainCar-v0; do
  python -m src.test --env $env --reference
done
python -m src.test --env MountainCar-v0 --shaping 300 --reference

# 4. Charts and tables for the report.
python -m src.report
