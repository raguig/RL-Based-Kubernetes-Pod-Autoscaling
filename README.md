# RL-Based Kubernetes Pod Autoscaling

Deep reinforcement-learning agents (DQN, DDPG, TD3, SAC, PPO) that learn how many pod replicas a
service should run. They are compared with the Kubernetes Horizontal Pod Autoscaler (HPA), both at its
usual 50 % CPU target and with the target tuned on the training traces. The agents are trained and
evaluated in a simulator driven by one synthetic workload and four public production traces.

🏆 **1st place at PEPPERS** with the poster in [`docs/poster/`](docs/poster/).

## Documents

| What | Where |
|---|---|
| Internship report (French, PDF + LaTeX source) | [`docs/report/`](docs/report/) |
| Paper: *Does DRL beat a tuned Kubernetes autoscaler?* (LaTeX, scripts, raw results) | [`paper/`](paper/) |
| Defence slides (French, PDF) | [`docs/presentation/`](docs/presentation/) |
| PEPPERS poster (PDF + PNG) | [`docs/poster/`](docs/poster/) |
| Early notes: reading notes, MDP specification, first synthetic vs. real results | [`docs/notes/`](docs/notes/) |

## Main findings

From [`paper/main.tex`](paper/main.tex). Each agent was trained once, with seed 42, and evaluated on 20 held-out episodes per source.

- **The baseline matters.** Against HPA at 50 %, the best agent improves the episode reward by 12 % to 47 %.
  Against HPA with a tuned target, the improvement is 2 % on the synthetic load and 10–17 % on the production traces.
  Tuning the target removes about 70 % of the apparent gain.
- **The agents still win where the load is bursty.** On all four production sources, SAC, TD3 and
  DDPG-Δ have fewer SLA violations than any HPA threshold at the same cost.
- **One configuration fails completely.** DDPG with an absolute replica action never autoscales: it
  stays at 2 or 10 replicas, and its actor's tanh output is saturated on every visited state.
- **Main limitation:** one training seed per agent. The confidence intervals cover evaluation episodes,
  not training runs.

| Source | Tuned HPA target | Best agent vs HPA-50 | Best agent vs tuned HPA |
|---|---|---|---|
| Synthetic sinusoid | 65 % | +12 % | +2 % |
| Azure Functions 2019 | 40 % | +16 % | +16 % |
| Alibaba machines 2018 | 25 % | +42 % | +15 % |
| Alibaba microservices 2021 | 50 % | +17 % | +17 % |
| GWA-T-12 Bitbrains | 10 % | +47 % | +10 % |

## Environment (`envs/autoscaling_env.py`)

- **State:** last 5 load values, latency, CPU utilisation, current replicas (8 values).
- **Actions:**
  - discrete: `{-2,-1,0,+1,+2}` replicas;
  - continuous absolute: a target replica count;
  - continuous delta: a change in `[-2, 2]` replicas.
- **Replicas:** 2 to 10. Each pod handles 150 load units per step.
- **Latency model:** `50 / (1 - utilisation)`, capped at 1000 ms. The SLA target is 200 ms.
- **Reward:** `-(alpha * SLA_violation + 0.5 * replicas + 0.1 * |change in replicas|)`, clipped to [-50, 50].
- **Episode:** 200 steps. One step is about 7 minutes of trace.

Registered environments: `Autoscaling-v0`, `AutoscalingContinuous-v0`, `AutoscalingContinuousDelta-v0`.

## Datasets

| Dataset | Loader | Raw location (not in repo) |
|---|---|---|
| Azure Functions 2019 (14 days) | `load_azure_day` | `data/workload_traces/` |
| Alibaba cluster-trace 2018 (machines) | `get_alibaba_train_test_traces` | `data/alibaba/machine_usage.csv` |
| Alibaba microservices 2021 | `get_alibaba_microservice_train_test_traces` | `data/alibaba_microservices/` |
| GWA-T-12 Bitbrains | `get_gwat_train_test_traces` | `data/gwat/` |

The raw traces are about 18 GB, so they are not committed. The repo does include the preprocessed
`.npz` caches (200-step traces, rescaled to [100, 900], with a train/test split). They are enough to
run the Alibaba, Alibaba-microservice and GWA-T evaluations. The Azure evaluation needs the raw Azure
CSVs.

## Layout

```
envs/        Gymnasium environment and dataset loaders
baselines/   HPA policy (Kubernetes rule ceil(N * CPU / target))
agents/      training scripts, one per algorithm and dataset
evaluation/  per-dataset evaluation scripts and plots
models/      trained Stable-Baselines3 models (+ VecNormalize statistics)
data/        preprocessed trace caches (.npz)
paper/       paper source, the scripts that produce every number and figure, raw results
docs/        report, slides, poster, early notes
```

## Usage

```bash
pip install -r requirements.txt

# train (examples)
python agents/train_dqn.py
python agents/train_gwat.py --help

# evaluate
python evaluation/evaluate.py            # synthetic workload
python evaluation/evaluate_realdata.py   # Azure held-out days 11-14
python evaluation/evaluate_alibaba.py
python evaluation/evaluate_alibaba_microservices.py
python evaluation/evaluate_gwat.py

# reproduce the paper's tables and figures (see paper/README.md)
python -X utf8 paper/scripts/eval_all.py paper/results/results.json
```

Evaluation reports the mean episode reward, SLA-violating steps, cost (replica-steps) and churn
(total replica changes) over 20 episodes.

## Note on the poster

The PEPPERS poster was co-authored with Ahmed Hadri and Driss Allaki. It reports a multi-seed
campaign (5 seeds, plus an oracle and a Holt forecaster) whose code is not in this repository. The
scripts here reproduce the single-seed results in [`paper/`](paper/) and the report.
