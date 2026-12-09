"""Evaluate every saved model on every workload source with one set of metrics.

Run from the project root:  python <this file> <out.json>
Uses the project's own env, loaders, HPA baseline and saved models (seed 42 runs).
"""
import glob
import json
import sys
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

import numpy as np
import gymnasium as gym
from stable_baselines3 import DDPG, DQN, PPO, SAC, TD3

import envs  # noqa: F401  (registers the environments)
from envs.data_loader import (
    load_azure_day, rescale_to_range, get_alibaba_train_test_traces,
    get_alibaba_microservice_train_test_traces, get_gwat_train_test_traces,
)
from baselines.hpa_policy import HPAPolicy
from evaluation.evaluate import _normalize_action, make_vecnormalized_policy

N_EP, TEST_SEED, TRAIN_SEED = 20, 1000, 0
TAUS = list(range(30, 95, 5))


def run(env, policy, seed, keep_traj=False):
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    prev = u.replicas
    out = dict(reward=0.0, viol_steps=0, excess_ms=0.0, cost=0, churn=0)
    traj = []
    for _ in range(u.episode_length):
        a = _normalize_action(policy(obs, env), env)
        obs, r, term, trunc, info = env.step(a)
        out["reward"] += r
        out["viol_steps"] += int(info["latency"] > 200)
        out["excess_ms"] += max(0.0, info["latency"] - 200)
        out["cost"] += info["replicas"]
        out["churn"] += abs(info["replicas"] - prev)
        prev = info["replicas"]
        if keep_traj:
            traj.append((float(u.load_history[-1]), int(info["replicas"]), float(info["latency"])))
        if term or trunc:
            break
    return out, traj


def evaluate(env, policy, base_seed=TEST_SEED, n=N_EP):
    eps = [run(env, policy, base_seed + i)[0] for i in range(n)]
    res = {k: float(np.mean([e[k] for e in eps])) for k in eps[0]}
    res["reward_std"] = float(np.std([e["reward"] for e in eps]))
    res["per_episode_reward"] = [e["reward"] for e in eps]
    return res


def hpa_policy(tau):
    hpa = HPAPolicy(target_utilization=tau / 100)

    def f(obs, env):
        u = env.unwrapped
        d = int(np.clip(hpa.act(u.replicas, u.cpu) - u.replicas, -2, 2))
        return d + 2
    return f


def plain(cls, path):
    m = cls.load(path)
    return lambda obs, env: m.predict(obs, deterministic=True)[0]


def sources():
    files = sorted(glob.glob("data/workload_traces/invocations_per_function_md.anon.d*.csv"))
    az = [rescale_to_range(load_azure_day(f)) for f in files]
    ali = get_alibaba_train_test_traces(prepare_if_missing=False)
    mic = get_alibaba_microservice_train_test_traces(prepare_if_missing=False)
    gw = get_gwat_train_test_traces(prepare_if_missing=False)
    return {
        "synthetic": (None, None, ""),
        "azure": (az[:10], az[10:], "realdata"),
        "ali_machine": (list(ali["train_traces"]), list(ali["test_traces"]), "alibaba"),
        "ali_micro": (list(mic["train_traces"]), list(mic["test_traces"]), "alibaba_micro"),
        "gwat": (list(gw["train_traces"]), list(gw["test_traces"]), "gwat"),
    }


def model_paths(tag):
    s = f"_{tag}" if tag else ""
    if tag == "realdata":
        dqn = [("DQN", "models/dqn_autoscaling_realdata_v0"),
               ("DQN-LS", "models/dqn_autoscaling_realdata_lowstab_v0")]
    elif tag == "":
        dqn = [("DQN", "models/dqn_autoscaling_v0")]
    else:
        dqn = [("DQN", f"models/dqn_autoscaling{s}_v0")]
    vec = [
        ("DDPG-Δ", DDPG, f"models/ddpg_autoscaling_tuned_delta{s}_v0", "AutoscalingContinuousDelta-v0"),
        ("TD3", TD3, f"models/td3_autoscaling_delta{s}_v0", "AutoscalingContinuousDelta-v0"),
        ("SAC", SAC, f"models/sac_autoscaling_delta{s}_v0", "AutoscalingContinuousDelta-v0"),
        ("PPO-D", PPO, f"models/ppo_autoscaling_discrete{s}_v0", "Autoscaling-v0"),
        ("PPO-Δ", PPO, f"models/ppo_autoscaling_delta{s}_v0", "AutoscalingContinuousDelta-v0"),
    ]
    return dqn, f"models/ddpg_autoscaling{s}_v0", vec


def main(out_path):
    results = {}
    for name, (train, test, tag) in sources().items():
        print("==", name, flush=True)
        mk = lambda eid, tr: gym.make(eid, load_traces=tr) if tr is not None else gym.make(eid)
        disc, absc, delt = mk("Autoscaling-v0", test), mk("AutoscalingContinuous-v0", test), mk("AutoscalingContinuousDelta-v0", test)
        disc_train = mk("Autoscaling-v0", train)
        r = {"policies": {}, "hpa_sweep_test": {}, "hpa_sweep_train": {}}

        # HPA threshold sweep: train traces (for tuning) and test traces (frontier)
        for tau in TAUS:
            r["hpa_sweep_train"][tau] = evaluate(disc_train, hpa_policy(tau), base_seed=TRAIN_SEED)["reward"]
            res = evaluate(disc, hpa_policy(tau))
            r["hpa_sweep_test"][tau] = {k: res[k] for k in ("reward", "viol_steps", "cost", "churn")}
        tau_star = max(TAUS, key=lambda t: r["hpa_sweep_train"][t])
        r["tau_star"] = tau_star

        rand = lambda obs, env: env.action_space.sample()
        pol = {"Random": (disc, rand), "HPA-50": (disc, hpa_policy(50)),
               f"HPA-tuned": (disc, hpa_policy(tau_star))}
        dqn, ddpg_abs, vec = model_paths(tag)
        for n, p in dqn:
            pol[n] = (disc, plain(DQN, p))
        pol["DDPG-Abs"] = (absc, plain(DDPG, ddpg_abs))
        for n, cls, p, eid in vec:
            if Path(p + ".zip").exists() and Path(p + "_vecnormalize.pkl").exists():
                kw = {"load_traces": test} if test is not None else {}
                env = {"Autoscaling-v0": disc, "AutoscalingContinuousDelta-v0": delt}[eid]
                pol[n] = (env, make_vecnormalized_policy(cls, p, p + "_vecnormalize.pkl", eid, kw))
        for n, (env, f) in pol.items():
            r["policies"][n] = evaluate(env, f)
            print(f"  {n:10s} {r['policies'][n]['reward']:9.1f} viol={r['policies'][n]['viol_steps']:5.1f} "
                  f"cost={r['policies'][n]['cost']:7.1f} churn={r['policies'][n]['churn']:6.1f}", flush=True)

        # DDPG-Abs: which constant does it pick?
        _, tr = run(absc, pol["DDPG-Abs"][1], TEST_SEED, keep_traj=True)
        r["ddpg_abs_replicas"] = sorted({t[1] for t in tr})

        # example trajectories (first test episode) for the figure
        if name == "azure":
            r["traj"] = {n: run(pol[n][0], pol[n][1], TEST_SEED, keep_traj=True)[1]
                         for n in ("HPA-50", "HPA-tuned", "SAC")}
        results[name] = r
        Path(out_path).write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")
    print("done")


if __name__ == "__main__":
    main(sys.argv[1])
