"""Pre-tanh activation of the actor for DDPG-Abs and DDPG-delta on visited states."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import DDPG
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
import envs  # noqa
from envs.data_loader import (get_alibaba_train_test_traces, get_alibaba_microservice_train_test_traces,
                              get_gwat_train_test_traces)

ali = get_alibaba_train_test_traces(prepare_if_missing=False)["test_traces"]
mic = get_alibaba_microservice_train_test_traces(prepare_if_missing=False)["test_traces"]
gw = get_gwat_train_test_traces(prepare_if_missing=False)["test_traces"]
SRC = {"synthetic": ("", None), "ali_machine": ("_alibaba", list(ali)),
       "ali_micro": ("_alibaba_micro", list(mic)), "gwat": ("_gwat", list(gw))}


def states(env, n_ep=5):
    obs_all = []
    for i in range(n_ep):
        obs, _ = env.reset(seed=1000 + i)
        for _ in range(200):
            obs_all.append(obs)
            obs, *_ = env.step(env.action_space.sample())
    return np.asarray(obs_all, dtype=np.float32)


def z_stats(model, obs):
    mu = model.actor.mu
    with torch.no_grad():
        z = mu[:-1](torch.as_tensor(obs)).numpy().ravel()
    a = np.abs(z)
    return {"median_abs_z": float(np.median(a)), "frac_gt3": float((a > 3).mean()),
            "obs_max": float(np.abs(obs).max())}


out = {}
for name, (s, tr) in SRC.items():
    kw = {"load_traces": tr} if tr is not None else {}
    env = gym.make("AutoscalingContinuous-v0", **kw)
    obs = states(env)
    out[name] = {"abs": z_stats(DDPG.load(f"models/ddpg_autoscaling{s}_v0"), obs)}
    p = f"models/ddpg_autoscaling_tuned_delta{s}_v0"
    vn = VecNormalize.load(p + "_vecnormalize.pkl", DummyVecEnv([lambda: gym.make("AutoscalingContinuousDelta-v0", **kw)]))
    vn.training = False
    nobs = vn.normalize_obs(obs).astype(np.float32)
    out[name]["delta"] = z_stats(DDPG.load(p), nobs)
    print(name, out[name], flush=True)
Path(sys.argv[1]).write_text(json.dumps(out))
