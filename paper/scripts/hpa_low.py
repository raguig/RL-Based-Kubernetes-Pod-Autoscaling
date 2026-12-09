import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[2])))
sys.path.insert(0, str(Path.cwd()))
import gymnasium as gym
import eval_all as E
src = E.sources()
R = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
for name, (train, test, _) in src.items():
    mk = lambda tr: gym.make("Autoscaling-v0", load_traces=tr) if tr is not None else gym.make("Autoscaling-v0")
    d, dt = mk(test), mk(train)
    r = R[name]
    for tau in (10, 15, 20, 25):
        r["hpa_sweep_train"][str(tau)] = E.evaluate(dt, E.hpa_policy(tau), base_seed=E.TRAIN_SEED)["reward"]
        res = E.evaluate(d, E.hpa_policy(tau))
        r["hpa_sweep_test"][str(tau)] = {k: res[k] for k in ("reward", "viol_steps", "cost", "churn")}
    best = max(r["hpa_sweep_train"], key=lambda t: r["hpa_sweep_train"][t])
    if int(best) != r["tau_star"]:
        res = E.evaluate(d, E.hpa_policy(int(best)))
        r["tau_star"] = int(best)
        r["policies"]["HPA-tuned"] = res
        if name == "azure":
            r["traj"]["HPA-tuned"] = E.run(d, E.hpa_policy(int(best)), E.TEST_SEED, keep_traj=True)[1]
    p = r["policies"]["HPA-tuned"]
    print(name, "tau*", r["tau_star"], {t: round(r["hpa_sweep_train"][t]) for t in ("10","15","20","25","30")},
          "test", round(p["reward"],1), round(p["viol_steps"],1), round(p["cost"],1), round(p["churn"],1), flush=True)
Path(sys.argv[1]).write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
