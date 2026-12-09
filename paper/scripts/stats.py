import json, sys
import numpy as np
from pathlib import Path
R = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
rng = np.random.default_rng(0)
out = {}
for s, r in R.items():
    P = r["policies"]; ref = np.array(P["HPA-tuned"]["per_episode_reward"]); ref50 = np.array(P["HPA-50"]["per_episode_reward"])
    sw = r["hpa_sweep_test"]; pts = sorted(((v["cost"], v["viol_steps"]) for v in sw.values()))
    cs, vs = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
    out[s] = {}
    for n, p in P.items():
        if n in ("Random",): continue
        d = np.array(p["per_episode_reward"]) - ref
        bs = [rng.choice(d, d.size).mean() for _ in range(4000)]
        curve = float(np.interp(p["cost"], cs, vs))
        out[s][n] = dict(R=round(p["reward"],1), diff=round(d.mean(),1), lo=round(np.percentile(bs,2.5),1),
                         hi=round(np.percentile(bs,97.5),1), wins=int((d>0).sum()),
                         d50=round((np.array(p["per_episode_reward"])-ref50).mean(),1),
                         viol=round(p["viol_steps"],1), cost=round(p["cost"]), churn=round(p["churn"]),
                         curve_viol_at_cost=round(curve,1))
        print(s, n, out[s][n])
Path(sys.argv[2]).write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
