import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52514e", "axes.linewidth": 0.7, "xtick.color": "#52514e", "ytick.color": "#52514e",
    "pdf.fonttype": 42, "svg.fonttype": "none",
})
COL = {"DDPG-Δ": "#2a78d6", "TD3": "#eb6834", "SAC": "#1baf7a", "PPO-Δ": "#eda100", "PPO-D": "#6250d6"}
TITLES = {"synthetic": "Synthetic", "azure": "Azure Functions", "ali_machine": "Alibaba machine",
          "ali_micro": "Alibaba microservice", "gwat": "GWA-T (Bitbrains)"}

# ---------- Fig. 2: cost vs SLA-violating steps, HPA threshold curve ----------
fig, axes = plt.subplots(1, 5, figsize=(7.16, 1.95))
for ax, (src, title) in zip(axes, TITLES.items()):
    r = R[src]
    sw = r["hpa_sweep_test"]
    taus = sorted(sw, key=int)
    xs = [sw[t]["cost"] for t in taus]
    ys = [sw[t]["viol_steps"] for t in taus]
    ax.plot(xs, ys, "-", color="#a3a29b", lw=1.2, zorder=1)
    ax.scatter(xs, ys, s=7, color="#a3a29b", zorder=2)
    for t, x, y in zip(taus, xs, ys):
        if int(t) in (10, 30, 50, 70) and y <= 28:
            ax.annotate(t, (x, y), xytext=(2, 2), textcoords="offset points", fontsize=5.5, color="#7a7970")
    p = r["policies"]
    ax.scatter(p["HPA-50"]["cost"], p["HPA-50"]["viol_steps"], marker="s", s=22, color="#0b0b0b", zorder=4,
               label="HPA-50")
    ax.scatter(p["HPA-tuned"]["cost"], p["HPA-tuned"]["viol_steps"], marker="*", s=60, color="#0b0b0b",
               edgecolor="white", linewidth=0.5, zorder=4, label="HPA-tuned")
    for n, c in COL.items():
        if n in p:
            ax.scatter(p[n]["cost"], p[n]["viol_steps"], s=26, color=c, edgecolor="white", linewidth=0.6,
                       zorder=5, label=n)
    ax.set_title(title)
    ax.set_ylim(-1, 30)
    ax.set_xlabel("Cost (replica-steps)")
    ax.grid(color="#e6e5e0", lw=0.5)
    ax.set_axisbelow(True)
axes[0].set_ylabel("SLA-violating steps")
h, l = axes[1].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, frameon=False, bbox_to_anchor=(0.5, -0.02), handletextpad=0.3,
           columnspacing=1.2)
fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.6)
fig.savefig(OUT / "fig_frontier.pdf")
plt.close(fig)

# ---------- Fig. 3: Azure trajectory ----------
tr = R["azure"]["traj"]
fig, axes = plt.subplots(4, 1, figsize=(3.5, 3.7), sharex=True,
                         gridspec_kw={"height_ratios": [1.1, 1, 1, 1]})
load = [s[0] for s in tr["HPA-50"]]
t = range(1, len(load) + 1)
axes[0].plot(t, load, color="#52514e", lw=0.8)
axes[0].set_ylabel("Load")
need = [max(2, min(10, -(-l // 112.5))) for l in load]  # pods keeping u <= 0.75
names = [("HPA-50", "HPA-50"), ("HPA-tuned", f"HPA-tuned (τ={R['azure']['tau_star']}%)"), ("SAC", "SAC")]
for ax, (k, lab) in zip(axes[1:], names):
    reps = [s[1] for s in tr[k]]
    viol = [s[2] > 200 for s in tr[k]]
    ax.step(t, need, where="mid", color="#a3a29b", lw=0.8, ls=":")
    ax.step(t, reps, where="mid", color="#2a78d6", lw=1.0)
    for i, v in enumerate(viol):
        if v:
            ax.axvspan(i + 0.5, i + 1.5, color="#e34948", alpha=0.25, lw=0)
    nv, cost = sum(viol), sum(reps)
    ax.set_ylim(1, 11)
    ax.set_yticks([2, 6, 10])
    ax.set_ylabel("Pods")
    ax.set_title(f"{lab}: {nv} violating step{'s' if nv != 1 else ''}, {cost} replica-steps",
                 loc="left", fontsize=6.8, pad=2)
axes[-1].set_xlabel("Time step")
fig.tight_layout(h_pad=0.5)
fig.savefig(OUT / "fig_trace.pdf")
plt.close(fig)
print("figs ok")
