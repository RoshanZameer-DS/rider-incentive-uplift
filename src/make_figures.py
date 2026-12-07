"""Figures for the README, drawn from results/results.json (aggregated results only)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "results"
INK, MUTE, BLUE, ORANGE, RED = "#1f2937", "#9ca3af", "#2563eb", "#ea580c", "#b91c1c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTE, "text.color": INK, "axes.labelcolor": INK})

# 1. predicted vs actual visit uplift by quintile
q = R["visit_quintiles"]
x = np.arange(len(q))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.bar(x - 0.2, [r["predicted"] * 100 for r in q], 0.4, color=MUTE, label="Model's predicted uplift")
act = np.array([r["actual"] for r in q]) * 100
err = np.array([[r["actual"] - r["lo"] for r in q], [r["hi"] - r["actual"] for r in q]]) * 100
ax.bar(x + 0.2, act, 0.4, color=BLUE, yerr=err, capsize=3, label="Actual uplift (randomised test, 95% CI)")
ax.set_xticks(x, [f"Q{r['quintile']}" for r in q])
ax.set_xlabel("Customers grouped by predicted uplift (Q1 lowest, Q5 highest; out-of-fold)")
ax.set_ylabel("Extra visit rate, points")
ax.set_title("Visits: the model finds real differences, but ranks the bottom group imperfectly", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_visit_quintiles.png", dpi=160); plt.close(fig)

# 2. policy values with intervals
pol = [p for p in R["policies"] if p["policy"] != "Do nothing"]
pol = sorted(pol, key=lambda p: p["value_per_customer"])
fig, ax = plt.subplots(figsize=(7.5, 4.2))
for i, p in enumerate(pol):
    col = ORANGE if "primary" in p["policy"] else BLUE
    ax.errorbar(p["value_per_customer"], i, xerr=[[p["value_per_customer"] - p["lo"]], [p["hi"] - p["value_per_customer"]]],
                fmt="o", color=col, capsize=3)
ax.axvline(0, color=MUTE, lw=1)
ax.set_yticks(range(len(pol)), [p["policy"] for p in pol], fontsize=8)
ax.set_xlabel(f"Extra margin per customer vs sending nothing\n(margin {R['assumptions']['margin']:.0%}, offer cost {R['assumptions']['cost_per_offer']:.2f}, 95% bootstrap CI)")
ax.set_title("No targeting rule is proven better than e-mailing everyone", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig_policy_forest.png", dpi=160); plt.close(fig)

# 3. cost sensitivity at the base margin
cells = R["sensitivity"][str(R["assumptions"]["margin"])]
c = [r["cost"] for r in cells]
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(c, [r["all_mens_value"] for r in cells], color=INK, lw=2, label="E-mail everyone (men's)")
ax.plot(c, [r["uplift_value"] for r in cells], color=ORANGE, lw=1.6, label="Uplift policy (primary, spend)")
ax.plot(c, [r["t_spend_value"] for r in cells], color=BLUE, lw=1.6, ls="--", label="Uplift policy (T-learner, spend)")
ax.plot(c, [r["visit_value"] for r in cells], color=RED, lw=1.6, ls=":", label="Visit-lens policy (exploratory)")
ax.axhline(0, color=MUTE, lw=1)
ax.set_xlabel("Assumed cost per offer"); ax.set_ylabel("Extra margin per customer")
ax.set_title("What an offer must cost before sending it to everyone stops paying", loc="left", fontsize=10)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout(); fig.savefig(FIG / "fig_cost_sensitivity.png", dpi=160); plt.close(fig)

# 4. who reacts: visit uplift by segment
rows = []
for grp in ["newbie", "channel", "zip_code"]:
    for s in R["segments"][grp]:
        lab = ("new customer" if s["segment"] == "1" else "existing") if grp == "newbie" else s["segment"]
        rows.append((f"{grp}: {lab}", s))
fig, ax = plt.subplots(figsize=(7, 4))
for i, (lab, s) in enumerate(rows):
    ax.errorbar(s["visit_uplift"] * 100, i, xerr=[[(s["visit_uplift"] - s["visit_lo"]) * 100], [(s["visit_hi"] - s["visit_uplift"]) * 100]], fmt="o", color=BLUE, capsize=3)
ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
ax.axvline(0, color=MUTE, lw=1)
ax.set_xlabel("Extra visit rate from any e-mail, points (95% CI)")
ax.set_title("Who reacts: visit uplift by segment", loc="left", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "fig_segments.png", dpi=160); plt.close(fig)
print("figures written")
