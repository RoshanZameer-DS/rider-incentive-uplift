"""Rider Incentive Uplift Engine: live explorer. Reads aggregated results only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R = json.loads((Path(__file__).parent / "results.json").read_text())
A = R["assumptions"]

st.set_page_config(page_title="Rider Incentive Uplift Engine", layout="wide")
st.title("Rider Incentive Uplift Engine")
st.caption("Who should get an offer, and is paying for targeting worth it? Built on a real randomised "
           "e-mail test (64,000 customers) as a stand-in for a rider-incentive experiment. "
           "Margin and offer cost are assumptions you can change below.")

t1, t2, t3, t4, t5 = st.tabs(["The experiment", "Who reacts", "Is targeting worth it?",
                              "How big a test?", "Limits"])

# ------------------------------------------------------------------ tab 1
with t1:
    st.subheader("Three randomised arms")
    arms = pd.DataFrame(R["arms"]).rename(columns={"arm": "Arm", "n": "Customers", "visit": "Visit rate",
                                                   "conversion": "Purchase rate", "spend": "Spend / customer"})
    st.dataframe(arms[["Arm", "Customers", "Visit rate", "Purchase rate", "Spend / customer"]]
                 .style.format({"Visit rate": "{:.1%}", "Purchase rate": "{:.2%}", "Spend / customer": "${:.2f}"}),
                 hide_index=True, width="stretch")
    st.subheader("Average effect versus no e-mail (95% confidence interval)")
    rows = []
    for k, v in R["ate"].items():
        arm, metric = k.split("|")
        f = (lambda x: f"{x*100:+.2f} pts") if metric != "spend" else (lambda x: f"${x:+.2f}")
        rows.append({"Arm": arm, "Outcome": metric, "Effect": f(v["effect"]),
                     "95% CI": f"{f(v['lo'])} to {f(v['hi'])}", "p-value": f"{v['p']:.4f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c = R["checks"]
    a, b = st.columns(2)
    a.metric("Sample-ratio check (p)", f"{c['sample_ratio_p']:.2f}",
             help="Were the three arms the sizes randomisation should give? High p = no sign of a problem.")
    b.metric("Smallest covariate-balance p", f"{c['min_balance_p']:.2f}",
             help="Are customers alike across arms before the e-mail? High p = no sign of a problem.")
    st.info("The experiment passes both integrity checks, so the average effects can be read as causal. "
            "The men's e-mail beats the women's e-mail on every outcome.")

# ------------------------------------------------------------------ tab 2
with t2:
    st.subheader("Do customers really react differently?")
    het = R["heterogeneity"]
    hr = [{"Arm": k.split("|")[0], "Outcome": k.split("|")[1], "Test statistic": round(v["chi2"], 1),
           "p-value": "< 0.0001" if v["p"] < 1e-4 else f"{v['p']:.3f}"} for k, v in het.items()]
    st.dataframe(pd.DataFrame(hr), hide_index=True, width="stretch")
    st.markdown("**Visits: yes, decisively.** **Spend: not detectable at this sample size** "
                "(only 0.9% of customers buy anything in the two-week window).")
    q = R["visit_quintiles"]
    fig = go.Figure()
    fig.add_bar(x=[f"Q{r['quintile']}" for r in q], y=[r["predicted"] * 100 for r in q],
                name="Model's predicted uplift", marker_color="#9ca3af")
    fig.add_bar(x=[f"Q{r['quintile']}" for r in q], y=[r["actual"] * 100 for r in q],
                name="Actual uplift (95% CI)", marker_color="#2563eb",
                error_y=dict(type="data", symmetric=False,
                             array=[(r["hi"] - r["actual"]) * 100 for r in q],
                             arrayminus=[(r["actual"] - r["lo"]) * 100 for r in q]))
    fig.update_layout(barmode="group", height=360, yaxis_title="Extra visit rate, points",
                      xaxis_title="Customers grouped by predicted uplift (out of fold)",
                      margin=dict(t=30, b=10), legend=dict(orientation="h", y=1.12))
    st.plotly_chart(fig, width="stretch")
    st.caption("The model separates high from low reactors (about 3.8 to 8.5 points from Q2 to Q5), "
               "but it mis-ranks the lowest group: Q1 is predicted lowest and comes out higher. Shown as is.")
    grp = st.selectbox("Segment view", ["newbie", "channel", "zip_code", "history_segment", "recency_band"])
    sg = pd.DataFrame(R["segments"][grp])
    fig2 = go.Figure(go.Scatter(x=sg["visit_uplift"] * 100, y=sg["segment"], mode="markers",
                                marker=dict(color="#2563eb", size=9),
                                error_x=dict(type="data", symmetric=False,
                                             array=(sg["visit_hi"] - sg["visit_uplift"]) * 100,
                                             arrayminus=(sg["visit_uplift"] - sg["visit_lo"]) * 100)))
    fig2.update_layout(height=300, xaxis_title="Extra visit rate from any e-mail, points (95% CI)",
                       margin=dict(t=10, b=10))
    st.plotly_chart(fig2, width="stretch")

# ------------------------------------------------------------------ tab 3
with t3:
    st.subheader("Set the economics")
    c1, c2 = st.columns(2)
    margin = c1.select_slider("Contribution margin on spend (assumption)", options=[0.3, 0.4, 0.5, 0.6, 0.7],
                              value=A["margin"])
    cost = c2.slider("Cost per offer (assumption)", 0.0, 1.0, A["cost_per_offer"], 0.05)
    cells = pd.DataFrame(R["sensitivity"][str(margin)])
    row = cells.iloc[(cells["cost"] - cost).abs().argmin()]
    m1, m2, m3, m4 = st.columns(4)
    money = lambda v: f"-${abs(v):.3f}" if v < 0 else f"+${v:.3f}"
    m1.metric("E-mail everyone (men's)", money(row["all_mens_value"]))
    m1.caption("100% contacted")
    m2.metric("Uplift policy (primary)", money(row["uplift_value"]))
    m2.caption(f"{row['uplift_treated']:.0%} contacted")
    m3.metric("Uplift policy (T-learner, spend)", money(row["t_spend_value"]))
    m3.caption(f"{row['t_spend_treated']:.0%} contacted")
    m4.metric("Visit-lens (exploratory)", money(row["visit_value"]))
    m4.caption(f"{row['visit_treated']:.0%} contacted")
    st.caption("Extra margin per customer in the base, versus sending nothing.")
    fig3 = go.Figure()
    for col, name, colr, dash in [("all_mens_value", "E-mail everyone (men's)", "#1f2937", "solid"),
                                  ("uplift_value", "Uplift policy (primary)", "#ea580c", "solid"),
                                  ("t_spend_value", "Uplift, T-learner spend", "#2563eb", "dash"),
                                  ("visit_value", "Visit-lens (exploratory)", "#b91c1c", "dot")]:
        fig3.add_scatter(x=cells["cost"], y=cells[col], name=name, line=dict(color=colr, dash=dash))
    fig3.add_vline(x=cost, line_color="#9ca3af")
    fig3.add_hline(y=0, line_color="#9ca3af")
    fig3.update_layout(height=340, xaxis_title="Cost per offer", yaxis_title="Extra margin per customer",
                       margin=dict(t=10, b=10), legend=dict(orientation="h", y=1.15))
    st.plotly_chart(fig3, width="stretch")
    be = cells.loc[cells["all_mens_value"] > 0, "cost"].max()
    st.markdown(f"At a {margin:.0%} margin, e-mailing everyone with the men's version stays profitable up to an "
                f"offer cost of about **${be:.2f}**.")
    st.subheader("Base case with 95% bootstrap intervals")
    pol = pd.DataFrame(R["policies"])
    pol = pol[pol["policy"] != "Do nothing"].sort_values("value_per_customer")
    fig4 = go.Figure(go.Scatter(x=pol["value_per_customer"], y=pol["policy"], mode="markers",
                                marker=dict(color="#2563eb", size=9),
                                error_x=dict(type="data", symmetric=False,
                                             array=pol["hi"] - pol["value_per_customer"],
                                             arrayminus=pol["value_per_customer"] - pol["lo"])))
    fig4.add_vline(x=0, line_color="#9ca3af")
    fig4.update_layout(height=360, margin=dict(t=10, b=10),
                       xaxis_title=f"Extra margin per customer (margin {A['margin']:.0%}, cost {A['cost_per_offer']:.2f})")
    st.plotly_chart(fig4, width="stretch")
    st.warning("Verdict: the intervals overlap. On this data no targeting rule is proven better than "
               "e-mailing everyone. The honest recommendation is to send the men's version broadly, "
               "and to run a larger test before paying for personalisation.")

# ------------------------------------------------------------------ tab 4
with t4:
    st.subheader("How big a test do you need to see a visit lift?")
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize
    base = st.slider("Baseline visit rate", 0.02, 0.40, float(round(R["power_visit"]["baseline_rate"], 3)), 0.005)
    lift = st.slider("Lift you want to detect (absolute, points)", 0.5, 10.0, 2.0, 0.5) / 100
    pw = st.select_slider("Power", options=[0.7, 0.8, 0.9], value=0.8)
    es = proportion_effectsize(base + lift, base)
    n = int(np.ceil(NormalIndPower().solve_power(es, power=pw, alpha=0.05)))
    st.metric("Customers needed per arm", f"{n:,}", help="Two-sided test, 5% significance.")
    st.caption("Two-proportion test, normal approximation. Detecting a difference in how well two targeting "
               "rules perform needs far more data than detecting one average lift.")

# ------------------------------------------------------------------ tab 5
with t5:
    st.subheader("What this does and does not show")
    st.markdown("""
- **Stand-in data.** The data is a retail e-mail test, not rider data. The offer, activation and cost framing is an analogy for rider incentives.
- **Assumptions.** Margin and cost per offer are assumptions, not measurements. Change them above.
- **Noisy spend.** About 0.9% of customers buy in the window, so dollar-level targeting cannot be confirmed here.
- **Pre-declared vs exploratory.** The primary model was fixed before any results were seen. It did not beat random on spend. The visit-lens policy and the heterogeneity test were added after the first results and are labelled exploratory.
- **Many comparisons.** Several policies and models were compared. Differences between them are within noise.
- **Data licence.** The source file has no stated licence, so it is not redistributed. This app ships aggregated results only.
- **Method notes.** Out-of-fold predictions (5-fold, 3 repeats). Policy values use inverse-propensity weighting on the randomised assignment. Intervals are bootstrap (300 resamples).
""")
