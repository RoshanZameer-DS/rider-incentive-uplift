"""Rider Incentive Uplift Engine: live explorer. Reads aggregated results only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

R = json.loads((Path(__file__).parent / "results.json").read_text())
A = R["assumptions"]

# ------------------------------------------------------------------ design tokens
BG, PANEL, PANEL_HI = "#0B101D", "#131927", "#181F2F"
HAIR, HAIR_STRONG = "#2B303E", "#424656"
LIME, AMBER, INK, MUTE, RED = "#B8FF2E", "#FFB020", "#EEF0FF", "#A6ABBD", "#FFB4AB"
MONO = "Source Code Pro, monospace"

st.set_page_config(page_title="Rider Incentive Uplift Engine", layout="wide")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;500;600&family=Source+Code+Pro:wght@400;500;600&family=Wix+Madefor+Display:wght@600;700&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Instrument Sans', sans-serif; }}
.stApp {{
  background-color: {BG};
  background-image:
    linear-gradient(to right, rgba(43,48,62,.24) 1px, transparent 1px),
    linear-gradient(to bottom, rgba(43,48,62,.24) 1px, transparent 1px);
  background-size: 64px 64px;
}}
header[data-testid="stHeader"] {{ background: transparent; }}
footer, #MainMenu {{ visibility: hidden; }}
.block-container {{ max-width: 1180px; padding-top: 2.2rem; }}
h1, h2, h3 {{ font-family: 'Wix Madefor Display', sans-serif !important; letter-spacing: -.3px; }}
.eyebrow {{ font-family: {MONO}; font-size: 11px; letter-spacing: .8px; text-transform: uppercase; color: {MUTE}; display:flex; gap:10px; align-items:center; flex-wrap:wrap; }}
.dot {{ width:8px; height:8px; border-radius:50%; background:{LIME}; box-shadow:0 0 10px {LIME}; display:inline-block; }}
.hero-title {{ font-family:'Wix Madefor Display',sans-serif; font-weight:700; font-size:44px; line-height:1.08; letter-spacing:-.8px; color:{INK}; margin:.4rem 0 .2rem; }}
.verdict {{ font-family:'Wix Madefor Display',sans-serif; font-weight:600; font-size:24px; letter-spacing:-.3px; color:{INK}; }}
.verdict span {{ color:{AMBER}; }}
.tiles {{ display:grid; grid-template-columns:repeat(3,1fr); border:1px solid {HAIR}; border-radius:6px; background:#090E1B; margin:1.2rem 0 .4rem; }}
.tile {{ padding:22px 24px; border-right:1px solid {HAIR}; }}
.tile:last-child {{ border-right:none; }}
.tile .lab {{ font-family:{MONO}; font-size:11px; letter-spacing:.8px; text-transform:uppercase; color:{MUTE}; display:flex; justify-content:space-between; gap:8px; }}
.tile .lab b {{ font-weight:500; color:{LIME}; }}
.tile .lab b.amb {{ color:{AMBER}; }}
.tile .num {{ font-family:'Source Code Pro',monospace; font-weight:600; font-size:50px; line-height:1.15; letter-spacing:-1.5px; margin:14px 0 6px; }}
.num.lime {{ color:{LIME}; text-shadow:0 0 28px rgba(184,255,46,.28), 0 0 8px rgba(184,255,46,.14); }}
.num.amber {{ color:{AMBER}; text-shadow:0 0 26px rgba(255,176,32,.28), 0 0 8px rgba(255,176,32,.14); }}
.tile .sub {{ font-size:12.5px; color:{MUTE}; line-height:1.5; }}
.panel-title {{ font-family:{MONO}; font-size:11px; letter-spacing:.8px; text-transform:uppercase; color:{MUTE}; margin-top:1.2rem; }}
.cards {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin:.6rem 0 1rem; }}
.card {{ background:{PANEL}; border:1px solid {HAIR}; border-radius:6px; padding:16px 18px; }}
.card.best {{ border-color:{LIME}; box-shadow:0 0 0 1px rgba(184,255,46,.25), 0 0 22px rgba(184,255,46,.10); }}
.card .name {{ font-family:{MONO}; font-size:11px; letter-spacing:.6px; text-transform:uppercase; color:{MUTE}; min-height:30px; }}
.card .val {{ font-family:'Source Code Pro',monospace; font-weight:600; font-size:30px; letter-spacing:-.6px; margin:6px 0 2px; }}
.card .val.pos {{ color:{LIME}; text-shadow:0 0 18px rgba(184,255,46,.22); }}
.card .val.neg {{ color:{RED}; }}
.card .share {{ font-family:{MONO}; font-size:11px; color:{MUTE}; }}
.verdict-box {{ border:1px solid {AMBER}; border-left:4px solid {AMBER}; background:rgba(255,176,32,.06); border-radius:6px; padding:14px 18px; color:{INK}; font-size:14.5px; line-height:1.55; margin:.6rem 0; }}
.verdict-box b {{ color:{AMBER}; font-family:{MONO}; font-weight:600; letter-spacing:.4px; }}
.kpi {{ background:{PANEL}; border:1px solid {HAIR}; border-radius:6px; padding:16px 20px; }}
.kpi .num {{ font-family:'Source Code Pro',monospace; font-weight:600; font-size:38px; color:{LIME}; text-shadow:0 0 22px rgba(184,255,46,.25); letter-spacing:-1px; }}
div[data-testid="stTabs"] button[data-baseweb="tab"] {{ font-family:{MONO}; font-size:12px; letter-spacing:.6px; text-transform:uppercase; color:{MUTE}; }}
div[data-testid="stTabs"] button[aria-selected="true"] {{ color:{LIME}; }}
div[data-baseweb="tab-highlight"] {{ background-color:{LIME} !important; height:2px; box-shadow:0 0 10px {LIME}; }}
div[data-baseweb="tab-border"] {{ background-color:{HAIR} !important; }}
div[data-testid="stDataFrame"] {{ border:1px solid {HAIR}; border-radius:6px; }}
div[data-testid="stAlert"] {{ border-radius:6px; }}
@media (max-width: 800px) {{ .tiles {{ grid-template-columns:1fr; }} .tile {{ border-right:none; border-bottom:1px solid {HAIR}; }} .cards {{ grid-template-columns:1fr 1fr; }} .hero-title {{ font-size:32px; }} }}
</style>
""", unsafe_allow_html=True)


def style(fig, h=340, legend_top=True):
    """Dark, editorial chart styling shared by every figure."""
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=MONO, color=MUTE, size=12), margin=dict(t=30, b=10, l=10, r=10),
        xaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR_STRONG, linecolor=HAIR, tickfont=dict(color=MUTE)),
        yaxis=dict(gridcolor=HAIR, zerolinecolor=HAIR_STRONG, linecolor=HAIR, tickfont=dict(color=MUTE)),
        legend=dict(orientation="h", y=1.13 if legend_top else -0.2, font=dict(color=MUTE)),
        hoverlabel=dict(bgcolor=PANEL, font=dict(family=MONO, color=INK)))
    return fig


def money(v):
    return f"-${abs(v):.3f}" if v < 0 else f"+${v:.3f}"


# ------------------------------------------------------------------ hero (real numbers only)
ate = R["ate"]
mv, ms = ate["Mens E-Mail|visit"], ate["Mens E-Mail|spend"]
st.markdown(f"""
<div class="eyebrow"><span class="dot"></span><span>Randomised e-mail test</span><span>//</span><span>N = {R['n']:,} customers</span><span>//</span><span>3 arms, one-third each</span><span>//</span><span style="color:{LIME}">Stand-in for a rider-incentive experiment</span></div>
<div class="hero-title">Rider Incentive Uplift Engine</div>
<div class="verdict">Average effect: real. <span>Targeting: unproven.</span></div>
<div class="tiles">
<div class="tile"><div class="lab"><span>Extra visit rate, men's e-mail</span><b>ATE</b></div>
<div class="num lime">+{mv['effect']*100:.1f} pts</div>
<div class="sub">95% CI [+{mv['lo']*100:.1f}, +{mv['hi']*100:.1f}] pts vs no e-mail</div></div>
<div class="tile"><div class="lab"><span>Extra spend per customer</span><b>ATE</b></div>
<div class="num lime">+${ms['effect']:.2f}</div>
<div class="sub">95% CI [+${ms['lo']:.2f}, +${ms['hi']:.2f}] over two weeks</div></div>
<div class="tile"><div class="lab"><span>Customers react differently</span><b class="amb">Heterogeneity</b></div>
<div class="num amber">p &lt; 0.0001</div>
<div class="sub">True for visits. For spend it can't be detected: only 0.9% of customers buy.</div></div>
</div>
""", unsafe_allow_html=True)

t1, t2, t3, t4, t5 = st.tabs(["The experiment", "Who reacts", "Is targeting worth it?",
                              "How big a test?", "Limits"])

# ------------------------------------------------------------------ tab 1
with t1:
    st.markdown('<div class="panel-title">01 // three randomised arms</div>', unsafe_allow_html=True)
    arms = pd.DataFrame(R["arms"]).rename(columns={"arm": "Arm", "n": "Customers", "visit": "Visit rate",
                                                   "conversion": "Purchase rate", "spend": "Spend / customer"})
    st.dataframe(arms[["Arm", "Customers", "Visit rate", "Purchase rate", "Spend / customer"]]
                 .style.format({"Visit rate": "{:.1%}", "Purchase rate": "{:.2%}", "Spend / customer": "${:.2f}"}),
                 hide_index=True, width="stretch")
    st.markdown('<div class="panel-title">02 // average effect versus no e-mail, 95% confidence interval</div>',
                unsafe_allow_html=True)
    rows = []
    for k, v in R["ate"].items():
        arm, metric = k.split("|")
        f = (lambda x: f"{x*100:+.2f} pts") if metric != "spend" else (lambda x: f"${x:+.2f}")
        rows.append({"Arm": arm, "Outcome": metric, "Effect": f(v["effect"]),
                     "95% CI": f"{f(v['lo'])} to {f(v['hi'])}", "p-value": f"{v['p']:.4f}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    c = R["checks"]
    a, b = st.columns(2)
    a.markdown(f'<div class="kpi"><div class="eyebrow">Sample-ratio check (p)</div><div class="num">{c["sample_ratio_p"]:.2f}</div></div>', unsafe_allow_html=True)
    b.markdown(f'<div class="kpi"><div class="eyebrow">Smallest covariate-balance p</div><div class="num">{c["min_balance_p"]:.2f}</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="verdict-box"><b>READ-OUT</b> &nbsp; The experiment passes both integrity checks, so the average '
                "effects can be read as causal. The men's e-mail beats the women's e-mail on every outcome.</div>",
                unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 2
with t2:
    st.markdown('<div class="panel-title">01 // do customers really react differently?</div>', unsafe_allow_html=True)
    het = R["heterogeneity"]
    hr = [{"Arm": k.split("|")[0], "Outcome": k.split("|")[1], "Test statistic": round(v["chi2"], 1),
           "p-value": "< 0.0001" if v["p"] < 1e-4 else f"{v['p']:.3f}"} for k, v in het.items()]
    st.dataframe(pd.DataFrame(hr), hide_index=True, width="stretch")
    st.markdown("**Visits: yes, decisively.** **Spend: not detectable at this sample size** "
                "(only 0.9% of customers buy anything in the two-week window).")
    st.markdown('<div class="panel-title">02 // cohort calibration: predicted vs actual visit uplift</div>',
                unsafe_allow_html=True)
    q = R["visit_quintiles"]
    fig = go.Figure()
    fig.add_bar(x=[f"Q{r['quintile']}" for r in q], y=[r["predicted"] * 100 for r in q],
                name="Model's predicted uplift", marker_color=HAIR_STRONG)
    fig.add_bar(x=[f"Q{r['quintile']}" for r in q], y=[r["actual"] * 100 for r in q],
                name="Actual uplift (95% CI)", marker_color=LIME,
                error_y=dict(type="data", symmetric=False, color=AMBER, thickness=1.6, width=4,
                             array=[(r["hi"] - r["actual"]) * 100 for r in q],
                             arrayminus=[(r["actual"] - r["lo"]) * 100 for r in q]))
    fig.update_layout(barmode="group", yaxis_title="Extra visit rate, points",
                      xaxis_title="Customers grouped by predicted uplift (out of fold)")
    st.plotly_chart(style(fig, 360), width="stretch", config={"displayModeBar": False})
    st.caption("The model separates high from low reactors (about 3.8 to 8.5 points from Q2 to Q5), "
               "but it mis-ranks the lowest group: Q1 is predicted lowest and comes out higher. Shown as is.")
    st.markdown('<div class="panel-title">03 // who reacts: segment view</div>', unsafe_allow_html=True)
    grp = st.selectbox("Segment", ["newbie", "channel", "zip_code", "history_segment", "recency_band"],
                       label_visibility="collapsed")
    sg = pd.DataFrame(R["segments"][grp])
    fig2 = go.Figure(go.Scatter(x=sg["visit_uplift"] * 100, y=sg["segment"], mode="markers",
                                marker=dict(color=LIME, size=10),
                                error_x=dict(type="data", symmetric=False, color=AMBER, thickness=1.6, width=4,
                                             array=(sg["visit_hi"] - sg["visit_uplift"]) * 100,
                                             arrayminus=(sg["visit_uplift"] - sg["visit_lo"]) * 100)))
    fig2.update_layout(xaxis_title="Extra visit rate from any e-mail, points (95% CI)")
    st.plotly_chart(style(fig2, 300), width="stretch", config={"displayModeBar": False})

# ------------------------------------------------------------------ tab 3
with t3:
    st.markdown('<div class="panel-title">01 // set the economics (assumptions, not data)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    margin = c1.select_slider("Contribution margin on spend", options=[0.3, 0.4, 0.5, 0.6, 0.7], value=A["margin"])
    cost = c2.slider("Cost per offer", 0.0, 1.0, A["cost_per_offer"], 0.05)
    cells = pd.DataFrame(R["sensitivity"][str(margin)])
    row = cells.iloc[(cells["cost"] - cost).abs().argmin()]
    items = [("E-mail everyone (men's)", row["all_mens_value"], 1.0),
             ("Uplift policy (primary)", row["uplift_value"], row["uplift_treated"]),
             ("Uplift policy (T-learner, spend)", row["t_spend_value"], row["t_spend_treated"]),
             ("Visit-lens (exploratory)", row["visit_value"], row["visit_treated"])]
    best = max(range(4), key=lambda i: items[i][1])
    html = '<div class="cards">'
    for i, (name, val, share) in enumerate(items):
        html += (f'<div class="card{" best" if i == best else ""}"><div class="name">{name}</div>'
                 f'<div class="val {"pos" if val >= 0 else "neg"}">{money(val)}</div>'
                 f'<div class="share">{share:.0%} contacted</div></div>')
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)
    st.caption("Extra margin per customer in the base, versus sending nothing. The highlighted card is the highest "
               "point estimate, not a proven winner.")
    fig3 = go.Figure()
    for col, name, colr, dash in [("all_mens_value", "E-mail everyone (men's)", INK, "solid"),
                                  ("uplift_value", "Uplift policy (primary)", AMBER, "solid"),
                                  ("t_spend_value", "Uplift, T-learner spend", LIME, "dash"),
                                  ("visit_value", "Visit-lens (exploratory)", "#8B93A8", "dot")]:
        fig3.add_scatter(x=cells["cost"], y=cells[col], name=name, line=dict(color=colr, dash=dash, width=2.2))
    fig3.add_vline(x=cost, line_color=LIME, line_dash="dot", opacity=.6)
    fig3.add_hline(y=0, line_color=HAIR_STRONG)
    fig3.update_layout(xaxis_title="Cost per offer", yaxis_title="Extra margin per customer")
    st.plotly_chart(style(fig3, 340), width="stretch", config={"displayModeBar": False})
    be = cells.loc[cells["all_mens_value"] > 0, "cost"].max()
    st.markdown(f"At a {margin:.0%} margin, e-mailing everyone with the men's version stays profitable up to an "
                f"offer cost of about **${be:.2f}**.")
    st.markdown('<div class="panel-title">02 // base case with 95% bootstrap intervals</div>', unsafe_allow_html=True)
    pol = pd.DataFrame(R["policies"])
    pol = pol[pol["policy"] != "Do nothing"].sort_values("value_per_customer")
    fig4 = go.Figure(go.Scatter(x=pol["value_per_customer"], y=pol["policy"], mode="markers",
                                marker=dict(color=[AMBER if "primary" in p else LIME for p in pol["policy"]], size=10),
                                error_x=dict(type="data", symmetric=False, color=HAIR_STRONG, thickness=1.8, width=4,
                                             array=pol["hi"] - pol["value_per_customer"],
                                             arrayminus=pol["value_per_customer"] - pol["lo"])))
    fig4.add_vline(x=0, line_color=HAIR_STRONG)
    fig4.update_layout(xaxis_title=f"Extra margin per customer (margin {A['margin']:.0%}, cost {A['cost_per_offer']:.2f})")
    st.plotly_chart(style(fig4, 380), width="stretch", config={"displayModeBar": False})
    st.markdown('<div class="verdict-box"><b>VERDICT</b> &nbsp; The intervals overlap. On this data no targeting rule is '
                "proven better than e-mailing everyone. The honest recommendation is to send the men's version broadly, "
                "and to run a larger test before paying for personalisation.</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ tab 4
with t4:
    st.markdown('<div class="panel-title">01 // how big a test do you need to see a visit lift?</div>',
                unsafe_allow_html=True)
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize
    base = st.slider("Baseline visit rate", 0.02, 0.40, float(round(R["power_visit"]["baseline_rate"], 3)), 0.005)
    lift = st.slider("Lift you want to detect (absolute, points)", 0.5, 10.0, 2.0, 0.5) / 100
    pw = st.select_slider("Power", options=[0.7, 0.8, 0.9], value=0.8)
    es = proportion_effectsize(base + lift, base)
    n = int(np.ceil(NormalIndPower().solve_power(es, power=pw, alpha=0.05)))
    st.markdown(f'<div class="kpi"><div class="eyebrow">Customers needed per arm</div><div class="num">{n:,}</div></div>',
                unsafe_allow_html=True)
    st.caption("Two-sided test at 5% significance, normal approximation. Detecting a difference in how well two "
               "targeting rules perform needs far more data than detecting one average lift.")

# ------------------------------------------------------------------ tab 5
with t5:
    st.markdown('<div class="panel-title">01 // what this does and does not show</div>', unsafe_allow_html=True)
    st.markdown("""
- **Stand-in data.** The data is a retail e-mail test, not rider data. The offer, activation and cost framing is an analogy for rider incentives.
- **Assumptions.** Margin and cost per offer are assumptions, not measurements. Change them in the decision tab.
- **Noisy spend.** About 0.9% of customers buy in the window, so dollar-level targeting cannot be confirmed here.
- **Pre-declared vs exploratory.** The primary model was fixed before any results were seen. It did not beat random on spend. The visit-lens policy and the heterogeneity test were added after the first results and are labelled exploratory.
- **Many comparisons.** Several policies and models were compared. Differences between them are within noise.
- **Data licence.** The source file has no stated licence, so it is not redistributed. This app ships aggregated results only.
- **Method notes.** Out-of-fold predictions (5-fold, 3 repeats). Policy values use inverse-propensity weighting on the randomised assignment. Intervals are bootstrap (300 resamples).
""")
