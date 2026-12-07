"""Rider Incentive Uplift Engine: who should get which offer, and is it worth paying for?

Data: Kevin Hillstrom's MineThatData e-mail test (64,000 customers, randomised into
Men's e-mail / Women's e-mail / No e-mail). Stand-in for an incentive experiment:
treatment = an offer, outcome = visit / conversion / spend.

PRE-DECLARED (written before any result was looked at):
  * Primary model  : T-learner, conversion probability x average order value ("hurdle").
  * Comparators    : T-learner on spend directly, S-learner, "response model" (who buys
                     when e-mailed), and a "biggest spenders" rule.
  * Primary metric : policy value by inverse-propensity weighting on out-of-fold scores.
  * Assumptions    : contribution margin and cost per offer are ASSUMPTIONS, varied openly.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "hillstrom.csv"
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

ARMS = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}
ARM_NAMES = {v: k for k, v in ARMS.items()}
N_REPEATS, N_FOLDS, N_BOOT = 3, 5, 300
MARGIN, COST = 0.5, 0.30            # base case, assumptions
COST_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
MARGIN_GRID = [0.3, 0.4, 0.5, 0.6, 0.7]
FRAC_GRID = np.linspace(0, 1, 101)


# ----------------------------------------------------------------------------- data
def load():
    d = pd.read_csv(DATA)
    d["zip_code"] = d["zip_code"].replace({"Surburban": "Suburban"})   # source typo
    d["arm"] = d["segment"].map(ARMS)
    X = d[["recency", "history", "mens", "womens", "newbie"]].copy()
    X = pd.concat([X, pd.get_dummies(d["zip_code"], prefix="zip").astype(int),
                   pd.get_dummies(d["channel"], prefix="ch").astype(int)], axis=1)
    return d, X


def clf(seed):
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150,
                                          min_samples_leaf=200, l2_regularization=1.0,
                                          random_state=seed)


def reg(seed):
    return HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=150,
                                         min_samples_leaf=200, l2_regularization=1.0,
                                         random_state=seed)


# ------------------------------------------------------------------- cross-fit models
def crossfit(d, X):
    """Out-of-fold predictions. Every row is scored by models that never saw it."""
    n = len(d)
    arm = d["arm"].to_numpy()
    spend, visit, conv = d["spend"].to_numpy(), d["visit"].to_numpy(), d["conversion"].to_numpy()
    out = {k: np.zeros((n, 3)) for k in ["t_spend", "t_visit", "hurdle", "s_spend", "s_visit"]}
    resp = np.zeros(n)         # response model: trained on e-mailed rows, predicts spend
    for rep in range(N_REPEATS):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=rep)
        strat = arm * 2 + conv
        for tr, te in skf.split(X, strat):
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            for a in range(3):
                m = tr[arm[tr] == a]
                out["t_spend"][te, a] += reg(rep).fit(X.iloc[m], spend[m]).predict(Xte)
                out["t_visit"][te, a] += clf(rep).fit(X.iloc[m], visit[m]).predict_proba(Xte)[:, 1]
                p_conv = clf(rep).fit(X.iloc[m], conv[m]).predict_proba(Xte)[:, 1]
                buyers = m[conv[m] == 1]
                aov = spend[buyers].mean()                       # avg order value in this arm
                out["hurdle"][te, a] += p_conv * aov
            for tgt, y, mk in [("s_spend", spend, reg), ("s_visit", visit, clf)]:
                Z = Xtr.copy()
                for a in (1, 2):
                    Z[f"arm{a}"] = (arm[tr] == a).astype(int)
                mdl = mk(rep).fit(Z, y[tr])
                for a in range(3):
                    Zt = Xte.copy()
                    for b in (1, 2):
                        Zt[f"arm{b}"] = int(a == b)
                    out[tgt][te, a] += (mdl.predict(Zt) if mk is reg
                                        else mdl.predict_proba(Zt)[:, 1])
            tre = tr[arm[tr] > 0]
            resp[te] += reg(rep).fit(X.iloc[tre], spend[tre]).predict(Xte)
    for k in out:
        out[k] /= N_REPEATS
    resp /= N_REPEATS
    return out, resp


# ---------------------------------------------------------------------- evaluation
def uplift_curve(score, treated, y, fracs=FRAC_GRID):
    """Incremental outcome per customer in the WHOLE base if the top-f by score are treated.
    U(k) = (mean_y_treated - mean_y_control among top k) * k / N."""
    order = np.argsort(-score, kind="stable")
    t, yy = treated[order].astype(float), y[order].astype(float)
    ct, cc = np.cumsum(t), np.cumsum(1 - t)
    syt, syc = np.cumsum(yy * t), np.cumsum(yy * (1 - t))
    n = len(y)
    res = []
    for f in fracs:
        k = int(np.ceil(f * n))
        if k == 0:
            res.append(0.0)
            continue
        nt, nc = max(ct[k - 1], 1), max(cc[k - 1], 1)
        res.append((syt[k - 1] / nt - syc[k - 1] / nc) * k / n)
    return np.array(res)


def auuc(curve, ate):
    """Area between the curve and the random-targeting diagonal (ate * f), per customer."""
    return float(np.trapezoid(curve - ate * FRAC_GRID, FRAC_GRID))


def act_from(u1, u2, m, c):
    v1, v2 = m * u1 - c, m * u2 - c
    return np.where(np.maximum(v1, v2) > 0, 1 + (v2 > v1), 0)


def ipw_value(arm, spend, act, m, c, share):
    """Policy value per customer by inverse-propensity weighting (valid: arms randomised)."""
    y = m * spend - c * (arm > 0)
    return float(np.mean((arm == act) * y / share[arm]))


def baseline_value(arm, spend, m, c):
    y = m * spend - c * (arm > 0)
    return float(y[arm == 0].mean())


def seg_table(d, col, bins=None):
    s = d[col] if bins is None else pd.cut(d[col], bins=bins, right=True)
    rows = []
    for lvl, g in d.groupby(s, observed=True):
        c0, t1 = g[g.arm == 0], g[g.arm > 0]
        if len(c0) < 50 or len(t1) < 50:
            continue
        row = {"segment": str(lvl), "n": int(len(g))}
        for name, col_ in [("visit", "visit"), ("spend", "spend")]:
            diff = t1[col_].mean() - c0[col_].mean()
            se = np.sqrt(t1[col_].var(ddof=1) / len(t1) + c0[col_].var(ddof=1) / len(c0))
            row[f"{name}_uplift"] = float(diff)
            row[f"{name}_lo"] = float(diff - 1.96 * se)
            row[f"{name}_hi"] = float(diff + 1.96 * se)
        rows.append(row)
    return rows


# ------------------------------------------------------------------------------ main
def main():
    d, X = load()
    n = len(d)
    arm = d["arm"].to_numpy()
    spend = d["spend"].to_numpy()
    visit = d["visit"].to_numpy()
    share = np.array([(arm == a).mean() for a in range(3)])
    res = {"n": n, "assumptions": {"margin": MARGIN, "cost_per_offer": COST,
                                    "note": "margin and cost are assumptions, not data"}}

    # ---- 1. the experiment itself
    arms = []
    for a in range(3):
        g = d[d.arm == a]
        arms.append({"arm": ARM_NAMES[a], "n": int(len(g)), "visit": float(g.visit.mean()),
                     "conversion": float(g.conversion.mean()), "spend": float(g.spend.mean()),
                     "share_buyers": float((g.spend > 0).mean())})
    res["arms"] = arms
    ate = {}
    for a in (1, 2):
        t, c0 = d[d.arm == a], d[d.arm == 0]
        for col in ["visit", "conversion", "spend"]:
            diff = t[col].mean() - c0[col].mean()
            se = np.sqrt(t[col].var(ddof=1) / len(t) + c0[col].var(ddof=1) / len(c0))
            p = 2 * (1 - stats.norm.cdf(abs(diff / se)))
            ate[f"{ARM_NAMES[a]}|{col}"] = {"effect": float(diff), "lo": float(diff - 1.96 * se),
                                            "hi": float(diff + 1.96 * se), "p": float(p)}
    res["ate"] = ate

    # ---- 2. is the experiment trustworthy? (sample-ratio and covariate balance)
    counts = d.arm.value_counts().sort_index().to_numpy()
    srm_p = float(stats.chisquare(counts).pvalue)
    bal = {}
    for col in ["zip_code", "channel", "newbie", "history_segment", "recency", "mens", "womens"]:
        bal[col] = float(stats.chi2_contingency(pd.crosstab(d[col], d.arm))[1])
    res["checks"] = {"sample_ratio_p": srm_p, "balance_p": bal,
                     "min_balance_p": float(min(bal.values()))}

    # ---- 3. out-of-fold predictions
    print("cross-fitting ...", flush=True)
    oof, resp = crossfit(d, X)
    up = {k: (oof[k][:, 1] - oof[k][:, 0], oof[k][:, 2] - oof[k][:, 0]) for k in oof}

    # ---- 4. ranking quality: uplift curves on spend and visit, any e-mail vs none
    treated = arm > 0
    ate_spend = spend[treated].mean() - spend[~treated].mean()
    ate_visit = visit[treated].mean() - visit[~treated].mean()
    rank_scores = {
        "T-learner, conversion x order value (primary)": np.maximum(*up["hurdle"]),
        "T-learner, spend": np.maximum(*up["t_spend"]),
        "S-learner, spend": np.maximum(*up["s_spend"]),
        "Response model (who buys when e-mailed)": resp,
        "Biggest spenders rule": d["history"].to_numpy(),
    }
    vis_scores = {
        "T-learner, visit": np.maximum(*up["t_visit"]),
        "S-learner, visit": np.maximum(*up["s_visit"]),
        "Response-style (past spend)": d["history"].to_numpy(),
    }
    rng = np.random.default_rng(7)
    boots = [rng.integers(0, n, n) for _ in range(N_BOOT)]
    rank = {}
    curves = {"spend": {}, "visit": {}}
    for tgt, sc, y, a0 in [("spend", rank_scores, spend, ate_spend),
                           ("visit", vis_scores, visit, ate_visit)]:
        rank[tgt] = {}
        for name, s in sc.items():
            cur = uplift_curve(s, treated, y)
            curves[tgt][name] = cur
            pt = auuc(cur, a0)
            bs = []
            for b in boots[:150]:
                tb, yb = treated[b], y[b]
                a0b = yb[tb].mean() - yb[~tb].mean()
                bs.append(auuc(uplift_curve(s[b], tb, yb), a0b))
            rank[tgt][name] = {"auuc": pt, "lo": float(np.percentile(bs, 2.5)),
                               "hi": float(np.percentile(bs, 97.5))}
        print(tgt, {k: round(v["auuc"], 4) for k, v in rank[tgt].items()}, flush=True)
    res["ranking"] = rank
    res["curves"] = {"fractions": FRAC_GRID.tolist(),
                     "spend": {k: v.tolist() for k, v in curves["spend"].items()},
                     "visit": {k: v.tolist() for k, v in curves["visit"].items()},
                     "ate_spend": float(ate_spend), "ate_visit": float(ate_visit)}

    # ---- 5. decisions: policies at the assumed margin and cost, with bootstrap intervals
    primary = up["hurdle"]
    # EXPLORATORY, added AFTER the first results were seen (disclosed in the README):
    # value a visit at the experiment's own implied spend per extra visit.
    vv = ate_spend / ate_visit
    res["implied_spend_per_extra_visit"] = float(vv)
    pol = {
        "Do nothing": np.zeros(n, int),
        "E-mail everyone (men's)": np.full(n, 1),
        "E-mail everyone (women's)": np.full(n, 2),
        "Biggest spenders (top 50%), men's": np.where(d.history >= d.history.median(), 1, 0),
        "Response model (top 50%), men's": np.where(resp >= np.median(resp), 1, 0),
        "Uplift policy, T-learner hurdle (primary)": act_from(*primary, MARGIN, COST),
        "Uplift policy, T-learner spend": act_from(*up["t_spend"], MARGIN, COST),
        "Uplift policy, S-learner spend": act_from(*up["s_spend"], MARGIN, COST),
        "Visit-lens uplift policy (exploratory)": act_from(up["t_visit"][0] * vv, up["t_visit"][1] * vv, MARGIN, COST),
    }
    base = baseline_value(arm, spend, MARGIN, COST)
    all_mens = np.full(n, 1)
    table = []
    for name, act in pol.items():
        v = ipw_value(arm, spend, act, MARGIN, COST, share) - base
        bs, bd = [], []
        for b in boots:
            sh = np.array([(arm[b] == a).mean() for a in range(3)])
            vb = ipw_value(arm[b], spend[b], act[b], MARGIN, COST, sh)
            bs.append(vb - baseline_value(arm[b], spend[b], MARGIN, COST))
            bd.append(vb - ipw_value(arm[b], spend[b], all_mens[b], MARGIN, COST, sh))
        table.append({"policy": name, "value_per_customer": v,
                      "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)),
                      "vs_all_mens_lo": float(np.percentile(bd, 2.5)),
                      "vs_all_mens_hi": float(np.percentile(bd, 97.5)),
                      "treated_share": float((act > 0).mean()),
                      "mens_share": float((act == 1).mean()), "womens_share": float((act == 2).mean())})
    res["policies"] = table
    res["baseline_no_email_value"] = base

    # ---- 6. budget curve: treat the top f by score, best arm for each
    bud = {}
    for name, s_pair in [("Uplift (primary)", primary), ("Uplift, T-spend", up["t_spend"])]:
        score = np.maximum(*s_pair)
        best = 1 + (s_pair[1] > s_pair[0])
        order = np.argsort(-score, kind="stable")
        vals = []
        for f in FRAC_GRID:
            act = np.zeros(n, int)
            k = int(np.ceil(f * n))
            act[order[:k]] = best[order[:k]]
            vals.append(ipw_value(arm, spend, act, MARGIN, COST, share) - base)
        bud[name] = vals
    for name, score in [("Biggest spenders", d["history"].to_numpy()), ("Response model", resp)]:
        order = np.argsort(-score, kind="stable")
        vals = []
        for f in FRAC_GRID:
            act = np.zeros(n, int)
            act[order[: int(np.ceil(f * n))]] = 1
            vals.append(ipw_value(arm, spend, act, MARGIN, COST, share) - base)
        bud[name] = vals
    res["budget_curve"] = {"fractions": FRAC_GRID.tolist(), "values": bud}

    # ---- 7. cost / margin sensitivity grid (this is what the live app reads)
    grid = {}
    for m in MARGIN_GRID:
        b0 = baseline_value(arm, spend, m, 0.0)
        cells = []
        for c in COST_GRID:
            row = {"cost": float(c)}
            vis_pair = (up["t_visit"][0] * vv, up["t_visit"][1] * vv)
            for key, pair in [("uplift", primary), ("t_spend", up["t_spend"]), ("visit", vis_pair)]:
                act = act_from(*pair, m, c)
                row[f"{key}_value"] = ipw_value(arm, spend, act, m, c, share) - baseline_value(arm, spend, m, c)
                row[f"{key}_treated"] = float((act > 0).mean())
            for nm, a_ in [("mens", 1), ("womens", 2)]:
                act = np.full(n, a_)
                row[f"all_{nm}_value"] = ipw_value(arm, spend, act, m, c, share) - baseline_value(arm, spend, m, c)
            cells.append(row)
        grid[str(m)] = cells
    res["sensitivity"] = grid

    # ---- 8. who responds: segment-level uplift with intervals
    d["recency_band"] = pd.cut(d.recency, [0, 3, 6, 9, 12], right=True)
    res["segments"] = {
        "newbie": seg_table(d, "newbie"),
        "channel": seg_table(d, "channel"),
        "zip_code": seg_table(d, "zip_code"),
        "history_segment": seg_table(d, "history_segment"),
        "recency_band": seg_table(d, "recency_band"),
    }

    # ---- 9. how big a test would confirm this? (power, two-proportion, 80% / 5%)
    from statsmodels.stats.power import NormalIndPower
    from statsmodels.stats.proportion import proportion_effectsize
    p0 = float(arms[0]["visit"])
    pw = []
    for lift in [0.01, 0.02, 0.03, 0.05, 0.08]:
        es = proportion_effectsize(p0 + lift, p0)
        pw.append({"absolute_lift": lift,
                   "n_per_arm": int(np.ceil(NormalIndPower().solve_power(es, power=0.8, alpha=0.05)))})
    res["power_visit"] = {"baseline_rate": p0, "rows": pw}

    # ---- 10. spend-uplift noise check: permutation of the arm label (does the model beat luck?)
    rng2 = np.random.default_rng(11)
    perm_auuc = []
    score = np.maximum(*primary)
    for _ in range(200):
        tp = rng2.permutation(treated)
        a0p = spend[tp].mean() - spend[~tp].mean()
        perm_auuc.append(auuc(uplift_curve(score, tp, spend), a0p))
    obs = rank["spend"]["T-learner, conversion x order value (primary)"]["auuc"]
    res["permutation_test"] = {"observed_auuc": obs,
                               "null_mean": float(np.mean(perm_auuc)),
                               "null_95th": float(np.percentile(perm_auuc, 95)),
                               "p_value": float((np.array(perm_auuc) >= obs).mean())}

    # ---- 11. ADDED AFTER THE FIRST RESULTS (disclosed): do customers really react differently?
    import statsmodels.api as sm
    Xh = X.drop(columns=["zip_Rural", "ch_Phone"])        # drop one dummy per group: full rank
    Xs = ((Xh - Xh.mean()) / Xh.std()).to_numpy()
    het = {}
    for tgt, y, fam in [("visit", visit, sm.families.Binomial()),
                        ("spend", spend, sm.families.Gaussian())]:
        for a in (1, 2):
            keep = arm != (2 if a == 1 else 1)
            t = (arm[keep] == a).astype(float)
            Z = Xs[keep]
            b0 = np.column_stack([np.ones(keep.sum()), t, Z])
            b1 = np.column_stack([b0, Z * t[:, None]])
            f0 = sm.GLM(y[keep], b0, family=fam).fit()
            f1 = sm.GLM(y[keep], b1, family=fam).fit()
            lr, df = 2 * (f1.llf - f0.llf), Z.shape[1]
            het[f"{ARM_NAMES[a]}|{tgt}"] = {"chi2": float(lr), "df": int(df),
                                            "p": float(1 - stats.chi2.cdf(lr, df))}
    res["heterogeneity"] = het

    # visit model validation: group customers by PREDICTED any-email visit uplift (out of fold),
    # then measure the ACTUAL uplift in each group from the randomised test.
    vq = (up["t_visit"][0] + up["t_visit"][1]) / 2
    qg = pd.qcut(vq, 5, labels=False, duplicates="drop")
    rows = []
    for k in range(int(qg.max()) + 1):
        g = qg == k
        t1, c0 = visit[g & treated], visit[g & ~treated]
        diff = t1.mean() - c0.mean()
        se = np.sqrt(t1.var(ddof=1) / len(t1) + c0.var(ddof=1) / len(c0))
        rows.append({"quintile": k + 1, "n": int(g.sum()), "predicted": float(vq[g].mean()),
                     "actual": float(diff), "lo": float(diff - 1.96 * se),
                     "hi": float(diff + 1.96 * se)})
    res["visit_quintiles"] = rows

    # ---- save aggregated results only: no row-level data leaves this script
    (OUT / "results.json").write_text(json.dumps(res, indent=1))
    print("saved results/results.json")


if __name__ == "__main__":
    main()
