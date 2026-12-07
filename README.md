# Rider Incentive Uplift Engine

**Who should get an offer, and is paying for targeting worth it?**

**Live app: <https://rider-incentive-uplift.streamlit.app/>**

An uplift analysis of a real randomised e-mail test (64,000 customers, three arms), used as a stand-in for a rider-incentive experiment: the offer is the treatment, and visits, purchases and spend are the outcomes. It covers experiment integrity checks, average effects, a formal test for whether customers react differently, uplift models, budget-aware targeting policies evaluated by inverse-propensity weighting, and a live explorer app.

**The short answer:** the average effect is large and causal. Customers genuinely differ in how they react, and a model can rank them. But on this data, **no targeting rule is proven better than e-mailing everyone**, and the README shows exactly why and how big a test would settle it.

## Headline results

| | Men's e-mail | Women's e-mail |
|---|---|---|
| Extra visit rate vs no e-mail | **+7.66 pts** (95% CI +7.00 to +8.32) | +4.52 pts (+3.89 to +5.16) |
| Extra spend per customer | **+$0.77** ($0.49 to $1.05) | +$0.42 ($0.17 to $0.68) |

- **The experiment is clean.** Sample-ratio check p = 0.90; smallest covariate-balance p = 0.36. Effects can be read as causal.
- **Customers differ in how they react to visits, decisively.** Interaction test p < 0.0001 for both e-mails. For spend it is not detectable: p = 0.40 (men's) and p = 0.055 (women's), because only 0.9% of customers buy in the two-week window.
- **The visit model finds real signal but is imperfect.** Out of fold, customers grouped by predicted uplift show actual uplift rising from 3.8 points (Q2) to 8.5 points (Q5). The lowest-predicted group (Q1) comes out higher than predicted (5.6 points). The chart shows it as is.

![Predicted vs actual visit uplift](results/fig_visit_quintiles.png)

- **Targeting vs e-mailing everyone.** At an assumed 50% margin and 0.30 cost per offer, every policy's 95% bootstrap interval overlaps with "e-mail everyone (men's)". The pre-declared primary model's ranking on spend did not beat random (permutation p = 0.59).

![Policy values](results/fig_policy_forest.png)

- **When does sending to everyone stop paying?** At a 50% margin, e-mailing everyone with the men's version stays profitable up to an offer cost of about 0.35 per customer. The break-even moves with margin (0.20 at 30%, 0.50 at 70%).

![Cost sensitivity](results/fig_cost_sensitivity.png)

- **How big a test would settle a visit lift?** From a 10.6% baseline: 4,023 customers per arm to detect a 2-point lift, 1,851 for 3 points, 15,504 for 1 point (80% power, 5% significance). Detecting a *difference between two targeting rules* needs much more.

## What was done

1. **Integrity checks** on the experiment (sample ratio, covariate balance).
2. **Average treatment effects** per arm with confidence intervals.
3. **Out-of-fold uplift models** (5-fold, 3 repeats): T-learner on spend, T-learner as conversion probability x average order value, S-learner, plus two realistic baselines (a "response model" that predicts who buys when e-mailed, and a "biggest spenders" rule).
4. **Ranking quality** by uplift curves and area-under-uplift with bootstrap intervals, and a permutation test against luck.
5. **Decisions**: policies priced at an assumed margin and offer cost, evaluated by **inverse-propensity weighting** on the randomised assignment (valid because assignment was random), with bootstrap intervals and a comparison against "e-mail everyone".
6. **Heterogeneity test**: does the effect vary across customers at all? (likelihood-ratio test on treatment x covariate interactions).
7. **Live app** with sliders for margin and offer cost, segment views, and a sample-size calculator.

## What was declared in advance, and what was not

Written into the top of `src/run_analysis.py` before any result was seen: the primary model (T-learner, conversion x order value), the comparators, and the primary metric (policy value by inverse-propensity weighting).

That primary model did not beat random on spend. Afterwards, two things were **added after the first results and are labelled exploratory**: the formal heterogeneity test, and a "visit-lens" policy that values a visit at the experiment's own implied spend per extra visit (about $9.80). Several policies and models were compared, so differences between them should be read as within noise.

## Limits

- **Stand-in data.** Retail e-mail, not rider data. The rider framing is an analogy, not a claim.
- **Assumptions.** Margin and offer cost are assumptions you can change in the app, not measurements.
- **Noisy dollar outcome.** About 0.9% of customers buy in the window.
- **One two-week window**, one snapshot, no long-run effects.
- **Selection among comparators.** One uplift variant (T-learner, spend) has an interval above zero at the base case; it is one of several compared and its advantage over e-mailing everyone is not significant.

## Data and licence

Data: the MineThatData E-Mail Analytics and Data Mining Challenge dataset (Kevin Hillstrom, 2008), published on his blog for analysis. It states no licence, so **the raw file is not included in this repository**, and the live app ships aggregated results only. To rerun, download the CSV from the challenge post (<https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html>) and save it as `data/hillstrom.csv`.

## Run it

```bash
pip install -r requirements.txt
python src/run_analysis.py      # about 2 minutes, writes results/results.json
python src/make_figures.py      # writes the figures in results/
cp results/results.json app/results.json
streamlit run app/streamlit_app.py
```

## Layout

```
src/run_analysis.py     full pipeline (pre-declaration at the top)
src/make_figures.py     figures from results.json
results/                results.json (aggregated only) and figures
app/                    Streamlit explorer (results.json, requirements)
```
