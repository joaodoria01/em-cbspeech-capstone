# %%
# ---------- Colab setup (does nothing when you run this locally) ----------
# In Google Colab the notebook opens on its own, without the data and code files next to it.
# This cell checks whether we are in Colab; if so, it clones the GitHub repo (full history, so the pre-registration commit can be checked), moves into that folder
# and installs the analysis packages from requirements.txt.
import os, sys, subprocess
try:
    import google.colab          # only exists inside Google Colab
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

GITHUB_REPO = "<USER>/<REPO>"    # e.g. "joaodoria/capstone-cbspeech" -- fill in once the repo is published

if IN_COLAB:
    if "<" in GITHUB_REPO:
        raise RuntimeError("Set GITHUB_REPO = '<USER>/<REPO>' in this cell to the published GitHub repo first.")
    repo_dir = "/content/" + GITHUB_REPO.split("/")[-1]
    if not os.path.isdir(repo_dir):
        subprocess.run(["git", "clone", f"https://github.com/{GITHUB_REPO}.git", repo_dir], check=True)
    os.chdir(repo_dir)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], check=True)
print("Running in Colab:", IN_COLAB, "| working folder:", os.getcwd())

# %% [markdown]
# # Do EM central-bank speeches move their country's stock market? — FinBERT vs Loughran-McDonald event study
# **AI for Finance capstone — Joao Doria (IE University).**
#
# Question: when a central bank in an emerging market (India, Malaysia, Philippines, South Africa, Mexico, Thailand, Chile; plus Turkey and Korea)
# gives a speech that sounds *more positive than its usual speeches*, does that country's stock ETF beat the EM index (EEM) over the next days?
# And can a small, long-only investor trade it after costs?
#
# The design was **pre-registered before any returns were looked at** (`PREREGISTRATION.md`, git commit in `PREREGISTRATION_STAMP.txt`).
#
# How to run (Colab or local):
# 1. `pip install -r requirements.txt`
# 2. Keep `RUN_SCORING = False` to use the cached tone scores in `data/cache/` (fast, ~2 min).
#    Set `RUN_SCORING = True` to re-download the speeches (CBS dataset 686 MB + BIS zips) and re-score with FinBERT (~1 h on CPU, ~5 min on a Colab GPU).

# %%
# ---------- 0. Settings ----------
import os, sys, json, warnings
import numpy as np, pandas as pd
import matplotlib
INLINE = "__file__" not in globals()                 # True inside a notebook: show charts inline
if not INLINE: matplotlib.use("Agg")                 # as a script: just save charts to files
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
warnings.filterwarnings("ignore")
def done():
    plt.show() if INLINE else plt.close()

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
RAW, CACHE = os.path.join(HERE, "data", "raw"), os.path.join(HERE, "data", "cache")
RES, FIG = os.path.join(HERE, "results"), os.path.join(HERE, "figures")
for d in (RES, FIG): os.makedirs(d, exist_ok=True)

RUN_SCORING = False        # True = rebuild speech table and re-score tone (slow). False = use cached parquet files.
RUN_HOLDOUT = True         # the holdout is run once, at the very end, with parameters frozen from the dev window
SEED = 42
ETF = {"IND": "INDA", "MYS": "EWM", "PHL": "EPHE", "ZAF": "EZA", "MEX": "EWW", "THA": "THD", "CHL": "ECH", "TUR": "TUR", "KOR": "EWY"}
CORE7 = ["IND", "MYS", "PHL", "ZAF", "MEX", "THA", "CHL"]
ALL9 = CORE7 + ["TUR", "KOR"]
BENCH = "EEM"
DEV_START, DEV_END = "2009-01-01", "2024-09-30"      # speech dates used for research and tuning
HOLD_START, HOLD_END = "2024-11-01", "2026-09-28"    # untouched holdout (October 2024 = buffer)
DEV_EVAL_END = "2024-10-31"                          # dev portfolio returns stop here (positions from Sept speeches can close)
HOLD_EVAL_END = "2026-10-30"
HORIZONS = [1, 5, 20]
COST_BPS = 10              # cost per side, in basis points (0.10%)
GRID_THETA, GRID_H, GRID_N = [0.0, 0.5, 1.0], [5, 10, 20], [5, 10, 20]
N_DEFAULT = 10             # surprise window used by the event study
BONF_T = stats.norm.ppf(1 - 0.05 / 2 / 6)            # Bonferroni bar for 6 tests = 2.64
print("Bonferroni |t| bar:", round(BONF_T, 2))

# %% [markdown]
# ## 1. Speeches and tone scores
# `tone_scoring.py` (same folder) contains the code that builds the speech table and scores it. FinBERT is a BERT model fine-tuned
# on financial news to label sentences positive / negative / neutral. We feed each speech in chunks of 510 tokens (BERT's limit)
# and average P(positive) − P(negative). LM = Loughran-McDonald finance dictionary: count positive and negative words.

# %%
import tone_scoring as ts
if RUN_SCORING:
    sp = ts.build_speeches(); sp.to_parquet(os.path.join(CACHE, "speeches.parquet"), index=False)
    ts.score_finbert(sp).to_parquet(os.path.join(CACHE, "scores_finbert.parquet"), index=False)
    ts.score_lm(sp, os.path.join(RAW, "LM_MasterDictionary_1993-2025.csv")).to_parquet(os.path.join(CACHE, "scores_lm.parquet"), index=False)
meta = pd.read_parquet(os.path.join(CACHE, "speech_meta.parquet")) if os.path.exists(os.path.join(CACHE, "speech_meta.parquet")) \
       else pd.read_parquet(os.path.join(CACHE, "speeches.parquet")).drop(columns="text")
sc = meta.merge(pd.read_parquet(os.path.join(CACHE, "scores_finbert.parquet")), on="id") \
         .merge(pd.read_parquet(os.path.join(CACHE, "scores_lm.parquet")), on="id")
HAS_HAWK = os.path.exists(os.path.join(CACHE, "scores_hawk.parquet"))
if HAS_HAWK:
    sc = sc.merge(pd.read_parquet(os.path.join(CACHE, "scores_hawk.parquet"))[["id", "hawk_net"]], on="id", how="left")
sc["date"] = pd.to_datetime(sc["date"]).dt.normalize()
sc["lm_unc_rate"] = sc.lm_unc / sc.lm_words
print(len(sc), "speeches"); print(sc.groupby("country").size().to_dict())
print(sc[["fb_net", "lm_net"]].corr())

# %% [markdown]
# ## 2. Events and tone *surprise*
# Several speeches by the same bank on the same day = one event (average tone). Markets already know a bank's "usual" tone,
# so the signal is the **surprise**: how far today's tone is from the bank's own previous N speeches, in standard deviations (a z-score).
# Only speeches strictly *before* today enter the average — no peeking.

# %%
TONES = ["fb_net", "lm_net"] + (["hawk_net"] if HAS_HAWK else [])
ev = sc.groupby(["country", "date"]).agg(**{t: (t, "mean") for t in TONES + ["fb_pos", "fb_neg", "lm_unc_rate"]},
                                        n_speeches=("id", "size"), governor=("is_governor", "max"),
                                        src=("source", "first"), words=("n_words", "sum")).reset_index()
ev = ev.sort_values(["country", "date"]).reset_index(drop=True)

def surprise(x, n):
    """z-score of each value vs the previous n values (shift(1) = strictly earlier events); needs >= 5 earlier events."""
    prev = x.shift(1)
    m = prev.rolling(n, min_periods=5).mean(); s = prev.rolling(n, min_periods=5).std()
    return (x - m) / s.replace(0, np.nan)

for t in TONES:
    for n in GRID_N:
        ev[f"z_{t}_{n}"] = ev.groupby("country")[t].transform(lambda x: surprise(x, n))
ev["z_fb"], ev["z_lm"] = ev[f"z_fb_net_{N_DEFAULT}"], ev[f"z_lm_net_{N_DEFAULT}"]
if HAS_HAWK: ev["z_hawk"] = ev[f"z_hawk_net_{N_DEFAULT}"]
print(len(ev), "events")

# %% [markdown]
# ## 3. Prices and event timing
# Speeches can be given after the market closes, and some are only published later. So we **enter at the close of the first trading day
# strictly after the speech date** (t0) and measure returns from there: AR(h) = ETF return − EEM return from close t0 to close t0+h.
# Holidays: we use the trading days where both the ETF and EEM have a price. Beta-adjusted AR uses the ETF's beta to EEM over the 250 days before the speech.

# %%
px = pd.read_csv(os.path.join(RAW, "prices_daily_close.csv"), index_col=0, parse_dates=True).sort_index()
px.index = px.index.tz_localize(None).normalize()
rf = pd.read_csv(os.path.join(RAW, "DTB3.csv"), index_col=0, parse_dates=True).iloc[:, 0]
vix = pd.read_csv(os.path.join(RAW, "VIXCLS.csv"), index_col=0, parse_dates=True).iloc[:, 0]
cal = px[BENCH].dropna().index                                         # trading calendar
rets = px.reindex(cal).pct_change()                                     # daily simple returns
rf_d = (pd.to_numeric(rf, errors="coerce").reindex(cal, method="ffill") / 100 / 252).fillna(0)  # daily T-bill return
vix_d = pd.to_numeric(vix, errors="coerce").reindex(cal, method="ffill")

def event_returns(ev, lag=0):
    """Adds t0, AR(h), beta-adjusted AR(h) and raw ETF returns to each event. lag = extra trading days before entry."""
    out = []
    for c, g in ev.groupby("country"):
        p = px[[ETF[c], BENCH]].reindex(cal).dropna()                 # days with both prices
        if p.empty: continue
        idx = p.index
        pos = idx.searchsorted(g.date.values, side="right") + lag     # first trading day strictly after the speech (+lag)
        r = p.pct_change()
        cov = r[ETF[c]].rolling(250, min_periods=120).cov(r[BENCH]); var = r[BENCH].rolling(250, min_periods=120).var()
        beta = (cov / var)
        d = g.copy()
        # t0 must exist and be close to the speech (<= 10 calendar days + lag); otherwise the ETF had no prices then (e.g. before launch)
        d["t0"] = [idx[i] if i < len(idx) and (idx[i] - dt).days <= 10 + 2 * lag else pd.NaT for i, dt in zip(pos, g.date)]
        pos = np.array([i if pd.notna(t) else len(idx) + 10**6 for i, t in zip(pos, d.t0)])     # invalid -> no returns
        bpos = idx.searchsorted(g.date.values, side="right") - 1      # last day on/before speech date for beta
        d["beta"] = [beta.iloc[i] if i >= 0 else np.nan for i in bpos]
        for h in HORIZONS:
            e_r, b_r = [], []
            for i in pos:
                if i + h < len(idx):
                    e_r.append(p[ETF[c]].iloc[i + h] / p[ETF[c]].iloc[i] - 1); b_r.append(p[BENCH].iloc[i + h] / p[BENCH].iloc[i] - 1)
                else:
                    e_r.append(np.nan); b_r.append(np.nan)
            d[f"ret{h}"], d[f"eem{h}"] = e_r, b_r
            d[f"ar{h}"] = d[f"ret{h}"] - d[f"eem{h}"]
            d[f"bar{h}"] = d[f"ret{h}"] - d.beta * d[f"eem{h}"]
        out.append(d)
    return pd.concat(out, ignore_index=True)

evr = event_returns(ev)
evr["vix"] = vix_d.reindex(evr.date, method="ffill").values
evr["month"] = evr.date.dt.to_period("M").astype(str)
evr["seg"] = np.where(evr.date <= DEV_END, "dev", np.where(evr.date >= HOLD_START, "holdout", "buffer"))
dev = evr[(evr.seg == "dev")].copy()
gap = evr[evr.ar5.isna()].groupby("country").size()
print("events without ETF prices (data gap, e.g. INDA starts 2012-02, EPHE 2010-09):", gap.to_dict())
cov_tab = evr.groupby(["country", "seg"]).agg(events=("date", "size"), with_returns=("ar5", "count"), with_surprise=("z_fb", "count")).unstack()
cov_tab.to_csv(os.path.join(RES, "event_coverage.csv")); print(cov_tab)

# %% [markdown]
# ## 4. Event study (primary test)
# Regression: AR(h) = a + b × surprise. A positive b means "more upbeat than usual → country beats EM".
# Standard errors are **clustered by month**: speeches in the same month share market shocks, so treating them as independent would overstate t-stats.
# The primary test (pre-registered) is FinBERT, AR(+5), core-7, dev window, t > 1.96. Bonferroni bar for the 6-test family = 2.64.

# %%
def reg(df, y, xs, cluster="month"):
    d = df.dropna(subset=[y] + xs)
    if len(d) < 30: return None
    X = sm.add_constant(d[xs])
    if cluster == "twoway":
        g = np.column_stack([pd.factorize(d.country)[0], pd.factorize(d.month)[0]])
        m = sm.OLS(d[y], X).fit(cov_type="cluster", cov_kwds={"groups": g})
    else:
        m = sm.OLS(d[y], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d[cluster])[0]})
    return m, len(d)

def ic(df, y, x):
    d = df.dropna(subset=[y, x]); return stats.spearmanr(d[x], d[y])[0] if len(d) > 10 else np.nan

def tercile_spread(df, y, x):
    d = df.dropna(subset=[y, x]).copy(); d["q"] = pd.qcut(d[x], 3, labels=False)
    top, bot = d[d.q == 2][y], d[d.q == 0][y]
    t = (top.mean() - bot.mean()) / np.sqrt(top.var() / len(top) + bot.var() / len(bot))
    return top.mean() - bot.mean(), t

def es_table(df, label, zs=("z_fb", "z_lm"), prefix="ar"):
    rows = []
    for z in zs:
        for h in HORIZONS:
            r = reg(df, f"{prefix}{h}", [z])
            if r is None: continue
            m, n = r; r2 = reg(df, f"{prefix}{h}", [z], "twoway")
            spr, tspr = tercile_spread(df, f"{prefix}{h}", z)
            rows.append(dict(sample=label, signal=z, horizon=h, n=n, coef_bp_per_sd=m.params[z] * 1e4, t_month=m.tvalues[z],
                             t_twoway=r2[0].tvalues[z] if r2 else np.nan, IC=ic(df, f"{prefix}{h}", z),
                             tercile_spread_bp=spr * 1e4, t_tercile=tspr))
    return pd.DataFrame(rows)

core_dev = dev[dev.country.isin(CORE7)]
ZS = ("z_fb", "z_lm") + (("z_hawk",) if HAS_HAWK else ())
es = pd.concat([es_table(core_dev, "core7_dev", ZS), es_table(dev, "all9_dev", ZS)])
es["passes_1.96"] = es.t_month > 1.96; es["passes_bonferroni"] = es.t_month.abs() > BONF_T
es.to_csv(os.path.join(RES, "event_study_dev.csv"), index=False)
print(es.round(3).to_string())
prim = es[(es["sample"] == "core7_dev") & (es.signal == "z_fb") & (es.horizon == 5)].iloc[0]
print(f"\nPRIMARY TEST: b = {prim.coef_bp_per_sd:.1f} bp per 1 sd of surprise, t = {prim.t_month:.2f} ->",
      "PASS" if prim.t_month > 1.96 else "FAIL")

# %%
# H2: does FinBERT add anything over the dictionary? Put both in one regression.
h2 = []
for h in HORIZONS:
    r = reg(core_dev, f"ar{h}", ["z_fb", "z_lm"])
    if r: m, n = r; h2.append(dict(horizon=h, n=n, b_fb_bp=m.params.z_fb * 1e4, t_fb=m.tvalues.z_fb, b_lm_bp=m.params.z_lm * 1e4, t_lm=m.tvalues.z_lm))
h2 = pd.DataFrame(h2); h2.to_csv(os.path.join(RES, "h2_finbert_vs_lm_joint.csv"), index=False); print(h2.round(2))
print("corr(z_fb, z_lm) =", round(core_dev[["z_fb", "z_lm"]].corr().iloc[0, 1], 2))

# %%
# Picture: average 5-day abnormal return by surprise quintile (FinBERT and LM), dev, core-7.
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True)
for a, z, name in zip(ax, ["z_fb", "z_lm"], ["FinBERT", "Loughran-McDonald"]):
    d = core_dev.dropna(subset=[z, "ar5"]).copy(); d["q"] = pd.qcut(d[z], 5, labels=[1, 2, 3, 4, 5])
    g = d.groupby("q").ar5.agg(["mean", "sem"]) * 1e4
    a.bar(g.index.astype(str), g["mean"], yerr=1.96 * g["sem"], color="steelblue", capsize=3); a.axhline(0, color="k", lw=.8)
    a.set_title(f"{name}: AR(+5) by tone-surprise quintile"); a.set_xlabel("surprise quintile (1 = most negative)")
ax[0].set_ylabel("mean AR vs EEM, bp (95% CI)"); plt.tight_layout(); plt.savefig(os.path.join(FIG, "ar5_by_quintile_dev.png"), dpi=130); done()

# %% [markdown]
# ## 5. Trading rule (long-only, ETFs or cash)
# After a speech whose surprise z is above θ, buy the country ETF at the close of t0 and hold for H trading days. Active positions are equal-weighted;
# anything not invested sits in T-bills. Every change in weight costs 10 bps per side. (Weight drift between rebalances is ignored — a small simplification.)

# %%
def signals(evdf, theta, n, tone="fb_net"):
    z = evdf[f"z_{tone}_{n}"] if theta > -np.inf else pd.Series(0.0, index=evdf.index)
    return evdf.loc[(z > theta) & evdf.t0.notna(), ["country", "t0"]]

def backtest(sig, H, countries, start, end, cost_bps=COST_BPS):
    """sig: rows (country, t0). Returns daily net returns, weights and stats inputs."""
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    act = pd.DataFrame(0.0, index=cal, columns=countries)
    pos_of = {d: i for i, d in enumerate(cal)}
    for c, t0 in sig.itertuples(index=False):
        if c not in countries or t0 not in pos_of: continue
        i = pos_of[t0]; act.iloc[i + 1:i + 1 + H, countries.index(c)] = 1.0   # earn returns on days t0+1 ... t0+H
    act = act.loc[days]
    r = rets[[ETF[c] for c in countries]].loc[days].fillna(0.0).values
    a = act.values
    n_act = a.sum(1, keepdims=True); w = np.divide(a, n_act, out=np.zeros_like(a), where=n_act > 0)
    rfv = rf_d.loc[days].values
    gross = (w * r).sum(1) + (1 - w.sum(1)) * rfv
    turn = np.abs(np.diff(np.vstack([np.zeros(len(countries)), w]), axis=0)).sum(1)
    net = gross - turn * cost_bps / 1e4
    return pd.Series(net, index=days), pd.DataFrame(w, index=days, columns=countries), turn

def perf(r, w=None, turn=None, sig=None, H=None, countries=None):
    ex = r - rf_d.reindex(r.index)
    yrs = len(r) / 252; eq = (1 + r).cumprod()
    out = dict(CAGR=eq.iloc[-1] ** (1 / yrs) - 1, vol=r.std() * np.sqrt(252), Sharpe=ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else np.nan,
               maxDD=(eq / eq.cummax() - 1).min())
    if w is not None:
        out["turnover_per_yr"] = turn.sum() / yrs; out["pct_time_invested"] = (w.sum(1) > 0).mean()
    if sig is not None and H is not None:
        hits = []
        for c, t0 in sig.itertuples(index=False):
            if c not in countries: continue
            s = px[ETF[c]].reindex(cal).dropna(); i = s.index.searchsorted(t0)
            if i + H < len(s) and s.index[i] == t0 and t0 >= r.index[0] and s.index[i + H] <= r.index[-1]:
                hits.append(s.iloc[i + H] / s.iloc[i] - 1 > 0)
        out["n_signals"] = len(hits); out["hit_rate"] = np.mean(hits) if hits else np.nan
    return out

def ew_basket(countries, start, end):
    """Equal-weight country basket, rebalanced at each month start (weights drift inside the month)."""
    days = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    r = rets[[ETF[c] for c in countries]].loc[days]
    out = []
    for _, g in r.groupby(r.index.to_period("M")):
        avail = g.columns[g.notna().any()]
        v = (1 + g[avail].fillna(0)).cumprod(); port = v.mean(1)
        out.append(port.pct_change().fillna(port.iloc[0] - 1))
    return pd.concat(out)

# %%
def grid_returns(evdf, countries, start, end, tone="fb_net", thetas=GRID_THETA, Hs=GRID_H, Ns=GRID_N):
    res = {}
    for th in thetas:
        for H in Hs:
            for n in (Ns if th > -np.inf else [N_DEFAULT]):
                res[(th, H, n)] = backtest(signals(evdf, th, n, tone), H, countries, start, end)[0]
    return res

def sharpe(r):
    ex = r - rf_d.reindex(r.index); return ex.mean() / ex.std() * np.sqrt(252) if ex.std() > 0 else -np.inf

def walk_forward(gr, first_year=2014, last_year=2024, end=DEV_EVAL_END):
    """Each year Y: pick the grid point with the best net Sharpe over all years before Y; trade it in Y."""
    pieces, picks = [], []
    for Y in range(first_year, last_year + 1):
        train_end = pd.Timestamp(f"{Y-1}-12-31")
        best = max(gr, key=lambda k: sharpe(gr[k][gr[k].index <= train_end]))
        seg = gr[best][(gr[best].index.year == Y) & (gr[best].index <= pd.Timestamp(end))]
        pieces.append(seg); picks.append(dict(year=Y, theta=best[0], H=best[1], N=best[2], train_sharpe=sharpe(gr[best][gr[best].index <= train_end])))
    return pd.concat(pieces), pd.DataFrame(picks)

evr_dev = evr[evr.seg == "dev"]
GR = {}
for uni, cs in [("core7", CORE7), ("all9", ALL9)]:
    for tone in ["fb_net", "lm_net"] + (["hawk_net"] if HAS_HAWK else []):
        GR[(uni, tone)] = grid_returns(evr_dev, cs, DEV_START, DEV_EVAL_END, tone)
    GR[(uni, "every")] = grid_returns(evr_dev, cs, DEV_START, DEV_EVAL_END, "fb_net", thetas=[-np.inf], Ns=[N_DEFAULT])

grid_tab = pd.DataFrame([dict(universe=u, tone=t, theta=k[0], H=k[1], N=k[2], dev_full_sharpe=sharpe(r), dev_full_CAGR=(1 + r).prod() ** (252 / len(r)) - 1)
                         for (u, t), g in GR.items() for k, r in g.items()])
grid_tab.to_csv(os.path.join(RES, "grid_dev_full.csv"), index=False)

WF, PICKS, FROZEN = {}, [], {}
for key, g in GR.items():
    WF[key], p = walk_forward(g); p["universe"], p["tone"] = key; PICKS.append(p)
    FROZEN[key] = max(g, key=lambda k: sharpe(g[k]))
PICKS = pd.concat(PICKS); PICKS.to_csv(os.path.join(RES, "walkforward_param_choices.csv"), index=False)
print(PICKS[PICKS.universe == "core7"].pivot_table(index="year", columns="tone", values=["theta", "H", "N"], aggfunc="first"))
print("Frozen (full-dev best) parameters:", {f"{k[0]}/{k[1]}": v for k, v in FROZEN.items()})

# %%
# Dev performance: walk-forward rule vs benchmarks over the same out-of-sample years (2014 - Oct 2024).
wf_start = "2014-01-01"
def bench_rows(countries, start, end):
    eem = rets[BENCH].loc[start:end].fillna(0); ew = ew_basket(countries, start, end)
    return {"EEM buy&hold": (eem, None, None), "Equal-weight country basket": (ew, None, None)}

rows = []
for uni, cs in [("core7", CORE7), ("all9", ALL9)]:
    for name, (r, w, t) in bench_rows(cs, wf_start, DEV_EVAL_END).items():
        rows.append(dict(universe=uni, strategy=name, **perf(r)))
    for tone in ["fb_net", "lm_net"] + (["hawk_net"] if HAS_HAWK else []) + ["every"]:
        r = WF[(uni, tone)]
        # rebuild weights for turnover / time invested with the yearly choices
        pk = PICKS[(PICKS.universe == uni) & (PICKS.tone == tone)]
        ws, ts_, sg = [], [], []
        for _, p in pk.iterrows():
            th = -np.inf if tone == "every" else p.theta
            s = signals(evr_dev, th, int(p.N), "fb_net" if tone == "every" else tone)
            rr, w, tt = backtest(s, int(p.H), cs, f"{int(p.year)}-01-01", min(pd.Timestamp(f"{int(p.year)}-12-31"), pd.Timestamp(DEV_EVAL_END)))
            ws.append(w); ts_.append(pd.Series(tt, index=w.index)); sg.append(s[(s.t0.dt.year == p.year)])
        w = pd.concat(ws); tt = pd.concat(ts_).values
        hr = perf(r, w, tt, pd.concat(sg), int(pk.H.mode()[0]), cs)
        rows.append(dict(universe=uni, strategy=f"rule WF ({tone})", **hr))
devperf = pd.DataFrame(rows); devperf.to_csv(os.path.join(RES, "dev_walkforward_performance.csv"), index=False)
print(devperf.round(3).to_string())

# %%
# 25 bps cost sensitivity for the FinBERT rule (walk-forward choices fixed)
def wf_rule_returns(uni, tone, cost, evdf=evr_dev, end=DEV_EVAL_END):
    cs = CORE7 if uni == "core7" else ALL9
    pk = PICKS[(PICKS.universe == uni) & (PICKS.tone == tone)]; out = []
    for _, p in pk.iterrows():
        s = signals(evdf, p.theta, int(p.N), tone)
        out.append(backtest(s, int(p.H), cs, f"{int(p.year)}-01-01", min(pd.Timestamp(f"{int(p.year)}-12-31"), pd.Timestamp(end)), cost)[0])
    return pd.concat(out)
cost_rows = [dict(universe=u, tone=t, cost_bps=c, **perf(wf_rule_returns(u, t, c))) for u in ["core7", "all9"] for t in ["fb_net", "lm_net"] for c in [0, 10, 25]]
pd.DataFrame(cost_rows).to_csv(os.path.join(RES, "cost_sensitivity.csv"), index=False); print(pd.DataFrame(cost_rows).round(3))

# %% [markdown]
# ## 6. Random-timing placebo
# Is the rule better than buying the same ETFs on *random* days? For each country-year we draw the same number of entry days at random
# (same holding period, same costs) 1,000 times. If tone matters, the real rule should beat ~95% of the random ones.

# %%
rng = np.random.default_rng(SEED)
def placebo(uni, tone, n_draw=1000, evdf=evr_dev, end=DEV_EVAL_END, picks=None):
    cs = CORE7 if uni == "core7" else ALL9
    pk = PICKS[(PICKS.universe == uni) & (PICKS.tone == tone)] if picks is None else picks
    plan = []
    for _, p in pk.iterrows():
        Y0, Y1 = pd.Timestamp(f"{int(p.year)}-01-01") if "year" in p else pd.Timestamp(p.start), \
                 min(pd.Timestamp(f"{int(p.year)}-12-31"), pd.Timestamp(end)) if "year" in p else pd.Timestamp(end)
        s = signals(evdf, p.theta, int(p.N), tone); s = s[(s.t0 >= Y0) & (s.t0 <= Y1)]
        s = s.assign(yr=s.t0.dt.year)
        plan.append((Y0, Y1, int(p.H), s.groupby(["country", "yr"]).size()))
    sh = []
    for _ in range(n_draw):
        out = []
        for Y0, Y1, H, cnt in plan:
            rows_ = []
            for (c, yr), k in cnt.items():
                dd = px[ETF[c]].reindex(cal).dropna().index; dd = dd[(dd.year == yr) & (dd >= Y0) & (dd <= Y1)]
                rows_ += [(c, d) for d in rng.choice(dd, size=min(k, len(dd)), replace=False)]
            out.append(backtest(pd.DataFrame(rows_, columns=["country", "t0"]), H, cs, Y0, Y1)[0])
        sh.append(sharpe(pd.concat(out)))
    return np.array(sh)

PLAC = {}
for tone in ["fb_net", "lm_net"]:
    d = placebo("core7", tone, n_draw=1000)                      # 1,000 draws as pre-registered
    actual = sharpe(WF[("core7", tone)])
    PLAC[tone] = dict(actual_sharpe=actual, placebo_median=np.median(d), placebo_p95=np.percentile(d, 95), percentile=(d < actual).mean() * 100)
    plt.figure(figsize=(5, 3)); plt.hist(d, 30, color="grey"); plt.axvline(actual, color="red"); plt.title(f"Placebo Sharpe vs rule ({tone}), dev WF core-7")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"placebo_{tone}_dev.png"), dpi=130); done()
pd.DataFrame(PLAC).T.to_csv(os.path.join(RES, "placebo_dev.csv")); print(pd.DataFrame(PLAC).T.round(3))

# %%
# Equity curves, dev walk-forward years
plt.figure(figsize=(9, 4))
for lab, r in [("FinBERT rule (WF)", WF[("core7", "fb_net")]), ("LM rule (WF)", WF[("core7", "lm_net")]), ("Every-speech rule", WF[("core7", "every")]),
               ("EEM", rets[BENCH].loc[wf_start:DEV_EVAL_END].fillna(0)), ("EW basket core-7", ew_basket(CORE7, wf_start, DEV_EVAL_END))]:
    plt.plot((1 + r).cumprod(), label=lab)
plt.yscale("log"); plt.legend(); plt.title("Dev, walk-forward years 2014 - Oct 2024 (net of 10 bp costs)"); plt.tight_layout()
plt.savefig(os.path.join(FIG, "equity_dev_walkforward.png"), dpi=130); done()

# %% [markdown]
# ## 7. Robustness (all pre-listed): event-study regression on subsets, FinBERT vs LM, AR(+5) and others

# %%
evr_lag = event_returns(ev, lag=5); evr_lag["month"] = evr_lag.date.dt.to_period("M").astype(str)
dev_lag = evr_lag[(evr_lag.date <= DEV_END) & evr_lag.country.isin(CORE7)]
subsets = {"2009-14": core_dev[core_dev.date.dt.year <= 2014], "2015-19": core_dev[core_dev.date.dt.year.between(2015, 2019)],
           "2020-Sep24": core_dev[core_dev.date.dt.year >= 2020], "VIX>20": core_dev[core_dev.vix > 20], "VIX<=20": core_dev[core_dev.vix <= 20],
           "all9 ex TUR": dev[dev.country != "TUR"], "core7 ex IND": core_dev[core_dev.country != "IND"],
           "governor": core_dev[core_dev.governor], "non-governor": core_dev[~core_dev.governor], "publication lag +5d": dev_lag}
rob = pd.concat([es_table(d, k) for k, d in subsets.items()] + [es_table(core_dev, "beta-adjusted AR", prefix="bar")])
rob.to_csv(os.path.join(RES, "robustness_event_study.csv"), index=False)
print(rob[rob.horizon == 5].round(2).to_string())
rule_sub = []
for k, (a, b) in {"2009-14": ("2009-01-01", "2014-12-31"), "2015-19": ("2015-01-01", "2019-12-31"), "2020-Oct24": ("2020-01-01", DEV_EVAL_END)}.items():
    for tone in ["fb_net", "lm_net"]:
        th, H, n = FROZEN[("core7", tone)]
        r = backtest(signals(evr_dev, th, n, tone), H, CORE7, a, b)[0]
        rule_sub.append(dict(period=k, tone=tone, note="full-dev frozen params (in-sample)", **perf(r)))
    rule_sub.append(dict(period=k, tone="EEM", **perf(rets[BENCH].loc[a:b].fillna(0))))
pd.DataFrame(rule_sub).to_csv(os.path.join(RES, "robustness_rule_subperiods.csv"), index=False)

# %% [markdown]
# ## 8. Optional supervised layer (exploratory, not pre-registered as a test)
# Ridge regression predicting AR(+5) from tone features, retrained each year on all earlier years only (walk-forward). Score = out-of-sample IC.

# %%
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
FEAT = ["z_fb", "z_lm", "fb_net", "lm_net", "fb_pos", "fb_neg", "lm_unc_rate"] + (["z_hawk"] if HAS_HAWK else [])
d = core_dev.dropna(subset=FEAT + ["ar5"]).copy(); d["yr"] = d.date.dt.year; preds = []
for Y in range(2014, 2025):
    tr, te = d[d.yr < Y - 0], d[d.yr == Y]
    tr = tr[tr.t0 < pd.Timestamp(f"{Y}-01-01") - pd.Timedelta(days=10)]          # purge: training labels must end before Y
    if len(te) == 0: continue
    m = make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 20))).fit(tr[FEAT], tr.ar5)
    preds.append(te.assign(pred=m.predict(te[FEAT])))
P = pd.concat(preds); sup_ic = stats.spearmanr(P.pred, P.ar5)
yr_ic = P.groupby("yr").apply(lambda g: stats.spearmanr(g.pred, g.ar5)[0])
sup = dict(oos_IC=sup_ic[0], p_value=sup_ic[1], n=len(P), years_positive=int((yr_ic > 0).sum()), years=len(yr_ic))
pd.DataFrame([sup]).to_csv(os.path.join(RES, "supervised_ridge_oos.csv"), index=False); print(sup)

# %% [markdown]
# ## 9. HOLDOUT (Nov 2024 – Sep 2026) — run once, frozen parameters
# Nothing below was used to choose anything. Rule parameters = the best full-dev parameters chosen above.

# %%
if RUN_HOLDOUT:
    ho = evr[(evr.seg == "holdout")]
    ho_es = pd.concat([es_table(ho[ho.country.isin(CORE7)], "core7_holdout", ZS), es_table(ho, "all9_holdout", ZS)])
    ho_es.to_csv(os.path.join(RES, "event_study_holdout.csv"), index=False); print(ho_es.round(3).to_string())
    hrows = []
    for uni, cs in [("core7", CORE7), ("all9", ALL9)]:
        for name, (r, _, _) in bench_rows(cs, HOLD_START, HOLD_EVAL_END).items():
            hrows.append(dict(universe=uni, strategy=name, **perf(r)))
        for tone in ["fb_net", "lm_net"] + (["hawk_net"] if HAS_HAWK else []) + ["every"]:
            th, H, n = FROZEN[(uni, tone)]
            s = signals(ho, th, n, "fb_net" if tone == "every" else tone)
            for c in [COST_BPS, 25]:
                r, w, tt = backtest(s, H, cs, HOLD_START, HOLD_EVAL_END, c)
                hrows.append(dict(universe=uni, strategy=f"rule frozen ({tone}) {c}bp", theta=th, H=H, N=n, **perf(r, w, tt, s, H, cs)))
    hoperf = pd.DataFrame(hrows); hoperf.to_csv(os.path.join(RES, "holdout_performance.csv"), index=False); print(hoperf.round(3).to_string())
    hp = {}
    for tone in ["fb_net", "lm_net"]:
        th, H, n = FROZEN[("core7", tone)]
        pk = pd.DataFrame([dict(start=HOLD_START, theta=th, H=H, N=n)])
        dist = placebo("core7", tone, n_draw=1000, evdf=ho, end=HOLD_EVAL_END, picks=pk)
        act = sharpe(backtest(signals(ho, th, n, tone), H, CORE7, HOLD_START, HOLD_EVAL_END)[0])
        hp[tone] = dict(actual_sharpe=act, placebo_median=np.median(dist), percentile=(dist < act).mean() * 100)
    pd.DataFrame(hp).T.to_csv(os.path.join(RES, "placebo_holdout.csv")); print(pd.DataFrame(hp).T.round(3))
    plt.figure(figsize=(9, 4))
    for tone in ["fb_net", "lm_net"]:
        th, H, n = FROZEN[("core7", tone)]
        plt.plot((1 + backtest(signals(ho, th, n, tone), H, CORE7, HOLD_START, HOLD_EVAL_END)[0]).cumprod(), label=f"rule ({tone})")
    plt.plot((1 + rets[BENCH].loc[HOLD_START:HOLD_EVAL_END].fillna(0)).cumprod(), label="EEM")
    plt.plot((1 + ew_basket(CORE7, HOLD_START, HOLD_EVAL_END)).cumprod(), label="EW basket core-7")
    plt.legend(); plt.title("Holdout Nov 2024 - Oct 2026 (frozen parameters, net 10 bp)"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "equity_holdout.png"), dpi=130); done()

# %% [markdown]
# ## 10. Scorecard against the pre-registered bar

# %%
card = dict(primary_FinBERT_AR5_t=prim.t_month, primary_pass=bool(prim.t_month > 1.96), primary_bonferroni=bool(abs(prim.t_month) > BONF_T),
            H2_FinBERT_t_given_LM=float(h2[h2.horizon == 5].t_fb.iloc[0]),
            rule_WF_sharpe=sharpe(WF[("core7", "fb_net")]),
            EEM_sharpe=sharpe(rets[BENCH].loc[wf_start:DEV_EVAL_END].fillna(0)), EW_sharpe=sharpe(ew_basket(CORE7, wf_start, DEV_EVAL_END)),
            placebo_percentile=PLAC["fb_net"]["percentile"])
if RUN_HOLDOUT:
    hr_ = ho_es[(ho_es["sample"] == "core7_holdout") & (ho_es.signal == "z_fb") & (ho_es.horizon == 5)].iloc[0]
    card.update(holdout_FinBERT_AR5_coef_bp=hr_.coef_bp_per_sd, holdout_FinBERT_AR5_t=hr_.t_month,
                holdout_rule_sharpe=float(hoperf[(hoperf.universe == "core7") & (hoperf.strategy == f"rule frozen (fb_net) {COST_BPS}bp")].Sharpe.iloc[0]),
                holdout_EEM_sharpe=float(hoperf[(hoperf.universe == "core7") & (hoperf.strategy == "EEM buy&hold")].Sharpe.iloc[0]),
                holdout_placebo_percentile=hp["fb_net"]["percentile"])
card["H3_pass"] = bool(card["rule_WF_sharpe"] > max(card["EEM_sharpe"], card["EW_sharpe"]) and card["placebo_percentile"] >= 95
                       and (not RUN_HOLDOUT or card["holdout_rule_sharpe"] >= card["holdout_EEM_sharpe"]))
pd.Series(card).to_csv(os.path.join(RES, "scorecard.csv")); print(pd.Series(card))
