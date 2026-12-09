# Pre-registration — EM central-bank speech tone and country-ETF returns

Author: Joao Doria (AI for Finance capstone, IE University). This document was written and committed with git **before** any
speech tone was compared with any return. The commit hash and time are in `PREREGISTRATION_STAMP.txt`. Anything in the final
results that is not listed here is labelled **exploratory**.

## 0. What has been looked at before writing this
- Speech counts per country/year and coverage (feasibility.md). FinBERT speed test on 3 speeches.
- LM-dictionary tone summary statistics (mean/quantiles of the tone itself, no returns).
- The ETF price data were used in an earlier, separate project (cross-country momentum/value/carry). That project never used speech data.
- No tone-vs-return number, chart or correlation has been computed.

## 1. Hypotheses
- **H1 (primary).** A positive FinBERT tone *surprise* in a speech by a country's own central bank predicts a positive
  abnormal return of that country's ETF vs EEM over the next 5 trading days. (One coefficient, expected sign > 0.)
- **H2 (AI incremental value).** FinBERT surprise still predicts AR(+5) when the Loughran-McDonald (LM) surprise is in the same regression.
- **H3 (tradable).** A long-only rule (hold the ETF after positive surprises, else T-bills) beats EEM buy-and-hold and the equal-weight
  country basket on net-of-cost Sharpe in walk-forward dev, beats ≥95% of random-timing placebos, and does not reverse in the holdout.
- Secondary / exploratory: horizons +1 and +20; LM alone; FOMC-RoBERTa hawkish/dovish score (two-sided, no prior sign); supervised layer.

## 2. Universe and data
- Core-7 (primary): IND→INDA, MYS→EWM, PHL→EPHE, ZAF→EZA, MEX→EWW, THA→THD, CHL→ECH. All-9 (secondary): + TUR→TUR, KOR→EWY.
- Benchmark: EEM. Prices: Yahoo adjusted closes, frozen snapshot `data/raw/prices_daily_close.csv`. Cash: FRED DTB3. VIX: FRED VIXCLS.
- Speeches: CBS dataset v1.0 (cbspeeches.com; 1986–Dec 2023) + BIS central bankers' speeches files 2024–2026 (to 2026-09-28).
  Speeches from 2009-01-01. Only speeches by the speaking country's own central bank. English text (machine-translated where the original is not English).
- Same-country, same-day speeches are merged into one **event** (mean tone). Exact duplicate texts are dropped.

## 3. Tone measures
- FinBERT (ProsusAI/finbert): full text split into 510-token chunks; net tone = mean over chunks of P(positive) − P(negative).
- LM: net tone = (positive words − negative words)/(positive + negative), Loughran-McDonald Master Dictionary 1993–2025.
- FOMC-RoBERTa (gtfintechlab, CC BY-NC 4.0, academic use only; secondary, if time): sentences mentioning inflation / rates /
  monetary policy (max 40 per speech); score = share hawkish − share dovish.
- **Surprise** z = (tone_event − mean of the country's previous N events) / std of those N events; only strictly earlier dates; at least 5 prior events needed (else no signal).
  Default N = 10 for the event study. N ∈ {5, 10, 20} is a tuning parameter for the trading rule only.

## 4. Timing (no look-ahead)
- Speech date d. t0 = **first trading day strictly after d** (for the ETF; if the ETF or EEM has no price that day, the next day both have prices).
  Returns are measured from the close of t0, so the day of the speech and the day after are never in the return.
- AR(h) = ETF return − EEM return from close t0 to close t0+h trading days, h ∈ {1, 5, 20}.
- Beta-adjusted variant: ETF return − β·EEM return, β from 250 daily returns ending on d (≥120 obs).
- Robustness for publication lag (BIS posts some speeches days after delivery): entry delayed a further 5 trading days.

## 5. Primary test and bar
- Pooled OLS: AR(+5) = a + b·z_FinBERT, core-7, dev window, standard errors clustered by calendar month of the speech.
- **Primary success: b > 0 with t > 1.96.**
- Family for multiple testing: {FinBERT, LM} × {+1, +5, +20} = 6 tests. Bonferroni bar: |t| > 2.64 (two-sided 5%/6).
  A result is called "robust" only if it clears 2.64.
- Also reported: tercile spread (mean AR of top-third minus bottom-third surprise, within country-year-neutral? no — pooled terciles of z), two-way clustering (country × month; only 7 country clusters, so treated as a sanity check), Spearman IC.
- H2: AR(+5) = a + b1·z_FinBERT + b2·z_LM; success if b1 t > 1.96.

## 6. Trading rule
- Daily. When an event has z > θ, hold the country ETF for H trading days starting at the close of t0 (a new signal while held extends the holding).
- Equal weight across active positions; the rest in cash at DTB3. Long-only, no leverage.
- Costs: 10 bps per side on every change in weight (25 bps sensitivity).
- Grid: θ ∈ {0, 0.5, 1.0}, H ∈ {5, 10, 20}, N ∈ {5, 10, 20} (27 combinations).
- Tuning only inside dev: walk-forward expanding window — for each year Y = 2014…2024 choose the combination with the highest net Sharpe over 2009…Y−1, trade it in Y. The stitched out-of-sample years are the honest dev result. Choice stability is reported.
  The frozen holdout parameters = best net Sharpe over the full dev window.
- Benchmarks: EEM buy-and-hold; equal-weight basket of the country ETFs (monthly rebalanced); the same rule with LM tone (tuned identically); an "every speech" rule (θ = −∞); random-timing placebo:
  1,000 draws, same number of signals per country-year, same H, random trading days → percentile of the rule's Sharpe.
- Metrics: CAGR, annualised Sharpe (excess of T-bill), max drawdown, annual turnover, % time invested, hit rate (share of signals whose H-day ETF return > 0).

## 7. Windows
- Dev: speeches 2009-01-01 to 2024-09-30. Buffer: October 2024 speeches unused. Holdout: speeches 2024-11-01 to 2026-09-28, returns until positions close (≈ end Oct 2026).
- Holdout is run **once**, at the end, with frozen choices. Holdout results are reported whatever they are.

## 8. Robustness (pre-listed)
Subperiods 2009–14, 2015–19, 2020–Sep 2024; high VIX (> 20 on the speech date) vs low; excluding TUR; excluding IND; governor vs other speakers;
beta-adjusted AR; publication-lag entry; all-9; 25 bps costs.

## 9. Known limitations stated in advance
Machine-translated texts; uneven coverage by country and year (holdout relies on BIS only); FinBERT was trained in 2019 on
financial news/reports — no return data, but pre-2019 texts overlap its training era; LM dictionary is built from US 10-Ks; FOMC-RoBERTa is non-commercial and trained on FOMC text.
Small sample of country clusters. A negative result will be reported as such.
