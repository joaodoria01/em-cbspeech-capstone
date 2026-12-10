# Results memo — EM central-bank speech tone vs country-ETF returns

*Plain-language summary. All numbers are in `results/*.csv`; code in `capstone_cbspeech.ipynb`. Design fixed beforehand in `PREREGISTRATION.md` (commit 76c00ee).*

## Bottom line
**There is no tradable edge here, and it is a clean negative result.** FinBERT tone surprise from emerging-market central-bank speeches does not
predict the next-day, 5-day or 20-day abnormal return of the country ETF (vs EEM), neither in development (2009–Sep 2024) nor in the one-shot holdout (Nov 2024–Sep 2026).
FinBERT is no better than a 1990s-style word list (Loughran-McDonald), which is also zero. Nothing clears the pre-registered bar.

## Data actually used
3,609 speeches (2009–Sep 2026) by 9 central banks → 3,320 same-day events; core-7 (IND, MYS, PHL, ZAF, MEX, THA, CHL) has 2,616 dev events with returns
(INDA starts Feb 2012 and EPHE Sep 2010, so 185 Indian and 54 Philippine early events have no tradable ETF and are dropped). Holdout: only 144 core-7 events.

## 1. Event study (dev, core-7, AR = ETF − EEM, t-stats clustered by month)
| Horizon | FinBERT coef (bp per 1 sd surprise) | t | IC | LM coef | t | IC |
|---|---|---|---|---|---|---|
| +1 day | −0.1 | −0.07 | −0.009 | −0.2 | −0.16 | −0.017 |
| **+5 days (primary)** | **+1.0** | **0.28** | 0.006 | +0.9 | 0.27 | −0.001 |
| +20 days | −3.2 | −0.50 | 0.002 | −5.9 | −0.95 | −0.013 |

- Primary test (needs t > 1.96): **FAIL** (t = 0.28). Bonferroni bar 2.64: nothing close. Top-vs-bottom tercile spreads are small and insignificant (FinBERT +5d: −1.9 bp, t −0.18).
- **FinBERT vs LM head-to-head** (both in one regression, +5d): FinBERT t = 0.19, LM t = 0.15. The two measures are fairly correlated with each other (ρ ≈ 0.63), and neither predicts returns. So "AI" adds nothing over the dictionary — because there is nothing to add.
- All-9 universe: same story (FinBERT +5d t = 0.73).
- Supervised ridge on tone features, walk-forward: out-of-sample IC −0.02 (p = 0.38), positive in 4 of 11 years. No skill.
- Holdout event study: FinBERT +5d coef +1.2 bp, t = 0.06; LM +1d t = −2.0 (one nominal rejection among 12 holdout tests, wrong sign for a "tone predicts" story, not significant after multiple testing).

## 2. Trading rule (long-only, ETFs or T-bills, 10 bp per side)
Parameters θ (surprise threshold), H (holding days), N (surprise window) chosen walk-forward each year using only earlier years. Chosen H was **20 every year**; θ and N changed
(FinBERT: θ 0.5 in 6 of 11 years, N=5 in 6 of 11) → unstable picks, the grid is flat noise around "just hold the ETFs".

| Dev out-of-sample 2014–Oct 2024, core-7 | CAGR | Sharpe | Max DD | Turnover/yr | % invested | Hit rate |
|---|---|---|---|---|---|---|
| **FinBERT rule (WF)** | −4.7% | **−0.23** | −64% | 29.8× | 98% | 52.0% |
| LM rule (WF) | 0.0% | 0.02 | −51% | 27.5× | 95% | 53.3% |
| Every-speech rule | 1.2% | 0.08 | −52% | 17.9× | 100% | 53.2% |
| EEM buy & hold | 2.7% | 0.16 | −40% | – | – | – |
| Equal-weight country basket | 1.8% | 0.11 | −51% | – | – | – |

- FinBERT rule loses money net of costs (Sharpe −0.23; −0.08 before costs; −0.46 at 25 bp). It is invested ~98% of the time, so it's mostly a high-turnover version of owning these ETFs.
- **Random-timing placebo (1,000 draws, dev):** FinBERT rule sits at the **2nd percentile** (i.e. worse than 98% of random timing); LM rule at the 65th. Bar was ≥ 95th.
- Walk-forward is the honest dev number. In-sample "best of the 27-point grid" looks better (FinBERT Sharpe 0.22, LM 0.36 over all dev years) — that is selection among 27 tries, not skill; the every-speech rule is at 0.33 in-sample, i.e. a long-only EM-ETF bet.

## 3. Holdout (once, frozen full-dev parameters, 10 bp)
| Core-7, Nov 2024 – Oct 2026 | CAGR | Sharpe | Max DD |
|---|---|---|---|
| FinBERT rule (θ=0, H=20, N=20; 61 signals, hit rate 65.6%) | 12.3% | 0.55 (0.29 at 25 bp) | −17% |
| LM rule (θ=1, H=20, N=20; 27 signals) | 6.2% | 0.22 | −14% |
| Every-speech rule | 7.2% | 0.28 | −11% |
| Equal-weight core-7 basket | 9.5% | 0.40 | −13% |
| **EEM buy & hold** | **20.1%** | **0.76** | −15% |

The FinBERT rule beat the basket and the LM rule but **not EEM** (EM index rallied strongly; a country basket without Korea/Taiwan lagged). Its placebo percentile is 83rd (< 95th bar).
With 61 signals and a year of overlapping 20-day holds, this is noise-sized: the same code's event-study coefficient in the holdout is t = 0.06. The all-9 FinBERT variant (28 signals, Sharpe 0.77 vs EEM 0.76, 39% invested)
was chosen by the same frozen procedure but sits on 28 trades — do not read anything into it.

## 4. Robustness (+5 day FinBERT / LM t-stats, dev) — nothing survives
- Subperiods 2009–14 / 2015–19 / 2020–24: FinBERT t = 0.00 / 0.51 / 0.00; LM 0.50 / 0.68 / −0.71. Rule subperiod Sharpe (in-sample params): FinBERT 0.70 / −0.09 / −0.12 vs EEM 0.49 / 0.30 / 0.08 — it only "works" in 2009–14, when everything EM went up.
- VIX > 20: FinBERT t = 0.69 (LM 0.75); VIX ≤ 20: −0.21. (The high-VIX point estimate is positive in both measures but insignificant.)
- Excluding TUR (all-9): t = 0.50. Excluding IND (core-7): t = 0.35.
- Governor speeches: t = −0.31; non-governor: t = 0.87 (two-way clustered 1.71, not significant; 7 country clusters make this unreliable).
- Beta-adjusted AR: t = 0.05. Entry delayed 5 more days (publication lag): FinBERT t = 0.00; LM t = −1.02.

## What failed / why this may be
1. Central-bank speeches rarely contain *news*; markets price the rate path from data and scheduled decisions.
2. Tone from a general-purpose financial-news model (FinBERT) is mostly about topic and style (technical, growth-y language), not about policy direction (hawkish/dovish). FOMC-RoBERTa (sentence-level hawkish/dovish) was gated and could not be used.
3. Daily USD ETFs mix local equities, currency and global EM beta; speeches are often not market-moving events.
4. Translation noise, speeches posted late, mixed speaker seniority.

## Things Joao must verify / limitations
- **Machine translation:** non-English speeches are machine-translated in the CBS dataset; tone from translated text is noisier (biases toward finding nothing).
- **Coverage:** uneven by country-year; holdout depends on BIS files only (core-7 holdout: only 144 events, MEX 3, PHL 7, THA 6). Holdout has little power.
- **Model look-ahead:** FinBERT was trained in 2019; pre-2019 speeches are in its era. It never saw returns, so this cannot create or hide a return pattern by itself, but it is not strictly point-in-time.
- **Licensing:** FinBERT open; LM free for research; FOMC-RoBERTa CC BY-NC (not used); CBS dataset academic use — cite cbspeeches.com.
- Prices are a frozen Yahoo snapshot (adjusted closes; small drift if re-downloaded); T-bill from FRED DTB3.
- Disclosures in `PREREG_DEVIATIONS.md` (random-score debug run printed LM numbers; the notebook was run again after interruptions; no choices changed).
- The earlier run on the partial scores shows slightly different dev numbers than the final (the final had full FinBERT scores); the final run is the reported one.
- Check the ETF-vs-EEM gap: country ETFs are priced in USD, so AR includes currency moves.
