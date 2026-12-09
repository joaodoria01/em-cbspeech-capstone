# Deviations from the pre-registration (written as they happened)

1. **FOMC-RoBERTa (secondary, "if time") was skipped.** The model `gtfintechlab/FOMC-RoBERTa` is gated on Hugging Face (login +
   access request needed; checked 2026-12-09 ~20:42 Europe/Madrid). Using it would also break the "runs in Colab with free data" rule.
   The code (`tone_scoring.score_hawk`) is kept; nothing was run.
2. **Code-testing run (disclosure).** To debug the pipeline before FinBERT finished, the whole notebook was run once (2026-12-09 ~20:40)
   with *random placeholder* FinBERT scores. The LM scores in that run were real, so dev and holdout LM numbers were displayed
   during debugging. No design choice (grid, horizons, windows, bars, costs) was changed after that run. Only one bug was fixed:
   events dated before an ETF existed (INDA before Feb 2012, EPHE before Sep 2010) had been mapped to the ETF's first trading day;
   they are now dropped (no returns), as the timing rule in section 4 requires.
3. Wording fix: the tercile spread is computed on pooled terciles of the surprise z (the pre-registration text contains a stray
   phrase about "country-year-neutral"; pooled is what was implemented).
4. Equal-weight basket is rebalanced monthly (as pre-registered); the rule's own weights are recomputed daily and weight drift between
   changes is ignored when computing turnover (simplification, noted in the notebook).
5. Data gap: INDA starts 2012-02-03 and EPHE 2010-09-29, so India events before Feb 2012 (185) and Philippine events before
   Oct 2010 (54) have no tradable ETF and are excluded from return analysis.
