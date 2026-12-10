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
6. **Two interrupted runs (disclosure).** The final notebook execution was interrupted twice (session timeouts). Before the third,
   detached run (2026-12-09 22:14–22:24, git commit cccb81c + README) the dev-window FinBERT results had already been printed once, by an interrupted run
   of the same code. No grid, horizon, window, bar, or cost assumption was changed in between. The holdout cells were executed
   only in the final run, whose outputs are the ones in `results/`. (The earlier random-score debug run also printed holdout LM numbers; see item 2.)
7. FOMC-RoBERTa hawk/dove (item 1) and the optional supervised layer: the ridge layer was run (exploratory, walk-forward) — out-of-sample IC −0.02, no skill.
8. Placebo draws: 1,000 as pre-registered (dev and holdout). The holdout placebo uses the single frozen parameter set.

- **Repository history note (11 Dec 2026).** A private study-notes file was removed from the whole git history before submission. This rewrote the hashes of every commit after `caf17cf`; the pre-registration commit `76c00ee` and `caf17cf` are unchanged, and all commit dates are preserved. Old hash `cccb81c` (cited above and in `results/FINAL_RUN_LOG.txt`) is now `d4f6244`; `6322c09` is now `aee6826`. No code, data or result file changed.
