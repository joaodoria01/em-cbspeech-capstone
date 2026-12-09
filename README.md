# EM central-bank speech tone → country-ETF returns (AI for Finance capstone)

**Question.** Does an upbeat-for-that-bank speech by an EM central bank (FinBERT tone *surprise*) predict that country's ETF beating EEM,
and can a small long-only investor trade it after costs? FinBERT is compared with the Loughran-McDonald (LM) word list.
**Short answer:** see `RESULTS_MEMO.md`. Pre-registered design: `PREREGISTRATION.md` (+ `PREREGISTRATION_STAMP.txt`, git commit 76c00ee).

## Files
| File | What |
|---|---|
| `capstone_cbspeech.ipynb` / `.py` | The whole analysis (event study, trading rule, tuning, placebo, robustness, holdout). Heavily commented. |
| `tone_scoring.py` | Builds the speech table, scores FinBERT / LM (and an unused hawk/dove scorer). |
| `PREREGISTRATION.md`, `PREREG_DEVIATIONS.md` | Design fixed in advance; every deviation logged. |
| `RESULTS_MEMO.md`, `DEFENSE_NOTES.md` | Plain-language findings; design choices + likely questions. |
| `results/*.csv`, `figures/*.png` | All outputs. |
| `data/raw/` | Frozen prices (Yahoo adj. close), FRED DTB3 and VIX, LM dictionary. |
| `data/cache/` | `speech_meta.parquet`, `scores_finbert.parquet`, `scores_lm.parquet` (cached tone scores; no full text). |

## Run it (Colab or local)
1. `pip install -r requirements.txt`
2. Upload this folder (or clone), keep `RUN_SCORING = False` → runs in ~5 min using the cached scores.
3. To rebuild from scratch set `RUN_SCORING = True`: downloads CBS dataset (686 MB, Dropbox link in `tone_scoring.py`; or cbspeeches.com) and
   BIS yearly zips (`bis.org/pages/download-central-bankers-speeches/speeches-YYYY.zip`, put in `bis/`), then re-scores
   (FinBERT: ~1.5 h CPU, minutes on a Colab GPU; pass `threads` appropriately). Needs `torch`, `transformers`.
   Note: `tone_scoring.build_speeches()` reads the zips from `bis/` and downloads missing ones.
4. Prices are a frozen snapshot (Yahoo re-adjusts history slightly over time); no paid data (no Bloomberg/CRSP).

## Data and licences
CBS dataset (Campiglio et al., cbspeeches.com), BIS speeches (public), Yahoo Finance, FRED, Loughran-McDonald (free for research),
ProsusAI/finbert (open). FOMC-RoBERTa (CC BY-NC) was not used (gated).

## Known limitations
Machine-translated texts; uneven speech coverage (holdout only from BIS files, very thin for MEX/PHL/THA); FinBERT's 2019 training era overlaps pre-2019 texts;
USD ETFs mix local equity and FX; 7 countries only; ETF history starts 2010 (EPHE) / 2012 (INDA). Details in `RESULTS_MEMO.md`.
