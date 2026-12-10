[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/joaodoria01/em-cbspeech-capstone/blob/main/capstone_cbspeech.ipynb)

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

## Reproduce in 3 steps
Everything needed (cached tone scores, prices, results) is in the repo. No downloads and no FinBERT run are needed.

1. **Get the code.** Click the *Open in Colab* badge above, then run the first cell: in Colab it clones this repo, moves into it and
   installs the packages. Locally: `git clone https://github.com/joaodoria01/em-cbspeech-capstone.git && cd em-cbspeech-capstone` and go to step 2.
2. **Install the packages** (local only; Colab does this in the first cell): `pip install -r requirements.txt`
   (analysis packages only: pandas, numpy, pyarrow, scipy, statsmodels, scikit-learn, matplotlib).
3. **Run all cells** (*Runtime → Run all* in Colab), keeping `RUN_SCORING = False`. It uses the cached tone scores in `data/cache/` and takes
   about 5–10 minutes on a laptop CPU (most of it is the 1,000-draw random-timing placebo). Every file in `results/` and `figures/` is rewritten
   by the notebook; the numbers should match the committed ones.

Command-line alternative: `jupyter nbconvert --to notebook --execute --inplace capstone_cbspeech.ipynb`
(or run the plain script `python capstone_cbspeech.py`).

### Optional: rebuild the tone scores from the raw speeches
Set `RUN_SCORING = True`. This downloads the CBS dataset (686 MB, Dropbox link in `tone_scoring.py`; or cbspeeches.com) and the BIS yearly zips
(`bis.org/pages/download-central-bankers-speeches/speeches-YYYY.zip`, put in `bis/`), then re-scores every speech
(FinBERT: ~1.5 h CPU, minutes on a Colab GPU). It needs the extra packages: `pip install -r requirements-scoring.txt` (`torch`, `transformers`).
Note: `tone_scoring.build_speeches()` reads the zips from `bis/` and downloads missing ones.

Prices are a frozen snapshot (Yahoo re-adjusts history slightly over time); no paid data (no Bloomberg/CRSP).

## Licence and data sources
- **Code** (`*.py`, the notebook): MIT License, see `LICENSE`.
- **Data are not covered by the MIT License.** They stay under their providers' terms and are included here only to make the analysis reproducible:
  - CBS dataset (Campiglio, Deyris, Romellie and Scalisi, [cbspeeches.com](https://cbspeeches.com)): the full-text file is **not** in this repo.
    Only `data/cache/speech_meta.parquet` (speech id, country, date, title, speaker, role, source, word count; no speech text) and the cached tone scores are included.
  - BIS central bankers' speeches ([bis.org/cbspeeches](https://www.bis.org/cbspeeches/)): same treatment, metadata and scores only.
  - Yahoo Finance adjusted-close prices (`data/raw/prices_daily_close.csv`): frozen snapshot, for academic use.
  - FRED 3-month T-bill (DTB3) and VIX (VIXCLS): public data from the Federal Reserve Bank of St. Louis.
  - Loughran-McDonald Master Dictionary (`data/raw/LM_MasterDictionary_1993-2025.csv`): free for academic research, (c) Notre Dame / SRAF.
  - ProsusAI/finbert (Hugging Face): open model, used only to produce the cached scores. FOMC-RoBERTa (CC BY-NC) was not used (gated).

## Known limitations
Machine-translated texts; uneven speech coverage (holdout only from BIS files, very thin for MEX/PHL/THA); FinBERT's 2019 training era overlaps pre-2019 texts;
USD ETFs mix local equity and FX; 7 countries only; ETF history starts 2010 (EPHE) / 2012 (INDA). Details in `RESULTS_MEMO.md`.
