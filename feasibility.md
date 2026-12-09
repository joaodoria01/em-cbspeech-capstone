# Feasibility check – EM central-bank speeches tone → next-month country-ETF returns
Date: Tue 8 Dec 2026 (Europe/Madrid). Capstone due Fri 11 Dec 2026. Nothing built beyond counting/timing.

## 1. Data sources
* **Professor's list** ("Cool Datasets Resource List", NLP section): "BIS Central Bankers Speeches – Clean dataset of 20,000+ speeches (cbspeeches.com)" → links to https://cbspeeches.com/
* **cbspeeches.com = CBS Dataset v1.0** (Campiglio, Deyris, Romelli, Scalisi 2025, *Warning words in a warming world*, EER).
  Free Dropbox CSV: https://www.dropbox.com/scl/fi/n2tsmswnk4ymm3zz0wteg/CBS_dataset_v1.0.csv (686 MB; .rds/.dta versions also offered). Codebook: https://cbspeeches.com/CBSpeeches_Codebook.pdf
  * 35,487 speeches, 131 countries / 143 institutions, 1986-01 → **2023-12-29** (ends end-2023).
  * Fields: URL, PDF, Title, Subtitle, Date, Authorname, Role, Gender, CentralBank, Country (ISO3), text (English; non-English originals machine-translated with Microsoft Translator), text_original, Filename, Language, Source (BIS / CB websites / Archives).
* **BIS yearly zips** fill 2024-2026: https://www.bis.org/cbspeeches/download.htm → /pages/download-central-bankers-speeches/speeches-2024.zip, -2025.zip, -2026.zip (≈4.7 / 4.2 / 2.9 MB each; each holds one CSV).
  * Fields: url, title, description ("Speech by Mr X, Governor of the Bank of Korea, at ..."), date, text, author. **No institution/country column** → bank must be parsed from `description` (done with a regex on the "Governor of the X" clause; excludes hosts/venues; spot-checked).
  * BIS 2026 file ends **2026-09-28** (file dated 1 Oct 2026) → Oct–Dec 2026 not covered.
* Combined dataset saved: `em_speeches_2009_2026.parquet` (3,930 EM speeches, 2009-01 → 2026-09).

## 2. Speech counts per year (CBS ≤2023 + BIS 2024-2026), 15 country central banks
| ISO | 2009 | 2010 | 2011 | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026* | Total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| BRA | 2 | 0 | 1 | 0 | 3 | 0 | 1 | 0 | 0 | 0 | 2 | 1 | 3 | 12 | 8 | 1 | 1 | 0 | 35 |
| MEX | 2 | 19 | 29 | 24 | 24 | 36 | 30 | 27 | 21 | 19 | 24 | 11 | 23 | 13 | 19 | 0 | 3 | 0 | 324 |
| CHL | 21 | 22 | 28 | 18 | 12 | 15 | 10 | 14 | 12 | 6 | 9 | 10 | 7 | 18 | 19 | 9 | 5 | 4 | 239 |
| KOR | 5 | 18 | 13 | 19 | 12 | 9 | 7 | 5 | 7 | 10 | 7 | 3 | 3 | 15 | 4 | 3 | 6 | 5 | 151 |
| TWN | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| CHN | 9 | 8 | 1 | 0 | 2 | 1 | 2 | 1 | 3 | 5 | 5 | 27 | 26 | 11 | 11 | 3 | 4 | 4 | 123 |
| ZAF | 16 | 19 | 17 | 29 | 25 | 23 | 29 | 25 | 28 | 25 | 15 | 10 | 4 | 10 | 17 | 12 | 12 | 13 | 329 |
| MYS | 31 | 43 | 24 | 27 | 27 | 38 | 47 | 37 | 67 | 31 | 26 | 10 | 21 | 23 | 49 | 30 | 19 | 15 | 565 |
| TUR | 14 | 19 | 14 | 15 | 9 | 5 | 5 | 12 | 6 | 1 | 5 | 4 | 10 | 6 | 5 | 5 | 4 | 3 | 142 |
| THA | 23 | 27 | 37 | 33 | 29 | 25 | 22 | 21 | 28 | 16 | 16 | 5 | 18 | 14 | 13 | 4 | 4 | 2 | 337 |
| PER | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| IDN | 17 | 12 | 9 | 8 | 10 | 34 | 29 | 19 | 11 | 2 | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 0 | 156 |
| POL | 0 | 1 | 1 | 0 | 0 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 6 |
| PHL | 36 | 23 | 9 | 19 | 23 | 30 | 35 | 30 | 49 | 38 | 49 | 58 | 110 | 93 | 64 | 16 | 7 | 0 | 689 |
| IND | 47 | 71 | 94 | 98 | 91 | 59 | 49 | 43 | 21 | 13 | 23 | 12 | 24 | 35 | 42 | 59 | 31 | 22 | 834 |
| All | 223 | 282 | 277 | 290 | 267 | 277 | 266 | 234 | 253 | 166 | 182 | 152 | 250 | 252 | 251 | 143 | 97 | 68 | 3,930 |
\*2026 = Jan–Sep only.

Institution names as they appear: Central Bank of Brazil, Bank of Mexico, Central Bank of Chile, Bank of Korea, People's Bank of China, South African Reserve Bank, **Central Bank of Malaysia** (= Bank Negara Malaysia), Central Bank of the Republic of Turkey/Türkiye, Bank of Thailand, Bank Indonesia, National Bank of Poland, **Central Bank of the Philippines** (CBS) / **Bangko Sentral ng Pilipinas** (BIS), Reserve Bank of India.
**Taiwan (CBC) and Peru (BCRP) are absent from both sources** (0 speeches).

### Coverage of the monthly signal (Jan 2009 – Sep 2026 = 213 months)
| Country | ≥1 speech same month | ≥1 in same quarter | any speech in last 3m | last 6m | last 12m |
|---|---|---|---|---|---|
| IND | 92.5% | 100% | 100% | 100% | 100% |
| MYS | 82.6% | 98.6% | 97.7% | 99.5% | 99.5% |
| PHL | 80.8% | 94.4% | 94.4% | 97.7% | 100% |
| ZAF | 72.8% | 94.4% | 91.5% | 97.7% | 99.1% |
| MEX | 68.5% | 83.1% | 82.6% | 87.8% | 94.4% |
| THA | 66.7% | 88.7% | 92.0% | 99.1% | 100% |
| CHL | 64.3% | 94.4% | 96.2% | 99.1% | 99.1% |
| TUR | 47.9% | 91.5% | 92.0% | 97.7% | 100% |
| KOR | 46.0% | 80.3% | 81.7% | 98.1% | 100% |
| IDN | 37.6% | 59.2% | 59.6% | 72.3% | 88.7% |
| CHN | 31.9% | 59.2% | 62.9% | 79.8% | 91.1% |
| BRA | 12.7% | 31.0% | 30.0% | 45.5% | 67.1% |
| POL | 2.3% | 7.0% | 7.0% | 14.1% | 27.7% |
| TWN / PER | 0% | 0% | 0% | 0% | 0% |
Pooled over all 15 countries: **47% of country-months have ≥1 speech**.
Time pattern: counts fall after ~2017 for several banks (IDN 2018+, THA/MEX 2020+), and the BIS-only years 2024-26 are thin for MEX, BRA, IDN, POL, PHL (PHL 2026 = 0). Monthly coverage 2009-2017 vs 2018-2026-09: IDN 68%→7%, THA 83%→50%, TUR 58%→37%, MEX 81%→56%, but CHN 18%→47%.

## 3. Text and FinBERT
* Texts are full speech text; the `text` column is English for all (non-English originals machine-translated). Share of non-English originals (CBS part): MEX 64%, POL 50%, THA 50%, BRA 45%, CHL 36%, IDN 32%, TUR 29%, KOR 27%; IND, MYS, PHL, ZAF, CHN ≈ 0%.
* Length: median ≈ 2,100 words (IQR ≈ 1,400–3,100), mean ≈ 2,500; 0.3% under 300 words; none empty. → ≈ 5–6 FinBERT chunks of 512 tokens per speech; 3,930 speeches ≈ 25,700 chunks.
* **FinBERT CPU test** (ProsusAI/finbert, torch 2.15 CPU, 8 threads, batches of 8 chunks): **≈ 8.4 chunks/s** → all 3,930 speeches ≈ **0.85 h**; a few minutes for the 15-country subset if scored incrementally. Model download ≈ 440 MB, one-off. Feasible.
* Caveat: ProsusAI/finbert outputs **positive / negative / neutral** tone, **not hawkish / dovish**. For hawkish/dovish use a stance model trained on central-bank text, e.g. the FOMC-RoBERTa / "Trillion Dollar Words" (Shah et al. 2023, HF `gtfintechlab/fomc_communication`, labels dovish/hawkish/neutral) or the 25-central-bank 25k-sentence set (`gtfintechlab/all_annotated_sentences_25000`, incl. Central Bank of Chile). Both are CC BY-NC (fine for coursework). RoBERTa-large is slower than BERT-base: expect roughly 2-4x the FinBERT time (not tested). Sentence-level scoring multiplies chunks further.
* Loughran-McDonald master dictionary (free, sraf.nd.edu/loughranmcdonald-master-dictionary/, 1993-2025 csv) is a positive/negative/uncertainty lexicon, also **not hawkish/dovish**; it is fast (seconds).

## 4. Verdict
* **Monthly country tone is not feasible for the full 15-ETF universe.** Only 5 countries have ≥ ~65% of months with a speech (IND, MYS, PHL, ZAF, MEX); 8 have ≥ 50%. Overall 47%.
* **Drop:** TWN, PER (no data), POL (6 speeches), BRA (35 speeches, 13% monthly coverage). **Marginal:** IDN (collapses after 2017), CHN, TUR, KOR (<50% monthly).
  → Usable core ≈ 7–9 countries (IND, MYS, PHL, ZAF, MEX, THA, CHL + maybe KOR, TUR). That is a small cross-section for ranking top-3/4 (holding 4 of 7 is >half the universe).
* **Quarterly** tone is much better: 7 countries ≥ 83% of quarters, 9 ≥ 80%. So a **quarterly rebalance** or a "last available tone, decayed" signal is the realistic design.
* **Decayed last-tone approach:** with a 3-month look-back, 7 countries reach ≥ 92% (IND, MYS, PHL, CHL, TUR, THA, ZAF) and KOR 82%; 6-month: 9 countries ≥ 88% (IDN 72%). It works technically, but it is stale: a tone measured 1–5 months earlier predicts next month's return, which weakens any link and adds an extra parameter (decay rate) → must be pre-registered to avoid tuning.
* **Timing/look-ahead:** speech dates are known on the day; use speeches dated within month t to predict t+1 return (fine). Watch for BIS/CBS duplicates and translated-text noise.
* **Hawkish/dovish vs risk tone:** keep the two separate; FinBERT/LM give tone (pos/neg), stance needs the FOMC/CB-trained models.
* **Doable by Friday?** Technically yes for a *reduced-scope* version: data are downloaded; scoring ≈ 1 h CPU; the panel/backtest code from phases 1-3 can be reused (swap in a tone feature). Realistically ~2 days of work (data cleaning + institution mapping + scoring + signal construction + backtest + write-up), plus the professor expects an honest defense. The bigger issue is **statistical power**: ~7-9 countries, a sparse monthly signal, and the earlier phases already found no reliable cross-sectional edge. Recommendation: only pivot if Joao is happy with (a) a smaller country set, (b) quarterly or decayed signal, (c) framing as exploratory; otherwise keep the existing capstone and add speeches as a "future work" note.
