"""tone_scoring.py - builds the speech table and scores every speech's tone.
Plain-English summary:
  1. build_speeches(): reads the two speech sources (CBS dataset up to Dec 2023 + BIS yearly files 2024-2026),
     keeps only speeches given by the 9 study central banks, and records date, speaker role and full English text.
  2. score_finbert(): FinBERT (ProsusAI/finbert) reads each speech in 510-token chunks; for each chunk it gives
     P(positive), P(negative), P(neutral). Net tone of a speech = average over chunks of P(pos) - P(neg).
  3. score_lm(): Loughran-McDonald dictionary: count positive and negative finance words; net tone = (pos-neg)/(pos+neg).
  4. score_hawk(): (secondary) FOMC-RoBERTa hawkish/dovish classifier applied to monetary-policy sentences.
Scores are cached in data/cache/*.parquet so the notebook can skip this slow step (RUN_SCORING = False).
"""
import os, re, io, time, zipfile
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
COUNTRIES = ["IND", "MYS", "PHL", "ZAF", "MEX", "THA", "CHL", "TUR", "KOR"]
# How each central bank is written in the BIS "description" field (BIS 2024-2026 files have no country column)
BIS_BANK_REGEX = {"IND": r"Reserve Bank of India", "MYS": r"Bank Negara Malaysia|Central Bank of Malaysia",
                  "PHL": r"Bangko Sentral|central bank of the Philippines", "ZAF": r"South African Reserve Bank",
                  "MEX": r"Bank of Mexico|Banco de M", "THA": r"Bank of Thailand", "CHL": r"Central Bank of Chile",
                  "TUR": r"Central Bank of the Republic of T", "KOR": r"Bank of Korea"}
CBS_CSV = os.path.join(HERE, "CBS_dataset_v1.0.csv")
CBS_URL = "https://www.dropbox.com/scl/fi/n2tsmswnk4ymm3zz0wteg/CBS_dataset_v1.0.csv?rlkey=sdxk6b9xpid0xe7w7s4nm6s87&dl=1"
BIS_ZIP = "https://www.bis.org/pages/download-central-bankers-speeches/speeches-{y}.zip"

def _speaker_institution(desc):
    """From 'Speech by Mr X, Deputy Governor of the Bank of Korea, at ...' return ('Deputy Governor', 'Bank of Korea')."""
    s = re.split(r",\s+(?:at|on|to|during|for|in|hosted|organised|held|delivered|presented|remarks|before)\b", str(desc), maxsplit=1)[0]
    m = re.search(r"((?:Senior |First |Second |Third )?(?:Deputy )?(?:Assistant )?Governor|Chair(?:man|woman|person)?|Deputy|Director|President|Member)[^,]*? of (?:the )?(.+)$", s)
    return (m.group(1), m.group(2).strip().rstrip(".")) if m else ("", "")

def build_speeches():
    """One row per speech: id, country, date, role, is_governor, source, language, text."""
    if not os.path.exists(CBS_CSV):
        import urllib.request; urllib.request.urlretrieve(CBS_URL, CBS_CSV)       # 686 MB, free (cbspeeches.com)
    cbs = pd.read_csv(CBS_CSV, usecols=["Date", "Title", "Authorname", "Role", "CentralBank", "Country", "text", "Language", "Source", "Filename"],
                      low_memory=False)
    cbs = cbs[cbs.Country.isin(COUNTRIES)].copy()
    cbs["date"] = pd.to_datetime(cbs.Date, errors="coerce")
    cbs = cbs.rename(columns={"Country": "country", "Title": "title", "Authorname": "speaker", "Role": "role", "Language": "orig_language"})
    cbs["is_governor"] = cbs.role.eq("Governor")
    cbs["source"] = "CBS(" + cbs.Source.astype(str) + ")"
    cbs["id"] = "cbs_" + cbs.Filename.astype(str)
    parts = []
    for y in (2024, 2025, 2026):
        f = os.path.join(HERE, "bis", f"speeches-{y}.zip")
        if not os.path.exists(f):
            import urllib.request; urllib.request.urlretrieve(BIS_ZIP.format(y=y), f)
        with zipfile.ZipFile(f) as z:
            parts.append(pd.read_csv(z.open(z.namelist()[0]), encoding_errors="replace"))
    bis = pd.concat(parts, ignore_index=True)
    bis["date"] = pd.to_datetime(bis["date"], errors="coerce")
    ri = bis.description.map(_speaker_institution)
    bis["role"], bis["inst"] = ri.str[0], ri.str[1]
    bis["country"] = None
    for c, rx in BIS_BANK_REGEX.items():                   # match on the SPEAKER's institution only (not venue / host)
        bis.loc[bis.country.isna() & bis.inst.str.contains(rx, case=False, regex=True), "country"] = c
    bis = bis[bis.country.notna()].copy()
    bis["is_governor"] = bis.role.str.strip().eq("Governor")
    bis["source"], bis["orig_language"], bis["speaker"] = "BIS", "English", bis["author"]
    bis["id"] = "bis_" + bis.url.str.extract(r"/(r\w+)\.htm")[0].fillna(pd.Series(bis.index.astype(str), index=bis.index))
    keep = ["id", "country", "date", "title", "speaker", "role", "is_governor", "source", "orig_language", "text"]
    sp = pd.concat([cbs[keep], bis[keep]], ignore_index=True)
    sp = sp[(sp.date >= "2009-01-01") & sp.text.notna() & (sp.text.str.len() > 500)]
    sp = sp.drop_duplicates(subset=["country", "date", "text"]).sort_values(["date", "country"]).reset_index(drop=True)
    sp["n_words"] = sp.text.str.split().str.len()
    return sp

def score_finbert(sp, batch=8, threads=8, log_every=200):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(threads); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    mod = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
    lab = {v.lower(): k for k, v in mod.config.id2label.items()}         # {'positive':0,'negative':1,'neutral':2}
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, r in enumerate(sp.itertuples()):
            ids = tok(r.text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
            chunks = [ids[j:j + 510] for j in range(0, len(ids), 510)]
            probs = []
            for j in range(0, len(chunks), batch):
                enc = tok.pad({"input_ids": [[tok.cls_token_id] + c + [tok.sep_token_id] for c in chunks[j:j + batch]]}, return_tensors="pt")
                probs.append(torch.softmax(mod(**enc).logits, -1))
            p = torch.cat(probs).numpy()
            out.append(dict(id=r.id, fb_pos=p[:, lab["positive"]].mean(), fb_neg=p[:, lab["negative"]].mean(), fb_neu=p[:, lab["neutral"]].mean(),
                            fb_net=(p[:, lab["positive"]] - p[:, lab["negative"]]).mean(), fb_chunks=len(chunks)))
            if i % log_every == 0:
                print(f"finbert {i}/{len(sp)}  {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(out)

LM_URL_PAGE = "https://sraf.nd.edu/loughranmcdonald-master-dictionary/"
def load_lm(path):
    lm = pd.read_csv(path)
    pos = set(lm.loc[lm["Positive"] > 0, "Word"].str.lower()); neg = set(lm.loc[lm["Negative"] > 0, "Word"].str.lower())
    unc = set(lm.loc[lm["Uncertainty"] > 0, "Word"].str.lower())
    return pos, neg, unc

def score_lm(sp, lm_path):
    pos, neg, unc = load_lm(lm_path)
    rows = []
    for r in sp.itertuples():
        w = re.findall(r"[a-z]+", r.text.lower())
        npos = sum(x in pos for x in w); nneg = sum(x in neg for x in w); nunc = sum(x in unc for x in w)
        rows.append(dict(id=r.id, lm_pos=npos, lm_neg=nneg, lm_unc=nunc, lm_words=len(w),
                         lm_net=(npos - nneg) / (npos + nneg) if npos + nneg else 0.0))
    return pd.DataFrame(rows)

HAWK_KEYS = re.compile(r"\b(inflation|interest rate|policy rate|monetary policy|price stability|tighten|easing|rate cut|rate hike|repo rate|overnight rate)", re.I)
def score_hawk(sp, model="gtfintechlab/FOMC-RoBERTa", batch=32, threads=8, max_sent=40):
    """Secondary/exploratory: hawkish(+1) / dovish(-1) / neutral(0) on monetary-policy sentences (max 40 per speech).
    Licence: CC BY-NC 4.0 (academic, non-commercial use)."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    torch.set_num_threads(threads)
    tok = AutoTokenizer.from_pretrained(model); mod = AutoModelForSequenceClassification.from_pretrained(model).eval()
    id2 = {k: v.lower() for k, v in mod.config.id2label.items()}            # LABEL_0 dovish, LABEL_1 hawkish, LABEL_2 neutral
    sign = {k: (-1 if v in ("label_0", "dovish") else 1 if v in ("label_1", "hawkish") else 0) for k, v in id2.items()}
    out, t0 = [], time.time()
    with torch.no_grad():
        for i, r in enumerate(sp.itertuples()):
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r.text) if 20 < len(s) < 600 and HAWK_KEYS.search(s)][:max_sent]
            if not sents:
                out.append(dict(id=r.id, hawk_net=np.nan, hawk_n=0)); continue
            preds = []
            for j in range(0, len(sents), batch):
                enc = tok(sents[j:j + batch], padding=True, truncation=True, max_length=128, return_tensors="pt")
                preds += mod(**enc).logits.argmax(-1).tolist()
            s = np.array([sign[p] for p in preds])
            out.append(dict(id=r.id, hawk_net=s.mean(), hawk_share=(s == 1).mean(), dove_share=(s == -1).mean(), hawk_n=len(s)))
            if i % 200 == 0:
                print(f"hawk {i}/{len(sp)} {time.time()-t0:.0f}s", flush=True)
    return pd.DataFrame(out)

if __name__ == "__main__":
    import sys
    C = os.path.join(HERE, "data", "cache"); os.makedirs(C, exist_ok=True)
    sp = build_speeches(); sp.to_parquet(os.path.join(C, "speeches.parquet"), index=False)
    print("speeches:", len(sp), sp.groupby("country").size().to_dict(), flush=True)
    if "finbert" in sys.argv:
        score_finbert(sp).to_parquet(os.path.join(C, "scores_finbert.parquet"), index=False); print("finbert done", flush=True)
    if "hawk" in sys.argv:
        score_hawk(sp).to_parquet(os.path.join(C, "scores_hawk.parquet"), index=False); print("hawk done", flush=True)
