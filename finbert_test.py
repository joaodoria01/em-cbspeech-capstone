import time, torch, pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
torch.set_num_threads(8)
t0=time.time()
tok=AutoTokenizer.from_pretrained("ProsusAI/finbert"); mod=AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert").eval()
print("load s",round(time.time()-t0,1), mod.config.id2label)
d=pd.read_parquet('em_speeches_2009_2026.parquet')
d=d[d.text.notna()]
samp=d.sample(6,random_state=1)
MAXC=510
def chunks(text):
    ids=tok(text,add_special_tokens=False,truncation=False,verbose=False)['input_ids']
    return [ids[i:i+MAXC] for i in range(0,len(ids),MAXC)]
tot_chunks=0; t1=time.time()
res=[]
with torch.no_grad():
    for _,r in samp.iterrows():
        ch=chunks(r.text); tot_chunks+=len(ch)
        ps=[]
        for i in range(0,len(ch),8):
            batch=[[tok.cls_token_id]+c+[tok.sep_token_id] for c in ch[i:i+8]]
            enc=tok.pad({'input_ids':batch},return_tensors='pt')
            p=torch.softmax(mod(**enc).logits,-1); ps.append(p)
        p=torch.cat(ps).mean(0); res.append((r.Country,len(ch),[round(x,3) for x in p.tolist()]))
el=time.time()-t1
for x in res: print(x)
print("labels",mod.config.id2label)
print(f"6 speeches, {tot_chunks} chunks, {el:.1f}s -> {tot_chunks/el:.2f} chunks/s")
tot=sum(len(chunks(t)) for t in d.text)
print("total chunks all", len(d), "speeches:", tot)
print(f"estimated hours (8 threads): {tot/(tot_chunks/el)/3600:.2f}")
