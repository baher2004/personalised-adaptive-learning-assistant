import sys, json, pandas as pd; sys.path.insert(0, sys.argv[1])
import config; config.USE_STUB=False
from retrieval import retriever as R
df = pd.read_csv(f"{sys.argv[1]}/eval/eval_set.csv")
print(df.columns.tolist(), len(df))
def run(sub):
    accs, rrs = [], []
    for _, q in sub.iterrows():
        res = R.retrieve(q["question"], k=50)
        pages=[]
        for r in res:
            key=(r["source"], r["page"])
            if key not in pages: pages.append(key)
        golds={(g[0],int(g[1])) for g in json.loads(q["gold_pages"])}
        ranks=[i+1 for i,p in enumerate(pages) if p in golds]; rank=ranks[0] if ranks else None
        accs.append(rank is not None and rank<=3); rrs.append(1/rank if rank else 0)
    return sum(accs)/len(accs), sum(rrs)/len(rrs)
split_col=[c for c in df.columns if "split" in c][0]
for s in ["tuning","test"]:
    a,m=run(df[df[split_col]==s]); print(s, "acc@3=%.2f MRR=%.4f"%(a,m))
