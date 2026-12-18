import sys, json, time, collections
sys.path.insert(0, sys.argv[1])
import config
print("USE_STUB in file:", config.USE_STUB, "| variant:", config.CHUNK_VARIANT_ACTIVE, "| method:", config.RETRIEVAL_METHOD)
import retrieval.stub as stub
print("STUB list_topics:", stub.list_topics())
config.USE_STUB = False
from retrieval import retriever as R
topics = R.list_topics(); print("REAL list_topics:", topics)
t=time.time(); res = R.retrieve("What is TF-IDF?", k=3); print("first call %.1fs"%(time.time()-t))
need = {"chunk_id":int,"source":str,"page":int,"topic":str,"text":str,"score":float}
ok = True
for r in res:
    for kk,tt in need.items():
        if kk not in r or not isinstance(r[kk], tt): ok=False; print("BAD FIELD", kk, type(r.get(kk)))
    print(" ", r["chunk_id"], r["source"], "p", r["page"], r["topic"], round(r["score"],2), "|", r["text"][:70].replace("\n"," "))
print("fields+types ok:", ok, "| extra keys:", set(res[0])-set(need))
for tp in topics:
    rr = R.retrieve("main idea", k=3, topic=tp)
    print("topic filter", tp, "->", len(rr), "all match:", all(x["topic"]==tp for x in rr))
print("lowercase topic:", len(R.retrieve("tokenization", 3, topic=topics[1].lower())))
print("unknown topic:", R.retrieve("x", 3, topic="Zzz"), "| k=0:", R.retrieve("x", 0))
print("k=10 len:", len(R.retrieve("word embeddings", 10)))
# chunk id compatibility: ids unique and equal to row positions in chunks file & meta
meta=[json.loads(l) for l in open(f"{sys.argv[1]}/data/index/faiss_meta_45_10.jsonl")]
chunks=[json.loads(l) for l in open(f"{sys.argv[1]}/data/processed/chunks_45_10.jsonl")]
print("meta rows", len(meta), "chunk rows", len(chunks), "| meta keys", sorted(meta[0])[:20])
print("chunk keys", sorted(chunks[0]))
cid=[m.get("chunk_id") for m in meta]; print("ids unique:", len(set(cid))==len(cid), "| ids==0..n-1:", cid==list(range(len(cid))))
print("ids match chunks file:", [c.get("chunk_id") for c in chunks]==cid)
print("topics in meta:", collections.Counter(m.get("topic") for m in meta))
# dense path
t=time.time()
try:
    d = R.retrieve_with("What is TF-IDF?", k=3, method="dense", model_key="bge")
    print("dense bge ok %.1fs"%(time.time()-t), [(x["chunk_id"],x["page"]) for x in d])
except Exception as e: print("dense error:", repr(e)[:300])
