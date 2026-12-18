import sys, time; sys.path.insert(0, sys.argv[1])
import config; config.USE_STUB=False
from retrieval import retriever as R
for mk in ["minilm","bge"]:
    t=time.time(); d=R.retrieve_with("What is TF-IDF?", k=3, method="dense", model_key=mk)
    print(mk, "%.1fs"%(time.time()-t), [(x["chunk_id"],x["page"],round(x["score"],3)) for x in d], flush=True)
