# -*- coding: ascii -*-
"""Is the current ranker a good RETRIEVER? Reads a per-candidate table where
the TRUE curve is injected in the pool, reports:
  - rank of the true curve (and of the best truth-family member);
  - for K in {1,5,10,25,50}: retrieval ORACLE (min error in top-K by score)
    and shortlist mean error (mean error of top-K).
Usage: python analyze_ranker_retrieval.py <per_candidate.csv>
"""
import sys
import numpy as np
import pandas as pd

df = pd.read_csv(sys.argv[1])
KS = [1, 5, 10, 25, 50]
wells = df.well_id.unique()
truth_ranks, fam_ranks, npool = [], [], []
topk_min = {k: [] for k in KS}
topk_mean = {k: [] for k in KS}
has_kind = "kind" in df.columns
for w, g in df.groupby("well_id"):
    g = g.sort_values("score", ascending=False).reset_index(drop=True)
    g["r"] = np.arange(len(g))
    npool.append(len(g))
    if has_kind:
        tr = g[g.kind == "truth"]
        if len(tr):
            truth_ranks.append(int(tr.r.iloc[0]))
        fam = g[g.kind.isin(["truth", "micro"])]
        if len(fam):
            fam_ranks.append(int(fam.r.min()))
    for k in KS:
        top = g.head(k)
        topk_min[k].append(float(top.error_ft.min()))
        topk_mean[k].append(float(top.error_ft.mean()))

print("wells: %d | pool size ~%d candidates" % (len(wells), int(np.median(npool))))
if truth_ranks:
    print("\n== rank of the TRUE curve (0 = top-1) ==")
    tr = np.array(truth_ranks)
    print("  median %d | mean %.1f | top-1 %d/%d | top-5 %d | top-10 %d"
          % (int(np.median(tr)), tr.mean(), int((tr == 0).sum()), len(tr),
             int((tr < 5).sum()), int((tr < 10).sum())))
    fr = np.array(fam_ranks)
    print("  best truth-family member: median rank %d | top-1 %d/%d"
          % (int(np.median(fr)), int((fr == 0).sum()), len(fr)))
else:
    print("\n(no truth injected in this pool -- retrieval-only view)")

print("\n== top-K retrieval (avg over wells) ==")
print("  K     oracle-in-topK   shortlist-mean")
for k in KS:
    print("  %-4d  %-14.2f   %.2f"
          % (k, np.sqrt(np.mean(np.square(topk_min[k]))),
             np.sqrt(np.mean(np.square(topk_mean[k])))))
print("\n(oracle-in-topK = RMSE of the BEST curve the ranker puts in its top-K;")
print(" shortlist-mean = RMSE if you averaged the top-K)")
