"""Run the definition baseline on samples of the random and disjoint test splits.
Usage: python notebooks/run_baseline.py [n_per_split]"""
import json, os, sys, random
import numpy as np
from nlp import nlp_path
from nlp.data import load_split, norm
from nlp.baseline import DefinitionBaseline

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
out = {}
for split in ["random", "disjoint"]:
    d = load_split(split)
    solver = DefinitionBaseline([c["soln_with_spaces"] for c in d["train"]], nlp_path)
    test = random.Random(0).sample(d["test"], N)
    rows = []
    for i, c in enumerate(test):
        top = solver.solve(c["clue"], c["lengths"], k=10)
        rows.append(dict(clue=c["clue"], enum=c["enum"], answer=c["answer"], pred=top[0] if top else "",
                         top10=[norm(t) for t in top]))
        if i % 200 == 0: print(split, i, flush=True)
    out[split] = rows
    json.dump(rows, open(os.path.join(nlp_path, f"baseline_{split}.json"), "w"))
    acc = np.mean([norm(r["pred"]) == r["answer"] for r in rows]); t10 = np.mean([r["answer"] in r["top10"] for r in rows])
    print(split, "acc", acc, "top10", t10, flush=True)
