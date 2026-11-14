"""Builds report tables/figures from the result files in $NLP_HOME (or data/).
Writes notebooks/table.tex, notebooks/table_types.tex and notebooks/results.pdf."""
import json, os
from collections import Counter, defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nlp import nlp_path
from nlp.evaluate import bootstrap_ci, mcnemar
from nlp.data import norm

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
def P(name):
    """Result files live in the repo's data/ folder; fall back to $NLP_HOME."""
    f = os.path.join(DATA, name)
    return f if os.path.exists(f) else os.path.join(nlp_path, name)
def cell(hits):
    if hits is None or len(hits) == 0: return "--"
    a, lo, hi = bootstrap_ci(hits)
    return f"{100*a:.1f} {{\\scriptsize [{100*lo:.1f}, {100*hi:.1f}]}}"

rows = []  # (system, random, disjoint, new)
summary = {}
b = {s: json.load(open(P(f"baseline_{s}.json"))) for s in ["random", "disjoint"]}
bn = json.load(open(P("baseline_new.json")))
H = {s: np.array([norm(r["pred"]) == r["answer"] for r in b[s]]) for s in b}
H["new"] = np.array([r["pred"] == r["answer"] for r in bn])
T10 = {s: np.array([r["answer"] in r["top10"] for r in b[s]]) for s in b}
T10["new"] = np.array([r["answer"] in r["top10"] for r in bn])
rows.append(("Definition baseline, top-1", cell(H["random"]), cell(H["disjoint"]), cell(H["new"])))
rows.append(("Definition baseline, top-10", cell(T10["random"]), cell(T10["disjoint"]), cell(T10["new"])))
g = [r for r in bn if "pred_gold_def" in r]
summary["gold_n"] = len(g)
summary["gold_heur"] = bootstrap_ci([r["pred"] == r["answer"] for r in g])
summary["gold_gold"] = bootstrap_ci([r["pred_gold_def"] == r["answer"] for r in g])
summary["gold_mcnemar"] = mcnemar([r["pred_gold_def"] == r["answer"] for r in g], [r["pred"] == r["answer"] for r in g])
summary["seen"] = np.mean([r["seen_in_guardian_train"] for r in bn])

if os.path.exists(P("llm_pilot_qwen1.5b.json")):
    lp = json.load(open(P("llm_pilot_qwen1.5b.json")))
    hits = {k: np.array([r["pred"] == r["answer"] for r in v]) for k, v in lp.items()}
    rows.append(("Qwen2.5-1.5B zero-shot (pilot, $n$=100)", "--", cell(hits["disjoint"]), cell(hits["new"])))
    summary["pilot_len_err"] = {k: 1 - np.mean([r["len_ok"] for r in v]) for k, v in lp.items()}

if os.path.exists(P("t5_results.json")):
    t5 = json.load(open(P("t5_results.json")))
    for tr in ["random", "disjoint"]:
        rr = t5.get(f"train={tr}|test={tr}", []); rn = t5.get(f"train={tr}|test=new", [])
        for key, lab in [("top1", ""), ("top1_filtered", " + length filter")]:
            c_own = cell([r[key] == r["answer"] for r in rr]); c_new = cell([r[key] == r["answer"] for r in rn])
            rows.append((f"T5-base (train={tr}){lab}", c_own if tr == "random" else "--", c_own if tr == "disjoint" else "--", c_new))
if os.path.exists(P("llm_results.json")):
    llm = json.load(open(P("llm_results.json")))
    for mode, lab in [("zero", "zero-shot"), ("few", "few-shot"), ("cot", "step-by-step")]:
        rows.append((f"Qwen2.5-7B {lab}",) + tuple(cell([r["pred"] == r["answer"] for r in llm.get(f"qwen7b|{mode}|{t}", [])]) for t in ["random", "disjoint", "new"]))

with open(os.path.join(HERE, "table.tex"), "w") as f:
    f.write("\\begin{tabular}{lccc}\n\\toprule\nSolver & Random & Disjoint & New (2026) \\\\\n\\midrule\n")
    for r in rows: f.write(" & ".join(r) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

# accuracy of the definition baseline by suggested wordplay type on the new clues
by = defaultdict(list)
for r in bn: by[r["type"]].append(r["answer"] in r["top10"])
types = sorted(by, key=lambda t: -len(by[t]))
with open(os.path.join(HERE, "table_types.tex"), "w") as f:
    f.write("\\begin{tabular}{lrc}\n\\toprule\nSuggested type & $n$ & Baseline top-10 (\\%) \\\\\n\\midrule\n")
    for t in types: f.write(f"{t} & {len(by[t])} & {100*np.mean(by[t]):.1f} \\\\\n")
    f.write("\\bottomrule\n\\end{tabular}\n")

plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.1, 2.3))
ys = [100*np.mean(by[t]) for t in types]
cis = [bootstrap_ci(by[t]) for t in types]
ax.barh(types[::-1], ys[::-1], xerr=np.array([[100*(m-lo), 100*(hi-m)] for m, lo, hi in cis[::-1]]).T, color="#4c72b0", capsize=2)
ax.set_xlabel("Top-10 accuracy (%)")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig(os.path.join(HERE, "results.pdf")); plt.savefig(os.path.join(HERE, "results.png"), dpi=150)
json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in summary.items()}, open(os.path.join(HERE, "summary.json"), "w"), indent=1, default=float)
print(open(os.path.join(HERE, "table.tex")).read()); print(json.dumps(summary, default=float, indent=1))
