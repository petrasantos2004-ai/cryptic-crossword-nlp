"""Definition baseline on the new (post-cutoff) fifteensquared clues.
Also an oracle variant: for clues where the blogger underlined the definition, give the baseline
the true definition instead of guessing it from the first/last words."""
import json, os, re
from nlp import nlp_path
from nlp.data import load_split, norm
from nlp.baseline import DefinitionBaseline

d = load_split("random")
train_answers = {c["answer"] for c in d["train"]}
solver = DefinitionBaseline([c["soln_with_spaces"] for c in d["train"]], nlp_path)
new = [json.loads(l) for l in open(os.path.join(nlp_path, "new_clues_labeled.jsonl"))]
rows = []
for i, c in enumerate(new):
    lengths = [int(x) for x in re.findall(r"\d+", c["enum"])]
    ans = norm(c["answer_raw"])
    top = solver.solve(c["clue"], lengths, k=10)
    row = dict(clue=c["clue"], enum=c["enum"], answer=ans, source=c["source"], type=c["wordplay_suggested"],
               seen_in_guardian_train=ans in train_answers,
               pred=norm(top[0]) if top else "", top10=[norm(t) for t in top])
    gold = [g.strip(" ,.;:?!'\"").lower() for g in c.get("definition", []) if g.strip()]
    if gold:
        topg = solver.solve(c["clue"], lengths, k=10, spans=gold)
        row["pred_gold_def"] = norm(topg[0]) if topg else ""
        row["top10_gold_def"] = [norm(t) for t in topg]
    rows.append(row)
    if i % 200 == 0:
        print(i, flush=True)
json.dump(rows, open(os.path.join(nlp_path, "baseline_new.json"), "w"))
acc = sum(r["pred"] == r["answer"] for r in rows) / len(rows)
g = [r for r in rows if "pred_gold_def" in r]
print("new: acc", acc, "n", len(rows), "| gold-def subset n", len(g),
      "heuristic", sum(r["pred"] == r["answer"] for r in g) / len(g),
      "gold", sum(r["pred_gold_def"] == r["answer"] for r in g) / len(g),
      "| seen in train", sum(r["seen_in_guardian_train"] for r in rows) / len(rows))
