"""Generates notebooks/Colab_T5_long.ipynb: T5-base trained for up to 10 epochs on ONE split, evaluated
after every epoch (validation sample, its own test sample, and the new clues). Results are printed
after each epoch, so if Colab disconnects, the epochs already finished are not lost.
Model selection follows the proposal: report test accuracy at the epoch with the best validation accuracy."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = json.load(open(os.path.join(HERE, "eval_sample_idx.json")))
NEW = [json.loads(l) for l in open(os.path.join(HERE, "..", "data", "new_clues_labeled.jsonl"))]
NEW = [{k: c[k] for k in ["clue", "enum", "answer_raw"]} for c in NEW]

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# T5-base, longer training (up to 10 epochs) with evaluation after every epoch

Set `TRAIN_SPLIT` below, then **Runtime → Run all** on a **T4 GPU**. About 15–17 min per epoch.
After each epoch it prints validation and test accuracy, so partial runs are still usable.
""")
code("""
TRAIN_SPLIT = "disjoint"   # "disjoint" or "random"
EPOCHS = 10
N_VAL = 500
""")
code("!pip -q install -U transformers accelerate sentencepiece datasets")
code("SAMPLE = " + json.dumps(SAMPLE))
code("NEW_RAW = " + json.dumps(NEW, ensure_ascii=False))
code(r'''
import io, json, random, re, time, zipfile, requests, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments, TrainerCallback
from datasets import Dataset
def norm(a): return re.sub(r"[^a-z]", "", (a or "").lower())
def pattern(p): return tuple(len(norm(w)) for w in re.split(r"[\s\-]+", p) if norm(w))
def boot(h, n=1000):
    h = np.asarray(h, float); m = np.random.default_rng(0).choice(h, (n, len(h))).mean(1)
    return h.mean(), np.quantile(m, .025), np.quantile(m, .975)
def cell(h):
    a, lo, hi = boot(h); return f"{100*a:.1f} {{\\scriptsize [{100*lo:.1f}, {100*hi:.1f}]}}"
name = {"random": "naive_random", "disjoint": "disjoint"}[TRAIN_SPLIT]
z = zipfile.ZipFile(io.BytesIO(requests.get(f"https://raw.githubusercontent.com/jsrozner/decrypt/main/data/{name}.json.zip").content))
D = json.loads(z.read([m for m in z.namelist() if m.endswith(".json")][0]))
for part in D.values():
    for c in part: c["enum"] = "(" + ",".join(map(str, c["lengths"])) + ")"; c["answer"] = norm(c["soln"])
by = {c["idx"]: c for c in D["test"]}
TEST = [by[i] for i in SAMPLE[TRAIN_SPLIT]]
VAL = random.Random(1).sample(D["val"], N_VAL)
NEW = []
for c in NEW_RAW:
    c = dict(c); c["lengths"] = [int(x) for x in re.findall(r"\d+", c["enum"])]; c["answer"] = norm(c["answer_raw"]); NEW.append(c)
print(len(D["train"]), "train |", len(VAL), "val |", len(TEST), "test |", len(NEW), "new | GPU:", torch.cuda.is_available())
''')
code(r'''
tok = AutoTokenizer.from_pretrained("t5-base")
model = AutoModelForSeq2SeqLM.from_pretrained("t5-base")
def to_ds(clues):
    ds = Dataset.from_dict({"src": [f"{c['clue']} {c['enum']}" for c in clues], "tgt": [c["soln_with_spaces"] for c in clues]})
    def f(b):
        x = tok(b["src"], max_length=64, truncation=True)
        x["labels"] = tok(text_target=b["tgt"], max_length=16, truncation=True)["input_ids"]
        return x
    return ds.map(f, batched=True, remove_columns=["src", "tgt"])
def evaluate(m, clues, k=10, bs=48):
    m.eval(); rows = []
    for i in range(0, len(clues), bs):
        b = clues[i:i+bs]
        enc = tok([f"{c['clue']} {c['enum']}" for c in b], return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
        with torch.no_grad():
            g = m.generate(**enc, num_beams=k, num_return_sequences=k, max_length=16)
        txt = tok.batch_decode(g, skip_special_tokens=True)
        for j, c in enumerate(b):
            cands = txt[j*k:(j+1)*k]; fit = [x for x in cands if pattern(x) == tuple(c["lengths"])]
            rows.append({"answer": c["answer"], "top1": norm(cands[0]), "top1_filtered": norm(fit[0]) if fit else norm(cands[0]),
                         "top10": [norm(x) for x in cands]})
    m.train(); return rows
LOG = []
class EvalEachEpoch(TrainerCallback):
    def on_epoch_end(self, args, state, control, model=None, **kw):
        t0 = time.time(); ep = round(state.epoch)
        res = {"epoch": ep, "val": evaluate(model, VAL), "test": evaluate(model, TEST), "new": evaluate(model, NEW)}
        LOG.append(res)
        acc = {s: (np.mean([r["top1"] == r["answer"] for r in res[s]]), np.mean([r["top1_filtered"] == r["answer"] for r in res[s]]),
                   np.mean([r["answer"] in r["top10"] for r in res[s]])) for s in ["val", "test", "new"]}
        print(f"epoch {ep}: " + " | ".join(f"{s} top1={a[0]:.3f} filt={a[1]:.3f} top10={a[2]:.3f}" for s, a in acc.items())
              + f"  (eval {(time.time()-t0)/60:.1f} min)", flush=True)
        json.dump(LOG, open(f"t5_long_{TRAIN_SPLIT}.json", "w"))
args = Seq2SeqTrainingArguments(output_dir="t5_long", per_device_train_batch_size=32, learning_rate=3e-4, num_train_epochs=EPOCHS,
                                optim="adamw_torch", save_strategy="no", logging_steps=1000, report_to=[], disable_tqdm=True)
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=to_ds(D["train"]),
                         data_collator=DataCollatorForSeq2Seq(tok, model=model), callbacks=[EvalEachEpoch()])
trainer.train()
''')
code(r'''
# best epoch by validation accuracy (with length filter), then its test and new-clue rows for the table
best = max(LOG, key=lambda r: np.mean([x["top1_filtered"] == x["answer"] for x in r["val"]]))
print("best epoch by validation:", best["epoch"])
for key, lab in [("top1", ""), ("top1_filtered", " + length filter")]:
    own = cell([r[key] == r["answer"] for r in best["test"]]); new = cell([r[key] == r["answer"] for r in best["new"]])
    print(f"T5-base (train={TRAIN_SPLIT}, {best['epoch']} ep){lab} & " + (own if TRAIN_SPLIT == "random" else "--") + " & "
          + (own if TRAIN_SPLIT == "disjoint" else "--") + " & " + new + r" \\")
from google.colab import files
files.download(f"t5_long_{TRAIN_SPLIT}.json")
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(os.path.join(HERE, "Colab_T5_long.ipynb"), "w"), indent=1, ensure_ascii=False)
print("wrote notebooks/Colab_T5_long.ipynb")
