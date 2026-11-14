"""Generates notebooks/Colab_T5_and_LLM.ipynb (python notebooks/make_colab.py).

The evaluation sample indices and the new clues are embedded in the notebook, so it needs no
uploads: open it in Colab, choose a T4 GPU, Run all."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SAMPLE = json.load(open(os.path.join(HERE, "eval_sample_idx.json")))
NEW = [json.loads(l) for l in open(os.path.join(HERE, "..", "data", "new_clues_labeled.jsonl"))]
NEW = [{k: c[k] for k in ["clue", "enum", "answer_raw", "source", "date", "wordplay_suggested"]} for c in NEW]

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n")})

md("""
# Cryptic clues: fine-tuned T5 and a prompted open LLM (free Colab T4)

**Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**. No uploads needed: the evaluation
sample and the 1,424 new clues are built into the notebook. Rough timing on a T4: T5 ≈ 1 h, LLM ≈ 45 min.
Each part prints LaTeX table rows at the end and downloads a results JSON (put it in the repo's `data/`).
""")
code("""
SMOKE = False      # True = tiny models and a few clues, to test the pipeline quickly
RUN_T5 = True
RUN_LLM = True
""")
code("""
!pip -q install -U transformers accelerate bitsandbytes sentencepiece datasets
""")
code("SAMPLE = " + json.dumps(SAMPLE))
code("NEW_RAW = " + json.dumps(NEW, ensure_ascii=False))
code(r'''
import io, json, random, re, time, zipfile, requests, numpy as np, torch
def norm(a): return re.sub(r"[^a-z]", "", (a or "").lower())
def enum_str(l): return "(" + ",".join(map(str, l)) + ")"
def pattern(p): return tuple(len(norm(w)) for w in re.split(r"[\s\-]+", p) if norm(w))
def boot(h, n=1000, seed=0):
    h = np.asarray(h, float); m = np.random.default_rng(seed).choice(h, (n, len(h))).mean(1)
    return h.mean(), np.quantile(m, .025), np.quantile(m, .975)
def cell(h):
    if len(h) == 0: return "--"
    a, lo, hi = boot(h); return f"{100*a:.1f} {{\\scriptsize [{100*lo:.1f}, {100*hi:.1f}]}}"

def load_split(name):
    url = f"https://raw.githubusercontent.com/jsrozner/decrypt/main/data/{name}.json.zip"
    z = zipfile.ZipFile(io.BytesIO(requests.get(url).content))
    d = json.loads(z.read([m for m in z.namelist() if m.endswith(".json")][0]))
    for part in d.values():
        for c in part: c["enum"] = enum_str(c["lengths"]); c["answer"] = norm(c["soln"])
    return d

DATA = {"random": load_split("naive_random"), "disjoint": load_split("disjoint")}
TEST = {}
for s in DATA:
    by = {c["idx"]: c for c in DATA[s]["test"]}
    TEST[s] = [by[i] for i in SAMPLE[s]]
NEW = []
for c in NEW_RAW:
    c = dict(c); c["lengths"] = [int(x) for x in re.findall(r"\d+", c["enum"])]; c["answer"] = norm(c["answer_raw"]); NEW.append(c)
if SMOKE:
    for s in DATA: DATA[s]["train"] = DATA[s]["train"][:200]; TEST[s] = TEST[s][:8]
    NEW = NEW[:8]
print({s: len(v) for s, v in TEST.items()}, "new:", len(NEW), "| GPU:", torch.cuda.is_available())
DEV = "cuda" if torch.cuda.is_available() else "cpu"
''')
md("## Part 1: fine-tuned T5-base (trained on the random split, then on the disjoint split)")
code(r'''
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments
from datasets import Dataset
T5_NAME = "t5-small" if SMOKE else "t5-base"
EPOCHS = 1 if SMOKE else 3          # proposal: up to 10; 3 for the milestone
T5_RESULTS, T5_ROWS = {}, []
if RUN_T5:
    tok = AutoTokenizer.from_pretrained(T5_NAME)
    def to_ds(clues):
        ds = Dataset.from_dict({"src": [f"{c['clue']} {c['enum']}" for c in clues], "tgt": [c["soln_with_spaces"] for c in clues]})
        def f(b):
            x = tok(b["src"], max_length=64, truncation=True)
            x["labels"] = tok(text_target=b["tgt"], max_length=16, truncation=True)["input_ids"]
            return x
        return ds.map(f, batched=True, remove_columns=["src", "tgt"])
    def t5_predict(model, clues, k=10, bs=32):
        model.eval(); out = []
        for i in range(0, len(clues), bs):
            b = clues[i:i+bs]
            enc = tok([f"{c['clue']} {c['enum']}" for c in b], return_tensors="pt", padding=True, truncation=True, max_length=64).to(DEV)
            with torch.no_grad():
                g = model.generate(**enc, num_beams=k, num_return_sequences=k, max_length=16)
            txt = tok.batch_decode(g, skip_special_tokens=True)
            out += [txt[j*k:(j+1)*k] for j in range(len(b))]
        return out
    for train_split in ["random", "disjoint"]:
        t0 = time.time()
        model = AutoModelForSeq2SeqLM.from_pretrained(T5_NAME)
        args = Seq2SeqTrainingArguments(output_dir=f"t5_{train_split}", per_device_train_batch_size=32, learning_rate=3e-4,
            num_train_epochs=EPOCHS, optim="adamw_torch", save_strategy="no", logging_steps=500, report_to=[])
        Seq2SeqTrainer(model=model, args=args, train_dataset=to_ds(DATA[train_split]["train"]),
                       data_collator=DataCollatorForSeq2Seq(tok, model=model)).train()
        for test_name, clues in [(train_split, TEST[train_split]), ("new", NEW)]:
            rows = []
            for c, cands in zip(clues, t5_predict(model, clues)):
                fit = [x for x in cands if pattern(x) == tuple(c["lengths"])]
                rows.append({"answer": c["answer"], "top1": norm(cands[0]),
                             "top1_filtered": norm(fit[0]) if fit else norm(cands[0]), "top10": [norm(x) for x in cands]})
            T5_RESULTS[f"train={train_split}|test={test_name}"] = rows
        own, new = T5_RESULTS[f"train={train_split}|test={train_split}"], T5_RESULTS[f"train={train_split}|test=new"]
        for key, lab in [("top1", ""), ("top1_filtered", " + length filter")]:
            h_own = [r[key] == r["answer"] for r in own]; h_new = [r[key] == r["answer"] for r in new]
            T5_ROWS.append(f"T5-base (train={train_split}){lab} & " + (cell(h_own) if train_split == "random" else "--") + " & "
                           + (cell(h_own) if train_split == "disjoint" else "--") + " & " + cell(h_new) + r" \\")
        t10 = np.mean([r["answer"] in r["top10"] for r in own])
        print(f"train={train_split}: top10 on own test = {t10:.3f}  ({(time.time()-t0)/60:.1f} min)")
        del model; torch.cuda.empty_cache()
    json.dump(T5_RESULTS, open("t5_results.json", "w"))
    print("\n".join(T5_ROWS))
''')
md("## Part 2: prompted open LLM (Qwen2.5-7B-Instruct in 4-bit), three prompts")
code(r'''
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
LLM_NAME = "Qwen/Qwen2.5-0.5B-Instruct" if SMOKE else "Qwen/Qwen2.5-7B-Instruct"
N_LLM = 8 if SMOKE else 300      # clues per test set (step-by-step is slow on a T4)
LLM_RESULTS, LLM_ROWS = {}, []
SYSTEM = "You are an expert solver of British cryptic crosswords."
FEW = [  # five hand-written clues, one per common wordplay type (none come from the test data)
 ("Broken heart leads to planet (5)", "EARTH", "Definition 'planet'; anagram (broken) of HEART."),
 ("Floor covering: vehicle and favourite animal (6)", "CARPET", "Definition 'floor covering'; charade CAR (vehicle) + PET (favourite animal)."),
 ("Food bad, holding about (5)", "BREAD", "Definition 'food'; container: RE (about) inside BAD."),
 ("Hot drink found in some stealth (3)", "TEA", "Definition 'hot drink'; hidden in s(TEA)lth."),
 ("Fish for the bottom (4)", "SOLE", "Double definition: a fish, and the bottom of a foot."),
]
if RUN_LLM:
    ltok = AutoTokenizer.from_pretrained(LLM_NAME); ltok.padding_side = "left"
    kw = {} if SMOKE else {"quantization_config": BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)}
    llm = AutoModelForCausalLM.from_pretrained(LLM_NAME, device_map="auto" if DEV == "cuda" else None, **kw)
    def prompt(c, mode):
        q = f"Clue: {c['clue']} {c['enum']}"
        if mode == "zero":
            u = q + "\nReply with the answer only, in capitals, nothing else."
        elif mode == "few":
            ex = "\n\n".join(f"Clue: {cl}\nExplanation: {e}\nANSWER: {a}" for cl, a, e in FEW)
            u = f"Here are solved examples.\n\n{ex}\n\nNow solve this one. Give a one-line explanation and then the answer on a line starting with ANSWER:\n{q}"
        else:
            u = (q + "\nWork step by step: (1) identify the definition, at the start or end of the clue; "
                 "(2) explain the wordplay; (3) check the letter count against the enumeration; "
                 "(4) finish with the answer alone on the last line, written as ANSWER: followed by your answer in capitals")
        return ltok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}],
                                        tokenize=False, add_generation_prompt=True)
    def extract(text):
        m = re.findall(r"(?i)answer\**:\s*\**\s*([A-Za-z][A-Za-z \-']*)", text)
        if m: return m[-1].strip()
        lines = [l.strip(" *") for l in text.strip().split("\n") if l.strip()]
        return lines[-1] if lines else ""
    def run(clues, mode, bs=16):
        max_new = {"zero": 12, "few": 60, "cot": 256}[mode]; outs = []
        for i in range(0, len(clues), bs):
            enc = ltok([prompt(c, mode) for c in clues[i:i+bs]], return_tensors="pt", padding=True).to(llm.device)
            with torch.no_grad():
                g = llm.generate(**enc, max_new_tokens=max_new, do_sample=False)   # greedy = temperature 0
            outs += ltok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs
    for mode, lab in [("zero", "zero-shot"), ("few", "few-shot"), ("cot", "step-by-step")]:
        cells_ = []
        for test_name in ["random", "disjoint", "new"]:
            t0 = time.time()
            clues = (TEST[test_name] if test_name != "new" else random.Random(0).sample(NEW, min(N_LLM, len(NEW))))[:N_LLM]
            rows = []
            for c, r in zip(clues, run(clues, mode)):
                a = extract(r)
                rows.append({"answer": c["answer"], "pred": norm(a), "len_ok": len(norm(a)) == sum(c["lengths"]),
                             "raw": r[-400:], "type": c.get("wordplay_suggested", "")})
            LLM_RESULTS[f"qwen7b|{mode}|{test_name}"] = rows
            cells_.append(cell([x["pred"] == x["answer"] for x in rows]))
            print(f"{lab:12s} {test_name:8s} acc={np.mean([x['pred']==x['answer'] for x in rows]):.3f} "
                  f"length-errors={1-np.mean([x['len_ok'] for x in rows]):.3f} ({(time.time()-t0)/60:.1f} min)")
            json.dump(LLM_RESULTS, open("llm_results.json", "w"))
        LLM_ROWS.append(f"Qwen2.5-7B {lab} & " + " & ".join(cells_) + r" \\")
    print("\n".join(LLM_ROWS))
''')
md("## Results")
code(r'''
print("TABLE ROWS (paste into notebooks/table.tex):")
print("\n".join(T5_ROWS + LLM_ROWS))
try:
    from google.colab import files
    for f in ["t5_results.json", "llm_results.json"]:
        if os.path.exists(f): files.download(f)
except Exception as e:
    print("download skipped:", e)
''')

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open(os.path.join(HERE, "Colab_T5_and_LLM.ipynb"), "w"), indent=1, ensure_ascii=False)
print("wrote notebooks/Colab_T5_and_LLM.ipynb")
