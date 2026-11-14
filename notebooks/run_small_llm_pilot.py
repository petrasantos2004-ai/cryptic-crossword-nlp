"""CPU pilot: zero-shot Qwen2.5-1.5B-Instruct on 100 disjoint-test clues and 100 new clues.
The full LLM experiments (7B model, three prompts) run in Colab_T5_and_LLM.ipynb."""
import json, os, random, re, sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from nlp import nlp_path
from nlp.data import load_split, norm

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
NAME = "Qwen/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(NAME); tok.padding_side = "left"
torch.set_num_threads(os.cpu_count())

def ask(c):
    msgs = [{"role": "system", "content": "You are an expert solver of British cryptic crosswords."},
            {"role": "user", "content": f"Clue: {c['clue']} {c['enum']}\nReply with the answer only, in capitals, nothing else."}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def run(clues, bs=8):
    outs = []
    for i in range(0, len(clues), bs):
        enc = tok([ask(c) for c in clues[i:i+bs]], return_tensors="pt", padding=True)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=10, do_sample=False)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(i, flush=True)
    return outs

d = load_split("disjoint")
sample = json.load(open("notebooks/eval_sample_idx.json"))["disjoint"]
by_idx = {c["idx"]: c for c in d["test"]}
disj = [by_idx[i] for i in sample[:N]]
del d, by_idx
import gc; gc.collect()
new = [json.loads(l) for l in open(os.path.join(nlp_path, "new_clues_labeled.jsonl"))]
new = random.Random(0).sample(new, N)
for c in new:
    c["answer"] = norm(c["answer_raw"]); c["lengths"] = [int(x) for x in re.findall(r"\d+", c["enum"])]
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.bfloat16, low_cpu_mem_usage=True)
res = {}
for name, clues in [("disjoint", disj), ("new", new)]:
    raw = run(clues)
    res[name] = [{"clue": c["clue"], "enum": c["enum"], "answer": c["answer"], "raw": r.strip(),
                  "pred": norm(r.strip().split("\n")[0]),
                  "len_ok": len(norm(r.strip().split("\n")[0])) == sum(c["lengths"])} for c, r in zip(clues, raw)]
    acc = sum(x["pred"] == x["answer"] for x in res[name]) / N
    lok = sum(x["len_ok"] for x in res[name]) / N
    print(name, "acc", acc, "length-ok", lok, flush=True)
json.dump(res, open(os.path.join(nlp_path, "llm_pilot_qwen1.5b.json"), "w"), indent=1)
