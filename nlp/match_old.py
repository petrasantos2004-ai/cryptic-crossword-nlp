"""Match scraped blog clues to the Rozner Guardian clues (by normalised clue text + answer)."""
import glob, json, re, os, zipfile
def key(clue, ans): return re.sub(r"[^a-z]", "", clue.lower())[:80] + "|" + re.sub(r"[^a-z]", "", ans.lower())
def load_blog(path):
    """path: data/old_posts.jsonl, or a folder of monthly .jsonl files written by nlp.scrape_old."""
    out = {}
    files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "*.jsonl")))
    for f in files:
        for l in open(f):
            c = json.loads(l); out[key(c["clue"], c["answer_raw"])] = c
    return out
