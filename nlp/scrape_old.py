"""Scrape older Guardian posts from fifteensquared, to label the wordplay type of training clues.

Resumable: each month is saved to data/old_posts/YYYY-MM.jsonl and skipped if it already exists.
Usage: python -m nlp.scrape_old 2020-10 2009-01 [--minutes 9]
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

from nlp.scrape import month_posts, get, parse_post

OUT = os.path.join(os.path.dirname(__file__), "..", "data", "old_posts")


def months(start, end):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) >= (ey, em):
        yield y, m
        m -= 1
        if m == 0:
            y, m = y - 1, 12


def scrape_month(y, m, delay=1.0, workers=2):
    urls = [u for u in month_posts(y, m, delay=delay)
            if "guardian" in u and "quick" not in u]
    def one(u):
        try:
            return parse_post(get(u, delay), u)
        except Exception:
            return []
    with ThreadPoolExecutor(workers) as ex:
        res = list(ex.map(one, urls))
    clues = [c for r in res for c in r]
    return urls, clues


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("start"); ap.add_argument("end")
    ap.add_argument("--minutes", type=float, default=9)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    for y, m in months(a.start, a.end):
        path = os.path.join(OUT, f"{y}-{m:02d}.jsonl")
        if os.path.exists(path):
            continue
        if time.time() - t0 > a.minutes * 60:
            print("time budget used; rerun to continue"); return
        urls, clues = scrape_month(y, m)
        with open(path, "w") as f:
            for c in clues:
                f.write(json.dumps(c, ensure_ascii=False) + "\n")
        print(f"{y}-{m:02d}: {len(urls)} posts, {len(clues)} clues, {time.time()-t0:.0f}s", flush=True)
    print("done")


if __name__ == "__main__":
    main()
