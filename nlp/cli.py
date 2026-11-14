# -*- coding: utf-8 -*-
"""Command-line interface for the cryptic-clue project.

    nlp dl-data                      download the Guardian splits (Rozner et al. 2021)
    nlp scrape --start 2026-10-01    scrape new solved clues from fifteensquared.net
    nlp label                        suggest wordplay types for the scraped clues
    nlp stats                        dataset statistics
    nlp baseline --split disjoint    run the definition baseline on a test sample
"""
import datetime as dt
import json
import os
import random
from collections import Counter

import click

from . import nlp_path


@click.group()
def main(args=None):
    """Console script for nlp."""
    return 0


@main.command("dl-data")
def dl_data():
    """Download the Guardian random and disjoint splits."""
    from .data import download_splits
    download_splits()


@main.command("scrape")
@click.option("--start", default="2026-10-01", show_default=True, help="first post date (YYYY-MM-DD)")
@click.option("--end", default=str(dt.date.today()), show_default=True, help="last post date")
@click.option("--delay", default=2.0, show_default=True, help="seconds between requests")
def scrape_cmd(start, end, delay):
    """Scrape post-cutoff clues from fifteensquared.net into new_clues.jsonl."""
    from .scrape import scrape
    out = os.path.join(nlp_path, "new_clues.jsonl")
    scrape(dt.date.fromisoformat(start), dt.date.fromisoformat(end), out, delay)
    print("wrote", out)


@main.command("label")
def label_cmd():
    """Add a suggested wordplay type to every scraped clue (to be checked by hand)."""
    from .label import suggest
    from .data import norm
    src = os.path.join(nlp_path, "new_clues.jsonl")
    out = os.path.join(nlp_path, "new_clues_labeled.jsonl")
    seen, n = set(), 0
    with open(src) as f, open(out, "w") as g:
        for line in f:
            c = json.loads(line)
            key = (c["clue"].lower(), norm(c["answer_raw"]))
            if key in seen or not c["clue"]:
                continue
            seen.add(key)
            c["wordplay_suggested"] = suggest(c["explanation"])
            c["wordplay"] = ""   # filled in by hand
            g.write(json.dumps(c) + "\n")
            n += 1
    print(f"wrote {n} clues to {out}")


@main.command("stats")
def stats():
    """Print dataset statistics and the answer overlap between splits."""
    from .data import load_split, norm
    for name in ["random", "disjoint"]:
        d = load_split(name)
        train = {c["answer"] for c in d["train"]}
        seen = sum(c["answer"] in train for c in d["test"]) / len(d["test"])
        print(f"{name}: " + ", ".join(f"{k}={len(v)}" for k, v in d.items()) +
              f"; test answers seen in train: {100*seen:.1f}%")
    path = os.path.join(nlp_path, "new_clues_labeled.jsonl")
    if os.path.exists(path):
        new = [json.loads(l) for l in open(path)]
        print("new clues:", len(new), Counter(c["source"] for c in new))
        print("suggested wordplay:", Counter(c["wordplay_suggested"] for c in new))


@main.command("baseline")
@click.option("--split", type=click.Choice(["random", "disjoint"]), default="disjoint")
@click.option("-n", default=1000, show_default=True)
def baseline_cmd(split, n):
    """Run the definition baseline on n test clues."""
    from .data import load_split, norm
    from .baseline import DefinitionBaseline
    d = load_split(split)
    solver = DefinitionBaseline([c["soln_with_spaces"] for c in d["train"]], nlp_path)
    test = random.Random(0).sample(d["test"], n)
    hits = [norm((solver.solve(c["clue"], c["lengths"], k=1) or [""])[0]) == c["answer"] for c in test]
    print(f"definition baseline on {split}: {100*sum(hits)/n:.1f}%")


if __name__ == "__main__":
    main()
