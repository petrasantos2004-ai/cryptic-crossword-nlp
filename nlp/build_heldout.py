"""Build the held-out-by-type training sets.

Two versions of the training data, both from the Rozner et al. disjoint training split:

  labelled  only the training clues that also appear in a scraped fifteensquared Guardian post,
            so the blogger's explanation says how each clue works. Smaller, but every clue's type
            is known. Used for all three types.
  full      all 85k training clues. A clue is treated as using a type if the blog notation says so
            (when there is a post) or the letter check finds it. Bigger, but the letter check misses
            some anagrams (about 1 in 10) and has no test for double definitions, so this version is
            built for anagrams and hidden words only.

For each version and type T:
  minus_T    the pool without every clue that uses T anywhere
  control_T  the pool without the same number of clues, picked at random (seed 0)
Test sets: the hand-checked 2026 clues labelled T, pure, and not marked unsure.

Writes data/heldout/heldout.json, holding only Rozner `idx` values (the notebook downloads the
clues themselves) plus the test-set indices into data/new_clues_labeled.jsonl.
"""
import json
import os
import random
from collections import Counter

from nlp.data import load_split
from nlp.match_old import key, load_blog
from nlp.type_flags import blog_flags, letter_flags

HERE = os.path.dirname(__file__)
DATA = os.path.join(HERE, "..", "data")
TYPES = ["anagram", "hidden", "dd"]


def main():
    train = load_split("disjoint")["train"]   # run `nlp dl-data` first
    blog = load_blog(os.path.join(DATA, "old_posts.jsonl"))
    rows = []
    for c in train:
        b = blog.get(key(c["clue"], c["soln"]))
        has_post = bool(b and len(b.get("explanation", "")) >= 3)
        bf = blog_flags(b["explanation"]) if has_post else None
        lf = letter_flags(c["clue"], c["soln_with_spaces"])
        rows.append(dict(idx=c["idx"], has_post=has_post,
                         anagram=(bf["anagram"] if bf else False) or lf["near_anagram"],
                         hidden=(bf["hidden"] if bf else False) or lf["hidden"],
                         dd=bf["dd"] if bf else None))

    new = [json.loads(l) for l in open(os.path.join(DATA, "new_clues_labeled.jsonl"))]
    tests = {t: [i for i, r in enumerate(new) if r["wordplay"] == lab and r["pure"] and not r["unsure"]]
             for t, lab in [("anagram", "anagram"), ("hidden", "hidden word"), ("dd", "double definition")]}

    out = dict(tests=tests, versions={})
    rng = random.Random(0)
    for version, types in [("labelled", TYPES), ("full", ["anagram", "hidden"])]:
        pool = [r for r in rows if r["has_post"]] if version == "labelled" else rows
        v = dict(pool=[r["idx"] for r in pool] if version == "labelled" else "all", runs={})
        print(f"\n{version}: pool of {len(pool)} training clues")
        for t in types:
            remove = [r["idx"] for r in pool if r[t]]
            control = sorted(rng.sample([r["idx"] for r in pool], len(remove)))
            v["runs"][f"minus_{t}"] = remove
            v["runs"][f"control_{t}"] = control
            in_control = sum(1 for r in pool if r[t] and r["idx"] in set(control))
            print(f"  {t:8s} remove {len(remove):6d} ({100*len(remove)/len(pool):4.1f}%); "
                  f"control removes {len(control)} at random ({in_control} of them {t}); test clues {len(tests[t])}")
        out["versions"][version] = v
    os.makedirs(os.path.join(DATA, "heldout"), exist_ok=True)
    json.dump(out, open(os.path.join(DATA, "heldout", "heldout.json"), "w"))
    print("\nwrote data/heldout/heldout.json")


if __name__ == "__main__":
    main()
