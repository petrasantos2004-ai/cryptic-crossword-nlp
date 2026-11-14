"""Loading the Guardian cryptic-clue splits of Rozner et al. (2021) and normalising answers."""
import io
import json
import os
import re
import zipfile

import requests

from . import nlp_path

# Raw split files published with Rozner, Potts & Mahowald (2021), https://github.com/jsrozner/decrypt
DECRYPT_RAW = "https://raw.githubusercontent.com/jsrozner/decrypt/main/data/{}.json.zip"
SPLITS = {"random": "naive_random", "disjoint": "disjoint"}


def norm(ans):
    """Lowercase and strip everything but letters, so 'ICE CREAM', 'ice-cream' and "ice cream" all match."""
    return re.sub(r"[^a-z]", "", (ans or "").lower())


def enum_str(lengths):
    """[5, 4] -> '(5,4)'"""
    return "(" + ",".join(str(x) for x in lengths) + ")"


def parse_enum(s):
    """'(3-5)' or '3,5' -> [3, 5]"""
    return [int(x) for x in re.findall(r"\d+", s or "")]


def split_path(name):
    return os.path.join(nlp_path, SPLITS[name] + ".json")


def download_splits():
    for name, fname in SPLITS.items():
        out = split_path(name)
        if os.path.exists(out):
            print("already have", out)
            continue
        url = DECRYPT_RAW.format(fname)
        print("downloading", url)
        r = requests.get(url, timeout=120)
        r.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(r.content)) as z:
            member = [m for m in z.namelist() if m.endswith(".json")][0]
            with open(out, "wb") as f:
                f.write(z.read(member))
        print("saved", out)


def load_split(name):
    """Returns {'train': [...], 'val': [...], 'test': [...]}; each clue is a dict with
    clue, lengths, soln (normalised), soln_with_spaces."""
    with open(split_path(name)) as f:
        d = json.load(f)
    for part in d.values():
        for c in part:
            c["enum"] = enum_str(c["lengths"])
            c["answer"] = norm(c["soln"])
    return d
