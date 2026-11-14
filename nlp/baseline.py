"""Definition-only baseline.

A cryptic clue's definition almost always sits at the start or the end of the clue. The baseline
takes the first and last 1-3 words as candidate definitions, lists every word or phrase (from
WordNet and the training answers) that fits the enumeration, and scores each candidate by the
cosine similarity of its sentence embedding to the closest candidate definition, plus a bonus if
WordNet lists it as a synonym (or direct hypernym/hyponym) of that span. It never looks at the
wordplay, so it measures how far synonym matching alone gets you.
"""
import os
import re
from collections import defaultdict

import numpy as np

from .data import norm

SYN_BONUS = 0.15
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def pattern(phrase):
    """'ice cream' -> (3, 5): word lengths, ignoring punctuation."""
    return tuple(len(norm(w)) for w in re.split(r"[\s\-]+", phrase) if norm(w))


def definition_spans(clue, max_words=3):
    words = re.findall(r"[A-Za-z']+", clue)
    spans = set()
    for k in range(1, min(max_words, len(words)) + 1):
        spans.add(" ".join(words[:k]).lower())
        spans.add(" ".join(words[-k:]).lower())
    return sorted(spans)


def wordnet_candidates():
    from nltk.corpus import wordnet as wn
    return {l.replace("_", " ").lower() for l in wn.all_lemma_names() if re.fullmatch(r"[a-z][a-z _\-']*", l.lower())}


def wordnet_related(span):
    """Lemmas sharing a synset with span, or one hypernym/hyponym step away."""
    from nltk.corpus import wordnet as wn
    out = set()
    for s in wn.synsets(span.replace(" ", "_")):
        for t in [s] + s.hypernyms() + s.hyponyms():
            out.update(norm(l) for l in t.lemma_names())
    return out


class DefinitionBaseline:
    def __init__(self, train_answers, cache_dir, use_wordnet=True, model_name=MODEL):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        cands = {a.lower() for a in train_answers}
        if use_wordnet:
            cands |= wordnet_candidates()
        # one representative surface form per (normalised answer, pattern)
        uniq = {}
        for c in cands:
            p = pattern(c)
            if p:
                uniq.setdefault((norm(c), p), c)
        self.phrases = sorted(uniq.values())  # sorted: set order changes between runs, and the embedding cache depends on it
        self.keys = [norm(p) for p in self.phrases]
        cache = os.path.join(cache_dir, f"cand_emb_{len(self.phrases)}_sorted.npy")
        if os.path.exists(cache):
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode(self.phrases, batch_size=256, normalize_embeddings=True,
                                         show_progress_bar=True).astype(np.float32)
            np.save(cache, self.emb)
        # index candidates by enumeration pattern, and also by total length (for loose matching)
        self.by_pattern = defaultdict(list)
        for i, p in enumerate(self.phrases):
            self.by_pattern[pattern(p)].append(i)
        self.by_pattern = {k: np.array(v) for k, v in self.by_pattern.items()}

    def solve(self, clue, lengths, k=10, spans=None):
        """Return the top-k candidate answers for a clue with enumeration `lengths`."""
        idx = self.by_pattern.get(tuple(lengths))
        if idx is None or len(idx) == 0:
            return []
        spans = spans or definition_spans(clue)
        span_emb = self.model.encode(spans, normalize_embeddings=True)
        sims = self.emb[idx] @ span_emb.T                      # (n_cands, n_spans)
        related = [wordnet_related(s) for s in spans]
        bonus = np.array([[SYN_BONUS if self.keys[i] in r else 0.0 for r in related] for i in idx])
        clue_words = {norm(w) for w in clue.split()}
        score = (sims + bonus).max(axis=1)
        # an answer is essentially never a word that appears verbatim in its own clue
        score[[self.keys[i] in clue_words for i in idx]] -= 1.0
        order = np.argsort(-score)[:k]
        return [self.phrases[idx[j]] for j in order]
