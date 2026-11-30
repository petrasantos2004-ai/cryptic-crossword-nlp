"""Flags for whether a clue uses an anagram, a hidden word or a double definition anywhere.

Two sources:
  * blog flags read from the fifteensquared explanation (the blogger's own notation), and
  * letter flags computed from the clue and answer alone (no explanation needed), so that
    clues without a blog post can still be screened for anagrams and hidden words.
"""
import re
from collections import Counter


def letters(s):
    return re.sub(r"[^a-z]", "", s.lower())


# ---------- blog notation ----------
ANAG = re.compile(r"\*|\banag|anagram|\brearrang", re.I)
HIDDEN = re.compile(r"\bhidden\b|\bconcealed\b|\bhides?\b|\bhiding\b|\bin part\b", re.I)
DD = re.compile(r"double def|two def|triple def|three def|\bdd\b|double meaning|two meanings|"
                r"two senses|two definitions|three definitions|double defn|dbl def", re.I)
CD = re.compile(r"cryptic def|\bcd\b|cryptic clue", re.I)


def blog_flags(explanation):
    e = explanation or ""
    return dict(anagram=bool(ANAG.search(e)), hidden=bool(HIDDEN.search(e)),
                dd=bool(DD.search(e)), cd=bool(CD.search(e)))


# ---------- letters only ----------
def _spans(words, max_len=8):
    for i in range(len(words)):
        for j in range(i + 1, min(len(words), i + max_len) + 1):
            yield " ".join(words[i:j])


def letter_flags(clue, answer):
    """pure_anagram: some run of consecutive clue words is exactly an anagram of the answer
    (and is not the answer itself). near_anagram: a run differs from the answer by at most
    3 letters one way (a composite or subtractive anagram). hidden: the answer is spelled out
    across consecutive clue letters, forwards or backwards (answers of 4+ letters only, to keep
    chance matches down)."""
    a = letters(answer)
    ac = Counter(a)
    words = [w for w in re.split(r"[\s\-–—/]+", clue) if letters(w)]
    pure = near = False
    for span in _spans(words):
        s = letters(span)
        if len(s) < 3 or s == a:
            continue
        sc = Counter(s)
        if sc == ac:
            pure = True
            break
        if len(s) >= 4 and abs(len(s) - len(a)) <= 3:
            if not (sc - ac) and len(ac - sc) <= 3 and len(s) >= len(a) - 3:
                near = True   # fodder + up to 3 extra letters
            elif not (ac - sc) and len(sc - ac) <= 3:
                near = True   # fodder minus up to 3 letters
    cl = letters(clue)
    words_l = [letters(w) for w in words]
    hidden = False
    if len(a) >= 4:
        for target in (a, a[::-1]):
            k = cl.find(target)
            while k >= 0:
                # must cross a word boundary or sit strictly inside a word
                start = 0
                inside_one = False
                for w in words_l:
                    if start <= k and k + len(target) <= start + len(w):
                        inside_one = not (k == start and len(target) == len(w))
                        if k == start and len(target) == len(w):
                            inside_one = False
                        break
                    start += len(w)
                crosses = not any(start2 <= k and k + len(target) <= start2 + len(w)
                                  for start2, w in _starts(words_l))
                if crosses or inside_one:
                    hidden = True
                    break
                k = cl.find(target, k + 1)
            if hidden:
                break
    return dict(pure_anagram=pure, near_anagram=near or pure, hidden=hidden)


def _starts(words_l):
    s = 0
    for w in words_l:
        yield s, w
        s += len(w)
