"""Suggest a wordplay type for a clue from the blogger's explanation.

Bloggers use fairly standard notation: '*' or 'anagram' for anagrams, 'hidden' / 'in ...' for
hidden words, 'reversed' or '<' for reversals, 'sounds like' / 'homophone', 'DD' for double
definitions, and '+' for charades. The suggestion is only a first pass; every label in the
evaluation sample is checked by hand.

Main-label rule (fixed, so labels are consistent): when several devices appear, take the first
match in PRIORITY order, which goes from the most specific device to the most generic.
"""
import re

RULES = [
    ("double definition", r"\b(double\b|dd\b|two definitions|three definitions|triple def|2 defs?)"),
    ("hidden word", r"\b(hidden|concealed|lurking|inside .{0,40}\bin\b|contained in .{0,10}[a-z][A-Z]{2,})|\bin\b [a-z]*[A-Z]{3,}[a-z]+"),
    ("homophone", r"\b(sounds like|homophone|we hear|heard|aural|said aloud|spoken|report(ed|edly)?|pronounced|on the radio|broadcast)\b"),
    ("anagram", r"\*|\banagram|\banag\b|\(anag"),
    ("reversal", r"\b(reversed|reversal|backwards?|read back|returned|going up|<)\b|<"),
    ("deletion", r"\b(less|minus|without|losing|dropping|omitting|missing|headless|endless|heartless|removed?|beheaded|curtailed|first letter of|first letters|initials?|last letter|alternate|odd letters|even letters|half|halves)\b|\[[a-z]+\]"),
    ("container", r"\b(in|inside|around|about|containing|holding|outside|swallowing|eating|within|round)\b"),
    ("charade", r"\+|\bthen\b|\bfollowed by\b|\bafter\b|\bbefore\b|\bnext to\b|\bhave\b|\bwith\b|[A-Z]{2,}\s*\([^)]*\)\s*[A-Z]{2,}"),
]
PRIORITY = [name for name, _ in RULES]
TYPES = PRIORITY + ["other"]


def suggest(explanation):
    e = explanation or ""
    for name, rx in RULES:
        if re.search(rx, e, flags=re.I if name not in ("hidden word",) else 0) or \
           (name == "hidden word" and re.search(r"\bhidden\b", e, re.I)):
            return name
    return "other"
