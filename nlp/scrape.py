"""Scrape solved cryptic clues from fifteensquared.net blog posts.

Each post covers one puzzle: for every clue the blogger gives the clue text, the answer and an
explanation of the wordplay, and usually underlines the definition. We only keep posts published
on or after a cutoff date so that no language model tested could have seen them in training.
"""
import datetime as dt
import json
import re
import time

import requests
from bs4 import BeautifulSoup

BASE = "https://fifteensquared.net"
HEADERS = {"User-Agent": "Mozilla/5.0 (Tulane CMPS 6730 student research project; polite crawler)"}
ENUM_RE = re.compile(r"\((\d+(?:[,\-\s]+\d+)*)\)")
# daily cryptics only: skip themed/barred puzzles (Listener, Inquisitor, Azed, EV) and non-puzzle posts
KEEP = re.compile(r"guardian|independent|financial-times|everyman|quiptic|times-|telegraph", re.I)
SKIP = re.compile(r"inquisitor|listener|azed|enigmatic-variations|competition|quick", re.I)


def get(url, delay, retries=3):
    for attempt in range(retries):
        time.sleep(delay * (attempt + 1))
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 404:
                r.raise_for_status()
            r.raise_for_status()
            return r.text
        except requests.HTTPError:
            raise
        except requests.RequestException:
            if attempt == retries - 1:
                raise


def month_posts(year, month, delay=2.0):
    """All post URLs listed in a monthly archive (follows /page/N/)."""
    urls, page = [], 1
    while True:
        url = f"{BASE}/{year}/{month:02d}/" + (f"page/{page}/" if page > 1 else "")
        try:
            html = get(url, delay)
        except requests.HTTPError:
            break
        found = re.findall(rf'href="(https://(?:www\.)?fifteensquared\.net/{year}/{month:02d}/\d\d/[^"#?]+/)"', html)
        new = [u.replace("www.", "") for u in dict.fromkeys(found) if u.replace("www.", "") not in urls]
        if not new:
            break
        urls += new
        page += 1
    return urls


def post_date(url):
    m = re.search(r"/(\d{4})/(\d\d)/(\d\d)/", url)
    return dt.date(int(m[1]), int(m[2]), int(m[3]))


def source_of(url):
    slug = url.rstrip("/").split("/")[-1]
    for k in ["guardian", "independent", "financial-times", "everyman", "quiptic", "times", "telegraph"]:
        if k in slug:
            return k
    return "other"


def _underlined(td):
    out = [u.get_text(" ", strip=True) for u in td.find_all("u")]
    out += [s.get_text(" ", strip=True) for s in td.find_all("span", style=re.compile("underline"))]
    return [x for x in out if x]


def parse_post(html, url):
    """Return a list of clue dicts. Handles the two common table layouts; posts in any other
    layout return [] and are counted as unparsed."""
    soup = BeautifulSoup(html, "html.parser")
    body = soup.select_one("div.entry-content") or soup
    clues, direction = [], None
    for tr in body.find_all("tr"):
        tds = tr.find_all(["td", "th"])
        texts = [td.get_text(" ", strip=True) for td in tds]
        if len(tds) == 1 and texts[0].lower() in ("across", "down"):
            direction = texts[0].lower()
            continue
        if len(tds) >= 2 and not texts[0] and clues and not clues[-1]["explanation"]:
            # layout C: explanation on its own row under the clue row
            clues[-1]["explanation"] = " ".join(t for t in texts if t)
            continue
        if len(tds) < 3 or not re.fullmatch(r"\d+[a-z]?", texts[0] or ""):
            continue
        num = texts[0]
        if len(tds) == 3:
            # layout A: number | ANSWER | clue (enum) explanation
            answer, rest, td_clue = texts[1], texts[2], tds[2]
            m = ENUM_RE.search(rest)
            if not m:
                continue
            clue, explanation = rest[:m.start()].strip(), rest[m.end():].strip()
        else:
            # layout B: number | clue (enum) | ANSWER | explanation
            m = ENUM_RE.search(texts[1])
            if not m:
                continue
            clue, answer, explanation, td_clue = texts[1][:m.start()].strip(), texts[2], " ".join(texts[3:]), tds[1]
        if not answer or not re.search(r"[A-Z]", answer):
            continue
        enum = "(" + m.group(1).replace(" ", "") + ")"
        clues.append(dict(
            clue=clue, enum=enum, answer_raw=answer, explanation=explanation,
            definition=_underlined(td_clue), number=num, direction=direction,
            source=source_of(url), date=str(post_date(url)), url=url))
    if not clues:
        clues = _parse_plain(body, url)
    return clues


def _parse_plain(body, url):
    """Layout D (no table): '7.' / clue lines ending in '(5)' / ANSWER / explanation lines."""
    lines = [l.strip() for l in body.get_text("\n").split("\n") if l.strip()]
    clues, direction, i = [], None, 0
    while i < len(lines):
        l = lines[i]
        if l.lower() in ("across", "down"):
            direction = l.lower(); i += 1; continue
        if re.fullmatch(r"\d+[a-z]?\.?", l) and direction:
            j, buf = i + 1, []
            while j < len(lines) and not ENUM_RE.fullmatch(lines[j]) and not ENUM_RE.search(lines[j]) and j - i < 8:
                buf.append(lines[j]); j += 1
            if j >= len(lines):
                break
            m = ENUM_RE.search(lines[j])
            if not m:          # not a clue block after all
                i += 1
                continue
            buf.append(lines[j][:m.start()])
            clue = " ".join(x for x in buf if x).strip()
            enum = "(" + m.group(1).replace(" ", "") + ")"
            answer = lines[j + 1] if j + 1 < len(lines) else ""
            k, expl = j + 2, []
            while k < len(lines) and not re.fullmatch(r"\d+[a-z]?\.?", lines[k]) and lines[k].lower() not in ("across", "down"):
                expl.append(lines[k]); k += 1
            if re.fullmatch(r"[A-Z][A-Z \-']+", answer):
                clues.append(dict(clue=clue, enum=enum, answer_raw=answer, explanation=" ".join(expl)[:500],
                                  definition=[], number=l.rstrip("."), direction=direction,
                                  source=source_of(url), date=str(post_date(url)), url=url))
            i = k
            continue
        i += 1
    return clues


def scrape(start, end, out_path, delay=2.0, log=print):
    """Scrape all daily-cryptic posts with start <= date <= end into a JSON-lines file."""
    months, d = [], dt.date(start.year, start.month, 1)
    while d <= end:
        months.append((d.year, d.month))
        d = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
    n_posts = n_parsed = n_clues = 0
    with open(out_path, "w") as f:
        for y, mth in months:
            for url in month_posts(y, mth, delay):
                if not (start <= post_date(url) <= end) or SKIP.search(url) or not KEEP.search(url):
                    continue
                n_posts += 1
                try:
                    clues = parse_post(get(url, delay), url)
                except Exception as e:  # network or parse failure: skip this post
                    log(f"  failed {url}: {e}")
                    continue
                if clues:
                    n_parsed += 1
                    n_clues += len(clues)
                for c in clues:
                    f.write(json.dumps(c) + "\n")
                log(f"  {len(clues):3d} clues  {url}")
    log(f"posts kept: {n_posts}, parsed: {n_parsed}, clues: {n_clues}")
    return n_posts, n_parsed, n_clues
