"""
Tweet clustering with Jaccard distance and a hand-written K-means.

Dataset: Health News in Twitter (UCI), file usnewshealth.txt
Each raw line looks like:  id|timestamp|tweet text
"""

import html
import re

# "https?:" without "//" because retweets are often truncated mid-URL ("http:/…", "http:…")
URL_RE = re.compile(r"(https?:\S*|www\.\S+)")
# Removes the whole token, so "@eatright's" doesn't leave a stray "s" behind
MENTION_RE = re.compile(r"@\S+")
APOSTROPHE_RE = re.compile(r"['’]")
NON_WORD_RE = re.compile(r"[^\w\s]|_")


def load_tweets(path):
    tweets = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # maxsplit=2 so a '|' inside the tweet text stays part of the text
            parts = line.split("|", 2)
            if len(parts) < 3:
                continue
            tweets.append(parts[2])
    return tweets


def preprocess(text):
    # Order matters: URLs and mentions must go before punctuation is stripped,
    # otherwise "http://ow.ly/x" would be split into junk words like "http ow ly x".
    text = html.unescape(text)
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = text.replace("#", "")
    text = text.lower()
    # Apostrophes are deleted ("here's" -> "heres") so contractions stay one word;
    # every other punctuation mark becomes a space ("office-approved" -> "office approved").
    text = APOSTROPHE_RE.sub("", text)
    text = NON_WORD_RE.sub(" ", text)
    words = [w for w in text.split() if w != "rt"]
    return " ".join(words)


def preprocess_all(raw_tweets):
    """Return (raw, cleaned, word_sets) for tweets that still have words after cleaning."""
    raw_kept, cleaned, word_sets = [], [], []
    for t in raw_tweets:
        c = preprocess(t)
        if not c:
            continue
        raw_kept.append(t)
        cleaned.append(c)
        word_sets.append(frozenset(c.split()))
    return raw_kept, cleaned, word_sets


def jaccard_distance(a, b):
    union = len(a | b)
    if union == 0:
        return 0.0
    return 1.0 - len(a & b) / union


def build_distance_matrix(word_sets):
    # Computed once and reused by every K-means run. Jaccard is symmetric,
    # so only the upper triangle is calculated and mirrored.
    n = len(word_sets)
    D = [[0.0] * n for _ in range(n)]
    for i in range(n):
        a = word_sets[i]
        row = D[i]
        for j in range(i + 1, n):
            d = jaccard_distance(a, word_sets[j])
            row[j] = d
            D[j][i] = d
    return D


if __name__ == "__main__":
    import time

    assert jaccard_distance({"a", "b"}, {"a", "b"}) == 0.0
    assert jaccard_distance({"a", "b"}, {"c", "d"}) == 1.0
    # intersection {b, c} = 2, union {a, b, c, d} = 4 -> 1 - 2/4 = 0.5
    assert jaccard_distance({"a", "b", "c"}, {"b", "c", "d"}) == 0.5
    assert jaccard_distance(set(), set()) == 0.0
    print("Jaccard sanity checks passed")

    raw = load_tweets("usnewshealth.txt")
    raw_kept, cleaned, word_sets = preprocess_all(raw)
    n = len(word_sets)

    start = time.time()
    D = build_distance_matrix(word_sets)
    print(f"Built {n}x{n} distance matrix in {time.time() - start:.2f}s")

    pairs = [(D[i][j], i, j) for i in range(n) for j in range(i + 1, n)]
    exact = sum(1 for d, _, _ in pairs if d == 0.0)
    print(f"Pairs that are exact duplicates after cleaning (distance 0): {exact}\n")

    print("5 closest pairs that are NOT exact duplicates:")
    for d, i, j in sorted(p for p in pairs if p[0] > 0)[:5]:
        print(f"  distance {d:.3f}")
        print(f"    {cleaned[i]}")
        print(f"    {cleaned[j]}")
