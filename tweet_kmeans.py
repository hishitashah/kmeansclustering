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


if __name__ == "__main__":
    raw = load_tweets("usnewshealth.txt")
    raw_kept, cleaned, word_sets = preprocess_all(raw)
    print(f"Loaded {len(raw)} tweets, {len(raw) - len(raw_kept)} empty after cleaning, "
          f"{len(raw_kept)} kept\n")

    for i in [0, 1, 2, 3, 4, 10, 50, 200]:
        print("BEFORE:", raw_kept[i])
        print("AFTER: ", cleaned[i])
        print()

    joined = " ".join(cleaned)
    print("Leftover checks (all should be False):")
    print("  '@' present:   ", "@" in joined)
    print("  '#' present:   ", "#" in joined)
    print("  'http' present:", "http" in joined)
    print("  '&amp' present:", "amp" in joined.split())
    print("  uppercase:     ", joined != joined.lower())
    print("  'rt' token:    ", "rt" in joined.split())
