"""
Tweet clustering with Jaccard distance and a hand-written K-means.

Dataset: Health News in Twitter (UCI), file usnewshealth.txt
Each raw line looks like:  id|timestamp|tweet text
"""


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


if __name__ == "__main__":
    raw = load_tweets("usnewshealth.txt")
    print(f"Loaded {len(raw)} tweets")
    for t in raw[:5]:
        print(" -", t)
