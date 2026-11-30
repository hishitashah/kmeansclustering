"""
Tweet clustering with Jaccard distance and a hand-written K-means.

Dataset: Health News in Twitter (UCI), file usnewshealth.txt
Each raw line looks like:  id|timestamp|tweet text
"""

import argparse
import html
import random
import re
import time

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


def assign_clusters(D, centroids):
    labels = []
    for row in D:
        best_c, best_d = 0, row[centroids[0]]
        for c in range(1, len(centroids)):
            d = row[centroids[c]]
            if d < best_d:
                best_c, best_d = c, d
        labels.append(best_c)
    return labels


def compute_sse(D, labels, centroids):
    return sum(D[centroids[c]][x] ** 2 for x, c in enumerate(labels))


def update_centroid(D, members):
    # A set of words can't be averaged, so the centroid is the member tweet (medoid)
    # with the smallest sum of SQUARED distances to the rest of its cluster. Using
    # squared distance matches the SSE formula, so SSE never goes up between
    # iterations and the loop is guaranteed to converge.
    best, best_cost = members[0], float("inf")
    for m in members:
        row = D[m]
        cost = sum(row[x] ** 2 for x in members)
        if cost < best_cost:
            best, best_cost = m, cost
    return best


def kmeans(D, k, rng, max_iter=100):
    n = len(D)
    centroids = rng.sample(range(n), k)
    sse_history = []

    for iteration in range(1, max_iter + 1):
        labels = assign_clusters(D, centroids)
        sse_history.append(compute_sse(D, labels, centroids))

        clusters = [[] for _ in range(k)]
        for x, c in enumerate(labels):
            clusters[c].append(x)

        new_centroids = []
        for c in range(k):
            if clusters[c]:
                new_centroids.append(update_centroid(D, clusters[c]))
            else:
                new_centroids.append(None)

        # An empty cluster happens when two seeds are identical tweets (ties go to the
        # first one). Re-seed it with the tweet that currently fits its cluster worst.
        for c in range(k):
            if new_centroids[c] is None:
                taken = set(x for x in new_centroids if x is not None)
                far = max((x for x in range(n) if x not in taken),
                          key=lambda x: D[x][centroids[labels[x]]])
                new_centroids[c] = far

        if new_centroids == centroids:
            break
        centroids = new_centroids

    labels = assign_clusters(D, centroids)
    return labels, centroids, compute_sse(D, labels, centroids), iteration, sse_history


def best_of_n(D, k, n_init, seed):
    # K-means depends on the random starting seeds, so run it n_init times
    # and keep the run with the lowest SSE.
    best = None
    for run in range(n_init):
        labels, centroids, sse, iters, _ = kmeans(D, k, random.Random(seed + run))
        if best is None or sse < best[2]:
            best = (labels, centroids, sse, iters)
    labels, centroids, sse, iters = best

    # Renumber clusters from largest to smallest so the output table is easier to read.
    order = sorted(range(k), key=lambda c: -labels.count(c))
    new_id = {old: new for new, old in enumerate(order)}
    labels = [new_id[c] for c in labels]
    centroids = [centroids[old] for old in order]
    return labels, centroids, sse, iters


def write_results_md(path, results, n_tweets, args):
    lines = [
        "# K-means clustering results (Jaccard distance)",
        "",
        f"Dataset: `{args.file}` ({n_tweets} tweets after preprocessing). "
        f"Each K is the best of {args.n_init} random starts (seed {args.seed}). "
        "Clusters are numbered from largest to smallest.",
        "",
        "| Value of K | SSE | Size of each cluster |",
        "|---|---|---|",
    ]
    for k, sse, sizes, _, _ in results:
        size_text = "<br>".join(f"{c}: {s} tweets" for c, s in enumerate(sizes, 1))
        lines.append(f"| {k} | {sse:.4f} | {size_text} |")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_samples_md(path, results, D, cleaned, per_cluster=3):
    # Evidence for the report: for every cluster, its centroid tweet and the members
    # closest to it. Mean distance shows how tight the cluster is (0 = all identical).
    lines = ["# Sample tweets per cluster", "",
             "Tweets are shown after preprocessing, as the algorithm sees them.", ""]
    for k, sse, sizes, labels, centroids in results:
        lines += [f"## K = {k} (SSE = {sse:.4f})", ""]
        for c in range(k):
            members = [x for x, lab in enumerate(labels) if lab == c]
            cen = centroids[c]
            mean_d = sum(D[cen][x] for x in members) / len(members)
            lines.append(f"**Cluster {c + 1}** - {sizes[c]} tweets, "
                         f"mean distance to centroid {mean_d:.3f}")
            lines.append(f"- centroid: {cleaned[cen]}")
            nearest = sorted((x for x in members if x != cen), key=lambda x: D[cen][x])
            for x in nearest[:per_cluster]:
                lines.append(f"- ({D[cen][x]:.3f}) {cleaned[x]}")
            lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def parse_args():
    p = argparse.ArgumentParser(description="Cluster tweets with Jaccard distance and K-means.")
    p.add_argument("--file", default="usnewshealth.txt", help="raw tweet file (id|timestamp|text)")
    p.add_argument("--k", type=int, nargs="+", default=[5, 10, 20, 30, 50], help="K values to run")
    p.add_argument("--n-init", type=int, default=10, help="random restarts per K; best SSE is kept")
    p.add_argument("--seed", type=int, default=42, help="base random seed, for reproducible results")
    p.add_argument("--results", default="results.md", help="output file for the results table")
    p.add_argument("--samples", default="samples.md", help="output file for sample tweets per cluster")
    return p.parse_args()


def main():
    args = parse_args()
    start = time.time()

    raw = load_tweets(args.file)
    raw_kept, cleaned, word_sets = preprocess_all(raw)
    print(f"Loaded {len(raw)} tweets from {args.file}; {len(word_sets)} non-empty after preprocessing")
    D = build_distance_matrix(word_sets)

    results = []
    for k in args.k:
        labels, centroids, sse, iters = best_of_n(D, k, args.n_init, args.seed)
        sizes = [labels.count(c) for c in range(k)]
        results.append((k, sse, sizes, labels, centroids))

        print(f"\nK = {k}   SSE = {sse:.4f}   (best of {args.n_init} runs)")
        for c, s in enumerate(sizes, 1):
            print(f"  {c}: {s} tweets")

    write_results_md(args.results, results, len(word_sets), args)
    write_samples_md(args.samples, results, D, cleaned)
    print(f"\nWrote {args.results} and {args.samples}")
    print(f"Done in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
