# Tweet Clustering with Jaccard Distance and K-means

Clusters redundant/repeated health-news tweets using **Jaccard distance** and a **K-means implementation written from scratch** (no ML libraries).

## Requirements

- Python 3.8 or newer
- No packages to install. The code uses only the Python standard library (`re`, `html`, `random`, `argparse`, `time`).

## How to run

From this folder:

```
python3 tweet_kmeans.py
```

On Windows, use `python` instead of `python3`.

This runs with the default settings and is the same as:

```
python3 tweet_kmeans.py --file usnewshealth.txt --k 5 10 20 30 50 --n-init 10 --seed 42
```

| Flag | Default | Meaning |
|---|---|---|
| `--file` | `usnewshealth.txt` | Raw tweet file, one tweet per line as `id\|timestamp\|text` |
| `--k` | `5 10 20 30 50` | One or more values of K to run |
| `--n-init` | `10` | Random restarts per K. The run with the lowest SSE is kept |
| `--seed` | `42` | Base random seed. The same seed always gives the same results |
| `--results` | `results.md` | Where to write the results table |
| `--samples` | `samples.md` | Where to write sample tweets from each cluster |

The run takes about 3 seconds. It prints the SSE and cluster sizes for each K, then writes the two output files. Running it overwrites `results.md` and `samples.md` with identical content, because the seed is fixed.

Expected output (first lines):

```
Loaded 1400 tweets from usnewshealth.txt; 1400 non-empty after preprocessing

K = 5   SSE = 1109.4064   (best of 10 runs)
```

## Where each assignment requirement is

| Requirement | Where |
|---|---|
| Remove tweet id and timestamp | `load_tweets()` |
| Remove `@` words, `#` symbols, URLs; lowercase | `preprocess()` |
| Jaccard distance | `jaccard_distance()` |
| K-means written by hand | `assign_clusters()`, `update_centroid()`, `kmeans()` |
| Centroid = tweet with minimum distance to the others in its cluster | `update_centroid()` |
| SSE = Σ dist²(m_i, x) | `compute_sse()` |
| At least 5 values of K | `--k` default `5 10 20 30 50` |
| Table of K, SSE, size of each cluster | `results.md` |
| Report on the results | The PDF report submitted with this code |

## Files

| File | Description |
|---|---|
| `tweet_kmeans.py` | All source code: loading, preprocessing, Jaccard distance, K-means, SSE, output |
| `usnewshealth.txt` | The dataset used (US News health tweets, 1,400 tweets) from the [UCI Health News in Twitter](https://archive.ics.uci.edu/dataset/438/health+news+in+twitter) dataset |
| `results.md` | Generated. Table of Value of K, SSE and the size of each cluster |
| `samples.md` | Generated. For every cluster: its centroid tweet, the 3 closest members, and the mean distance to the centroid |

## Preprocessing

Each line is split on the first two `|` characters, and only the tweet text is kept. Then, in this order:

1. Decode HTML entities, e.g. `&amp;` -> `&` *(extra)*
2. **Remove URLs** (including retweet URLs cut off mid-link, like `http:/…`)
3. **Remove any word starting with `@`**, e.g. `@AnnaMedaris`
4. **Remove the `#` symbol** and keep the word, e.g. `#depression` -> `depression`
5. **Convert to lowercase**
6. Strip punctuation *(extra)*. Apostrophes are deleted (`here's` -> `heres`) and other punctuation becomes a space (`office-approved` → `office approved`)
7. Drop the retweet marker `rt` *(extra)*

The **tweet id and timestamp are removed** when the line is split. Steps in bold are the ones the assignment requires. The extras stop the same tweet from looking different because of punctuation or a retweet prefix, e.g. `first:` vs `first`.

Each cleaned tweet becomes a **set of words**. Tweets left with no words would be dropped, but none of the 1,400 tweets in this file end up empty.

## Algorithm

**Jaccard distance** between two tweets A and B (as word sets):

```
dist(A, B) = 1 - |A ∩ B| / |A ∪ B|
```

0 means the same words and 1 means no words in common. All pairwise distances are computed once into an N×N matrix, which every K-means run reuses.

**K-means** (written by hand in `kmeans()`):

1. Pick K distinct random tweets as the starting centroids.
2. Assign every tweet to its nearest centroid.
3. Update each centroid. A set of words can't be averaged, so, following the assignment's hint, the new centroid is the **member tweet with the minimum total distance to the other tweets in its cluster** (a medoid).
4. Repeat steps 2 and 3 until the centroids stop changing, or for at most 100 iterations.
5. If a cluster ends up empty (this happens when two starting seeds are identical tweets), it is re-seeded with the tweet that is farthest from its own centroid.

**Seed sensitivity:** K-means depends on the starting seeds, so each K is run `--n-init` times (seeds `seed`, `seed+1`, …), and the run with the lowest SSE is kept.

**SSE**, as defined in the assignment:

```
SSE = Σ (i = 1..K) Σ (x ∈ C_i) dist²(m_i, x)
```

where m_i is the centroid of cluster C_i.

Clusters are numbered from largest to smallest in the output.
