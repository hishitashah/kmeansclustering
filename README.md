## Requirements

Python 3.8 or newer

## How to run the python file

Run:

   ```
   python3 tweet_kmeans.py
   ```

   For Windows, use `python` instead


Within the terminal, it'll show the SSE and  size of each cluster for K = 5, 10, 20, 30 and 50. For example...

```
Loaded 1400 tweets from usnewshealth.txt; 1400 non-empty after preprocessing

K = 5   SSE = 1109.4064   (best of 10 runs)
  1: 528 tweets
  2: 268 tweets
  3: 232 tweets
  4: 186 tweets
  5: 186 tweets

K = 10   SSE = 1080.1662   (best of 10 runs)
...
```

It'll also create two new files...

`results.md` : The results table, which includes the value of K, SSE, and the size of each cluster 
`samples.md` : Which includes, for each cluster, its centroid tweet, the 3 tweets closest to it, and the mean distance to the centroid

If these files already exist, the run replaces them.

## Options (optional)

The default run is the same as:

```
python3 tweet_kmeans.py --file usnewshealth.txt --k 5 10 20 30 50 --n-init 10 --seed 42
```

| Flag | Default | Meaning |
|---|---|---|
| `--file` | `usnewshealth.txt` | Tweet file to read, one tweet per line as `id\|timestamp\|text` |
| `--k` | `5 10 20 30 50` | One or more values of K to run |
| `--n-init` | `10` | Random restarts for each K. The run with the lowest SSE is kept |
| `--seed` | `42` | Base random seed. The same seed always gives the same results |
| `--results` | `results.md` | Where to write the results table |
| `--samples` | `samples.md` | Where to write the sample tweets |

For example, to run only K = 7 and K = 15:

```
python3 tweet_kmeans.py --k 7 15
```

Run `python3 tweet_kmeans.py --help` to see the list of options.
