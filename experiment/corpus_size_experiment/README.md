# Batch indexing time vs corpus size

We tested how the batch indexing time (chunk + embed) grows as the corpus gets bigger, for both the single-process version and PySpark. The core count is fixed at 4 and we change the number of documents (500, 1,000, 2,000 and 4,000).

## How it works

This uses the batch benchmark from `README_BATCH.md` (`experiment/benchmark_batch.py`) without any changes. `--limit` sets how many documents to use (always the first N of `data/mini_docs.tsv`) and `--out` sets where the CSV goes.

- **Run time** (`run_s`) = time to chunk + embed all N documents. For Spark this also includes reading the file, shuffling and collecting the results, but not the Spark startup or the model warm-up (those are `startup_s` and `warmup_s`).
- **Docs per second** = N / run time.

## Running it

Same setup as `README_BATCH.md`. From the repo root:

```bash
for n in 500 1000 2000 4000; do for mode in single spark; do python -m experiment.benchmark_batch --docs data/mini_docs.tsv --mode $mode --k 4 --limit $n --out experiment/corpus_size_experiment/results/corpus_size_timings.csv; done; done
```

This runs 8 settings, each in a fresh process, and takes about 25 minutes. Each run also saves its vectors to `experiment/data/` (ignored by git), which can be deleted afterwards.

## Results

4 cores, Apple M4 Max (14 cores, 36 GB RAM), one run per setting.

| Docs | Chunks | Single run time | Spark run time | Single docs/s | Spark docs/s | Spark vs single |
|---|---|---|---|---|---|---|
| 500 | 4,808 | 51.2 s | 43.9 s | 9.8 | 11.4 | 1.17× |
| 1,000 | 8,897 | 99.2 s | 79.6 s | 10.1 | 12.6 | 1.25× |
| 2,000 | 18,326 | 203.6 s | 186.2 s | 9.8 | 10.7 | 1.09× |
| 4,000 | 36,514 | 400.6 s | 374.5 s | 10.0 | 10.7 | 1.07× |

- **Run time grows linearly with the corpus size.** Doubling the documents roughly doubles the time, and docs per second stays about the same (~10 docs/s single, ~11–12 docs/s Spark).
- **Spark is faster at every size, but only by 7–25%** at 4 cores, and its lead gets smaller for the bigger corpora.
- Building the IVF index (`index_s`) takes 0.01–0.03 s even at 36,514 chunks, so it is not a bottleneck.