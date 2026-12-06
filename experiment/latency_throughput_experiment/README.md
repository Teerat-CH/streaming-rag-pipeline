# Streaming latency and throughput

We tested and measured the latency and throughput of our pipeline under multiple document arrival speed (documents per second). The time are measure from when the document arrive to when the document become searchable (indexed)

## How it works

Each run streams the same first 2,000 stream documents at a fixed arrival rate (5, 10, 20 or
50 docs/s), on 4 cores: 4 Flink workers with 1 torch thread each, the same core count as the
static index (`local[4]`).

| File | What it does |
|---|---|
| `stream_flink_bench.py` | Runs `pipeline/stream_flink.py` with `PARALLELISM = 4` and `OMP_NUM_THREADS=1` |
| `stream_ivf_logged.py` | Same loop as `pipeline/stream_ivf.py`, plus a CSV row per chunk with the time it became searchable |
| `release_bench.py` | Releases warm-up docs, waits, then releases 2,000 docs at the given speed with `release()` |
| `analyze_stream.py` | Reads every `results/stream_speed*.csv` and prints latency and throughput |

- **Latency** of a doc = time its last chunk was indexed − time it was released (`released_at`).
- **Throughput** = # docs / (last doc indexed − first doc released).
- **Speed** = docs per second, because `prepare_stream.py` schedules docs 1 second apart and
  `release()` divides the gaps by the speed.

## Running it

Needs the setup from the main README (Python 3.12, Java 17, `JAVA_HOME`), plus
`python -m data.prepare_stream` and `python -m pipeline.static_ivf` once. Run everything from
the repo root.

For each speed (5 shown here):

```bash
python -m data.clear_inbox
rm -rf index/streaming
```

Then three terminals, started in this order:

| Terminal | Command | Wait for |
|---|---|---|
| A | `python -m experiment.latency_throughput_experiment.stream_flink_bench` | `Monitoring ...` |
| B | `python -m experiment.latency_throughput_experiment.stream_ivf_logged 5` | `loaded static index ...` |
| C | `python -m experiment.latency_throughput_experiment.release_bench 5` | |

When C prints `released 2000 documents` and B has stopped printing new batches for ~30 s,
stop A and B with Ctrl+C. Then,

```bash
python -m experiment.latency_throughput_experiment.analyze_stream
```

## Results

2,000 docs per run (7 are empty in MS MARCO, so 1,993 are indexed), 4 cores, Apple M4 Max (14 cores, 36 GB RAM).

| Arrival rate | Throughput | Median latency | p95 latency | Max latency |
|---|---|---|---|---|
| 5 docs/s | 4.86 docs/s | 12.4 s | 19.1 s | 37.5 s |
| 10 docs/s | 9.42 docs/s | 13.3 s | 30.9 s | 44.9 s |
| 20 docs/s | 12.88 docs/s | 61.1 s | 85.1 s | 104.3 s |
| 50 docs/s | 12.22 docs/s | 134.5 s | 152.5 s | 160.0 s |

- Our system **keeps up at 5 and 10 docs/s**: throughput matches the arrival rate and latency stays around
  12–13 s for the whole run.
- **Falls behind at 20 and 50 docs/s**: throughput stops at about **12–13 docs/s**, which is the
  pipeline's capacity on 4 cores. Documents queue up, so latency grows over the run.
- **Most of the latency is expected to be from waiting since** Flink only writes its output at each 10 s, and `stream_ivf` checks for new output every 10 s, so a document waits up to
  ~20 s even when nothing is busy. Adding vectors to the index and saving it takes ~0.02 s per batch
  (the `index_s` column in the CSVs). This is adjustable

## Misc

- **Warm-up.** Each Flink worker loads the embedding model on its first document (~5–10 s). At
  50 docs/s that would delay hundreds of documents. `release_bench.py` first releases 12 warm-up
  docs (`warmup_*.jsonl`, doc IDs starting with `WARMUP-`), waits 30 s, then starts the timed
  release. `analyze_stream.py` drops the warm-up docs. We do this to avoid the set-up time to be counted as latency for the first document.
- **Restart Flink (A) for every run.** It remembers the file names it has read, and every run
  reuses `document_00000000.jsonl`, `document_00000001.jsonl` and so on.
- **Don't stop A when C finishes** at high speeds. The pipeline is still working through the
  backlog. Wait until B's total stops growing.