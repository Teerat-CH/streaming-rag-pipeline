# Streaming capacity vs number of workers

We tested how many documents per second our streaming pipeline can handle with different numbers of Flink workers (1, 2, 4, 8 and 16). We release documents faster than the pipeline can process them (50 docs/s), so the pipeline is always busy and its throughput is its capacity.

## How it works

This uses the same scripts as `experiment/latency_throughput_experiment/` (see its README), with two extra arguments: the number of Flink workers for `stream_flink_bench`, and the results folder for `stream_ivf_logged` and `analyze_stream`. Each worker is its own Python process with 1 torch thread.

Each run releases the same first 2,000 stream documents at 50 docs/s, after 24 warm-up documents.

## Running it

Same setup as the latency experiment. For each number of workers (2 shown here):

```bash
python -m data.clear_inbox
rm -rf index/streaming
```

| Terminal | Command | Wait for |
|---|---|---|
| A | `python -m experiment.latency_throughput_experiment.stream_flink_bench 2` | `Monitoring ...` |
| B | `python -m experiment.latency_throughput_experiment.stream_ivf_logged 50_k2 experiment/increasing_core_count_experiment/results` | `loaded static index ...` |
| C | `python -m experiment.latency_throughput_experiment.release_bench 50` | |

When B has stopped printing new batches for ~30 s, stop A and B with Ctrl+C. Then,

```bash
python -m experiment.latency_throughput_experiment.analyze_stream experiment/increasing_core_count_experiment/results
```

## Results

2,000 docs per run (1,993 indexed), 50 docs/s, Apple M4 Max (14 cores: 10 performance + 4 efficiency, 36 GB RAM).

| Flink workers | Throughput | Median latency | p95 latency | Max latency |
|---|---|---|---|---|
| 1 | 5.33 docs/s | 217.1 s | 365.9 s | 367.9 s |
| 2 | 8.96 docs/s | 192.9 s | 210.9 s | 218.6 s |
| 4 | 11.38 docs/s | 147.6 s | 167.5 s | 174.7 s |
| 8 | 12.87 docs/s | 115.3 s | 133.2 s | 144.3 s |
| 16 | 14.77 docs/s | 110.2 s | 128.2 s | 134.5 s |

- Throughput goes up with more workers, but with **diminishing returns**: 1 → 2 workers gives +68%, 2 → 4 gives +27%, 4 → 8 gives +13% and 8 → 16 gives +15%.
- 16 workers is still faster than 8 even though the machine has only 14 cores. So the workers are not busy computing all the time; they probably spend part of it waiting