# report latency and throughput for each stream_speed<speed>.csv log
# run with python -m experiment.latency_throughput_experiment.analyze_stream [results_dir]
# default: this folder's results/

import glob
import sys

import pandas as pd

RESULTS_DIR = sys.argv[1] if len(sys.argv) > 1 else "experiment/latency_throughput_experiment/results"

rows = []
for path in sorted(glob.glob(f"{RESULTS_DIR}/stream_speed*.csv")):
    df = pd.read_csv(path)
    # drop the warm-up docs from release_bench.py so they are not part of the timed run
    df = df[~df["doc_id"].str.startswith("WARMUP-")]
    chunks = df.sort_values("indexed_at").drop_duplicates("chunk_id", keep="first")
    docs = chunks.groupby("doc_id").agg(released=("released_at", "min"), indexed=("indexed_at", "max"))
    latency = docs["indexed"] - docs["released"]

    rows.append({
        "file": path.split("/")[-1],
        "docs": len(docs),
        "throughput_docs_per_s": len(docs) / (docs["indexed"].max() - docs["released"].min()),
        "latency_median_s": latency.median(),
        "latency_p95_s": latency.quantile(0.95),
        "latency_max_s": latency.max(),
    })

table = pd.DataFrame(rows).round(2)
print(table.to_string(index=False))
table.to_csv(f"{RESULTS_DIR}/stream_summary.csv", index=False)
