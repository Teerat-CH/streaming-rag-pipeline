# same loop as pipeline/stream_ivf.py, plus a log of when each chunk becomes searchable
# run with python -m experiment.latency_throughput_experiment.stream_ivf_logged <speed> [results_dir]
# writes <results_dir>/stream_speed<speed>.csv, one row per chunk (default: this folder's results/)

import csv
import json
import os
import sys
import time

import numpy as np

from pipeline.ivf_index import IVFIndex
from pipeline.stream_ivf import STATIC_INDEX_PATH, STREAM_INDEX_PATH, UPDATE_MS, find_new_files

RESULTS_DIR = "experiment/latency_throughput_experiment/results"
FIELDS = ["batch", "chunk_id", "doc_id", "released_at", "indexed_at", "index_s"]


def read_embeddings(files):
    # like stream_ivf.read_embeddings, but also keeps doc_id and released_at for the log
    chunk_ids, vectors, rows = [], [], []
    for file in files:
        with open(file, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                chunk_ids.append(record["chunk_id"])
                vectors.append(record["embedding"])
                rows.append({"chunk_id": record["chunk_id"], "doc_id": record["doc_id"],
                             "released_at": record["released_at"]})
    return chunk_ids, np.array(vectors), rows


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python -m experiment.latency_throughput_experiment.stream_ivf_logged <speed> [results_dir]")
    results_dir = sys.argv[2] if len(sys.argv) == 3 else RESULTS_DIR
    log_path = os.path.join(results_dir, f"stream_speed{sys.argv[1]}.csv")
    if os.path.exists(log_path):
        sys.exit(f"{log_path} already exists, delete it first to rerun this speed")
    os.makedirs(results_dir, exist_ok=True)

    ivf = IVFIndex.load(STATIC_INDEX_PATH)
    print(f"loaded static index ({ivf.index.ntotal} vectors), logging to {log_path}", flush=True)

    with open(log_path, "w", newline="") as log:
        writer = csv.DictWriter(log, fieldnames=FIELDS)
        writer.writeheader()

        batch = 0
        while True:
            files = find_new_files()
            chunk_ids, vectors, rows = read_embeddings(files)

            if chunk_ids:
                t0 = time.time()
                added = ivf.add_batch(vectors, chunk_ids)
                ivf.save(STREAM_INDEX_PATH)
                indexed_at = time.time()

                for row in rows:
                    writer.writerow({**row, "batch": batch, "indexed_at": indexed_at,
                                     "index_s": indexed_at - t0})
                log.flush()
                print(f"batch {batch}: +{added} vectors, total {ivf.index.ntotal}", flush=True)
                batch += 1
                for file in files:
                    file.rename(file.with_name("done-" + file.name))

            time.sleep(UPDATE_MS / 1000)


if __name__ == "__main__":
    main()
