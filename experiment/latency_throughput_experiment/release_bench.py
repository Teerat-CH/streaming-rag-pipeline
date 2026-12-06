# release the first MAX_DOCS stream docs at a given speed, using data/release_stream.py's release()
# run with python -m experiment.latency_throughput_experiment.release_bench <speed>

import json
import os
import sys
import time

from data.release_stream import INBOX, MANIFEST, release

MAX_DOCS = 2000
WARMUP_DOCS = 12
WARMUP_WAIT_S = 30
WARMUP_PREFIX = "WARMUP-"


def release_warmup():
    with MANIFEST.open(encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()][-WARMUP_DOCS:]

    INBOX.mkdir(parents=True, exist_ok=True)
    staging = INBOX.parent / f".{INBOX.name}_staging"
    staging.mkdir(parents=True, exist_ok=True)

    for i, doc in enumerate(docs):
        record = {k: doc[k] for k in ("url", "title", "body", "arrival_time")}
        record["doc_id"] = WARMUP_PREFIX + doc["doc_id"]
        record["released_at"] = time.time()
        tmp = staging / f"warmup_{i}.tmp"
        with tmp.open("w", encoding="utf-8") as out:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.replace(tmp, INBOX / f"warmup_{i:04d}.jsonl")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m experiment.latency_throughput_experiment.release_bench <speed>")
    speed = float(sys.argv[1])

    release_warmup()
    print(f"released {WARMUP_DOCS} warm-up docs, waiting {WARMUP_WAIT_S} s for the workers to load the model")
    time.sleep(WARMUP_WAIT_S)

    count = release(MANIFEST, INBOX, speed=speed, max_docs=MAX_DOCS)
    print(f"released {count} documents at {speed:g} docs/s")
