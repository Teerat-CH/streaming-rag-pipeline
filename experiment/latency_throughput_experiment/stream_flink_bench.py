# run the team's flink job (pipeline/stream_flink.py) unchanged, but with a fixed core count
# PARALLELISM workers with one torch thread each = PARALLELISM cores, like local[4] in the batch experiment
# run with python -m experiment.latency_throughput_experiment.stream_flink_bench [cores]
# cores = number of flink workers, default 4

import os
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pipeline.stream_flink as stream_flink

PARALLELISM = int(sys.argv[1]) if len(sys.argv) > 1 else 4

if __name__ == "__main__":
    stream_flink.PARALLELISM = PARALLELISM
    print(f"running with {PARALLELISM} flink workers", flush=True)
    stream_flink.main()
