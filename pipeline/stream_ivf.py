# second part of PyFlink streaming: JSON output (after chunk + embed) -> ivf index
# run with python -m pipeline.stream_ivf


import json
import time
from pathlib import Path
import numpy as np

from pipeline.ivf_index import IVFIndex

STATIC_INDEX_PATH = "index/static"
STREAM_INDEX_PATH = "index/streaming"
EMBEDDINGS_DIR = "artifacts/embeddings"


UPDATE_MS = 10000

# find finished chunk + embed output files that have not been read for ivf index yet
# file location: artifacts/embeddings/<YYYY-MM-DD--H>/
# untouched files: embeddings-<id>
# in-progress files: start with "."
# already added to the IVF index files: renamed with a "done-" prefix
def find_new_files():
    return sorted(Path(EMBEDDINGS_DIR).glob("*/embeddings-*.jsonl"))

# read chunk ids and embeddings from the new files
# each line of a file is one chunk
def read_embeddings(files):
    chunk_ids = []
    vectors = []
    for file in files:
        with open(file, encoding="utf-8") as f:
            for line in f:
                record = json.loads(line)
                chunk_ids.append(record["chunk_id"])
                vectors.append(record["embedding"])
    return chunk_ids, np.array(vectors)

def main():
    # load a copy of the static index from disk to memory
    stream_ivf = IVFIndex.load(STATIC_INDEX_PATH)

    # every UPDATE_MS, add the new embeddings to the index (Ctrl+C to stop)
    while True:
        files = find_new_files()
        chunk_ids, vectors = read_embeddings(files)

        if chunk_ids:
            stream_ivf.add_batch(vectors, chunk_ids)
            stream_ivf.save(STREAM_INDEX_PATH)

            # mark files as done, only after the index is saved
            for file in files:
                file.rename(file.with_name("done-" + file.name))

        time.sleep(UPDATE_MS / 1000)

if __name__ == "__main__":
    main()
