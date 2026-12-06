# streaming-rag-pipeline
CS532 Final Project

This project builds the indexing part of a retrieval-augmented generation (RAG)
pipeline for a continuously growing document collection. We use PySpark to
process the initial set of documents and PyFlink to process new documents as
they arrive. Both use the same chunking and embedding functions, and the
resulting vectors are stored in a FAISS IVF index.

We also compare single-process and PySpark batch performance at different
core counts and corpus sizes, and measure streaming latency and throughput
at different document arrival rates and Flink worker counts.

## Pipeline overview

```text
MS MARCO document dataset
          |
     Prepare data
          |
    Static / Stream split
       /             \
  Static docs       Stream manifest
       |                  |
    PySpark         Release documents
       |                  |
  Chunk + Embed        PyFlink
       |                  |
  Static IVF        Chunk + Embed
       |                  |
       |            JSONL embeddings
       |                  |
       +-------->   Streaming IVF
                          |
                    Vector search
```

- Batch: chunk and embed the initial documents using PySpark, then build the static IVF index.
- Streaming: simulate incoming documents and use PyFlink to chunk and embed them as they arrive.
- Indexing: load the static index and incrementally add new vectors without rebuilding the entire index.

## Setup

Needs Python 3.12 and Java 17. Make sure `JAVA_HOME` points to your Java 17 installation.

```bash
python --version
java -version
pip install -r requirements.txt
```

For plotting the batch benchmark results:

```bash
pip install matplotlib
```

Run every command below from the repo root. Use the same Python environmentfor all terminals. 
The embedding model is downloaded on the first run if it is not already available locally.

## Files

| File | What it does |
|---|---|
| `data/data.py` | Gets documents, queries and qrels from MS MARCO |
| `data/prepare_stream.py` | Splits documents into static and streaming sets and assigns arrival times |
| `data/release_stream.py` | Releases streaming documents at a configurable speed |
| `data/clear_inbox.py` | Clears old inbox files and embedding output |
| `pipeline/chunk_embed.py` | Shared chunk() and embed() functions |
| `pipeline/batch_index.py` | Single-process and PySpark batch processing |
| `pipeline/static_ivf.py` | Builds the initial IVF index using PySpark |
| `pipeline/stream_flink.py` | PyFlink streaming chunk + embed |
| `pipeline/stream_ivf.py` | Adds newly generated embeddings to the IVF index |
| `pipeline/ivf_index.py` | Builds, updates, searches, saves and loads the IVF index |
| `experiment/` | Batch and streaming experiments, tests and results |

## 1. Data preparation

We use the MS MARCO document ranking dataset (`msmarco-document/dev`).
The current repo includes a subset of 10,000 documents, 1,000 queries and
1,000 qrels, so downloading the full dataset is not required for testing.

To regenerate these files (requires access to the MS MARCO document corpus):

```bash
python -m data.data
```

- `data/mini_docs.tsv`: document IDs, URLs, titles and bodies.
- `data/mini_queries.tsv`: query IDs and query text.
- `data/mini_qrels.tsv`: query-document relevance labels.

Prepare the static and streaming documents:

```bash
python -m data.prepare_stream
```

The default split is 20% static (2,000 docs) and 80% streaming (8,000 docs),
with simulated arrivals 1 second apart. The split uses a fixed random seed.

## 2. Build the static index

```bash
python -m pipeline.static_ivf
```

Uses PySpark (`local[4]`) to chunk and embed the initial 2,000 documents,
then builds and saves a FAISS IVF index to `index/static/`.

Both the batch and streaming jobs use the same settings in
`pipeline/chunk_embed.py`:

- Chunk size: 1,000 characters with 200 characters of overlap. The document title (up to 200 characters) is prepended to each chunk.
- Embedding model: `sentence-transformers/msmarco-MiniLM-L6-v3`.
- Embedding dimension: 384.
- Embedding batch size: 64, running on CPU.

The IVF index uses 32 clusters and inner product similarity on normalized
vectors.

## 3. Run the streaming pipeline

Start three separate terminals in the following order. Make sure the static
index has already been built.

| Terminal | Command | What it does |
|---|---|---|
| A | `python -m pipeline.stream_flink` | Monitors incoming documents and writes chunk embeddings |
| B | `python -m pipeline.stream_ivf` | Loads the static index and adds newly generated vectors |
| C | `python -m data.release_stream` | Releases documents into the inbox |

Wait for terminal A to print `Monitoring ...` before releasing documents.
The default release speed is 10 docs/s. PyFlink writes completed embedding
files at checkpoints (10 seconds), and the IVF update job checks for new
files every 10 seconds.

`pipeline/stream_flink.py` runs with `PARALLELISM = 1` by default. In the
worker-count experiment (section 4), one worker handled only about 5.3 docs/s
at most, so at the default release speed of 10 docs/s documents queue up and
take longer to become searchable. The latency experiment uses 4 workers with
1 torch thread each (about 11 to 13 docs/s). To match it, set `PARALLELISM = 4`
in `pipeline/stream_flink.py` and start terminal A with `OMP_NUM_THREADS=1`.

When terminal C finishes, keep A and B running until all generated embeddings
have been indexed. Terminal B does not print progress messages. Processed
embedding files are renamed with a `done-` prefix after being added to
the index.

Once the pipeline has finished processing the remaining documents,
stop terminals A and B with Ctrl+C.

### Run the stream again

Stop the existing streaming processes first, then run:

```bash
python -m data.clear_inbox
```

Also delete `index/streaming/` if it exists before starting a fresh run.
The static index can be reused as long as the static dataset has not changed.
Restart terminals A, B and C in the same order.

## 4. Experiments

### Batch: single-process vs PySpark

Compare the time needed to chunk and embed the same documents using a
single Python process and PySpark with 1, 2, 4 and 8 cores. We check that both
produce equivalent chunks and vectors before comparing performance.

```bash
python -m pipeline.batch_index
python -m pytest experiment/test_batch_index.py -v
```

See [README_BATCH.md](README_BATCH.md) for benchmark commands and results.

### Batch: indexing time vs corpus size

Compare single-process and PySpark chunk + embed time as the number of
documents increases (500, 1,000, 2,000 and 4,000), with the core count fixed
at 4. This uses the same batch benchmark with different `--limit` values.

Run time grows roughly linearly with corpus size. Spark is 1.07–1.25x faster
than the single-process version in these runs.

See [Batch indexing time vs corpus size](experiment/corpus_size_experiment/README.md)
for benchmark commands and results.

### Streaming: latency and throughput

Measure how long it takes for an incoming document to become searchable and
how many documents the pipeline can process per second. We test arrival rates
of 5, 10, 20 and 50 docs/s using 4 Flink workers. Each timed run releases
2,000 documents after a warm-up stage. Latency is measured from document
release to indexing of its last chunk.

The pipeline keeps up at 5 and 10 docs/s, but throughput levels off at around
12–13 docs/s at higher arrival rates.

See [Streaming latency and throughput](experiment/latency_throughput_experiment/README.md)
for experiment commands and results.

### Streaming: capacity vs number of workers

Compare streaming throughput and latency with 1, 2, 4, 8 and 16 Flink
workers at a fixed arrival rate of 50 docs/s. Each run releases 2,000
stream documents after 12 warm-up documents. Each worker uses one torch
thread.

This experiment reuses the latency and throughput benchmark scripts.
`stream_flink_bench` accepts the worker count (default 4), and
`stream_ivf_logged` and `analyze_stream` accept a results directory.

Throughput increases from 5.33 docs/s with 1 worker to 14.77 docs/s with
16 workers, with diminishing returns. Median latency decreases from
217.1 s to 110.2 s.

See [Streaming capacity vs number of workers](experiment/increasing_core_count_experiment/README.md)
for benchmark commands and results.

For both streaming experiments, of the 2,000 released documents, 1,993 were indexed because 7 documents had empty bodies.

## Where things are saved

| Directory / File | Contents |
|---|---|
| `artifacts/prepared/static_docs.tsv` | Initial static documents |
| `artifacts/prepared/stream_manifest.jsonl` | Streaming documents and arrival schedule |
| `artifacts/inbox/` | Released documents waiting to be processed |
| `artifacts/embeddings/` | Chunk text, vectors and arrival metadata in JSONL files |
| `index/static/` | Initial IVF index and chunk ID metadata |
| `index/streaming/` | Updated IVF index containing static and streamed vectors |
| `experiment/results/` | Batch benchmark results and plot |
| `experiment/corpus_size_experiment/results/` | Batch corpus size experiment results |
| `experiment/latency_throughput_experiment/results/` | Streaming arrival rate experiment results |
| `experiment/increasing_core_count_experiment/results/` | Streaming worker count experiment results |
| `experiment/data/` | Saved batch benchmark vectors (`.npy` files) |

## Additional documentation

- [Batch indexing](README_BATCH.md)
- [Streaming chunk embed pipeline](README_STREAMING.md)
- [Batch indexing time vs corpus size](experiment/corpus_size_experiment/README.md)
- [Streaming latency and throughput](experiment/latency_throughput_experiment/README.md)
- [Streaming capacity vs number of workers](experiment/increasing_core_count_experiment/README.md)

## Notes

This project focuses on document indexing and vector retrieval, not the
LLM generation stage of RAG. Vector search is available through
`IVFIndex.search()` in `pipeline/ivf_index.py`.

Results may vary by hardware specifications, final experiment results were run on an Apple M4 Max (14 cores, 36 GB RAM).