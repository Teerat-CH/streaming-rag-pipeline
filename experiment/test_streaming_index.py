# tests for adding streaming docs to the ivf index (pipeline/stream_ivf.py)
# run with python -m pytest experiment/test_streaming_index.py -v
import tempfile
from pathlib import Path

import pytest

import pipeline.stream_ivf as stream_ivf
from pipeline.batch_index import run_single_process
from pipeline.ivf_index import IVFIndex
from pipeline.stream_flink import process_document

STATIC_DOCS_PATH = "artifacts/prepared/static_docs.tsv"
MANIFEST_PATH = "artifacts/prepared/stream_manifest.jsonl"
STATIC_LIMIT = 50
STREAM_LIMIT = 5

# save to a temp folder
TMP_DIR = Path(tempfile.mkdtemp())
STATIC_INDEX_PATH = TMP_DIR/"index"/"static"
STREAM_INDEX_PATH = TMP_DIR/"index"/"streaming"
stream_ivf.EMBEDDINGS_DIR = TMP_DIR/"embeddings"

# build a small static index
static_ids, static_vectors = run_single_process(STATIC_DOCS_PATH, limit=STATIC_LIMIT)
static_ivf = IVFIndex()
static_ivf.build(static_vectors, static_ids)
static_ivf.save(STATIC_INDEX_PATH)

# chunk + embed a few streaming docs, and write them like the flink output
records = []
with open(MANIFEST_PATH, encoding="utf-8") as f:
    for _ in range(STREAM_LIMIT):
        records.extend(process_document(next(f)))

hour_dir = stream_ivf.EMBEDDINGS_DIR / "2026-01-01--0"
hour_dir.mkdir(parents=True)
(hour_dir / "embeddings-test-0.jsonl").write_text("\n".join(records) + "\n", encoding="utf-8")
# in-progress file, should not be read
(hour_dir / ".embeddings-test-1.jsonl").write_text(records[0] + "\n", encoding="utf-8")

# run one round of the stream_ivf loop
stream_index = IVFIndex.load(STATIC_INDEX_PATH)
files = stream_ivf.find_new_files()
new_ids, new_vectors = stream_ivf.read_embeddings(files)
stream_index.add_batch(new_vectors, new_ids)
stream_index.save(STREAM_INDEX_PATH)
for file in files:
    file.rename(file.with_name("done-" + file.name))

def test_new_chunks_added():
    saved = IVFIndex.load(STREAM_INDEX_PATH)
    assert saved.index.ntotal == len(static_ids) + len(new_ids)

    # each new chunk finds itself
    for chunk_id, hits in zip(new_ids, saved.search(new_vectors, k=1)):
        top_chunk_id, top_score = hits[0]
        assert top_chunk_id == chunk_id
        assert top_score == pytest.approx(1.0, abs=1e-3)

def test_no_duplicates():
    # adding the same chunks again adds nothing
    assert stream_index.add_batch(new_vectors, new_ids) == 0

def test_done_files_skipped():
    # only the finished file is read, and done files are not read again
    assert [file.name for file in files] == ["embeddings-test-0.jsonl"]
    assert stream_ivf.find_new_files() == []

def test_static_unchanged():
    # static chunks stay the same and still find themselves
    assert stream_index.chunk_ids[:len(static_ids)] == static_ids
    probe = len(static_ids) // 2
    top_chunk_id, top_score = stream_index.search(static_vectors[probe], k=1)[0][0]
    assert top_chunk_id == static_ids[probe]
    assert top_score == pytest.approx(1.0, abs=1e-3)

    # test static index on disk is not changed
    assert IVFIndex.load(STATIC_INDEX_PATH).index.ntotal == len(static_ids)
