# create IVF index for 2000 static docs
# run with python -m pipeline.static_ivf
# output saved to index/static/ (index.faiss + meta.json)

import os
import sys

from pyspark.sql import SparkSession

from pipeline.batch_index import run_spark
from pipeline.ivf_index import IVFIndex

STATIC_DOCS_PATH = "artifacts/prepared/static_docs.tsv"
STATIC_LIMIT = 2000
STATIC_MASTER = "local[4]"
STATIC_INDEX_PATH = "index/static"

def main():
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)

    spark = (
        SparkSession.builder.master(STATIC_MASTER)
        .appName("static_ivf")
        .getOrCreate()
    )

    # run chunk + embed on the static docs with pyspark
    chunk_ids, vectors = run_spark(spark, STATIC_DOCS_PATH, limit=STATIC_LIMIT)
    spark.stop()

    # build the IVF index and save it to disk
    static_ivf = IVFIndex()
    static_ivf.build(vectors, chunk_ids)
    static_ivf.save(STATIC_INDEX_PATH)

if __name__ == "__main__":
    main()
