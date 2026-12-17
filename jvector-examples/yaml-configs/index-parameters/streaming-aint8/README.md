# Streaming build with AINT8 rows

Builds an in-memory graph as vectors arrive, in file order, from one insert thread per construction worker. The first case starts warm: the Affine INT8 (AINT8) mean is taken first, as one handed on from an earlier index, and each vector is then encoded into an AINT8 row and added to the graph, which scores with those rows. The second case starts cold: the graph is scored exactly until 1,024 vectors have arrived, then the index fixes the mean of a sample of them in the background, encodes every vector and switches to the rows without rebuilding the graph. Searches use the index's rows and rescore with full-precision vectors.

**Use case:** Timing graph construction from 8-bit rows, as a database builds an index in memory before it flushes it.

**Pipeline:** inMemory streaming: build AINT8 -> search AINT8 -> rerank FP32

See [streaming-ash](../streaming-ash), [streaming-pq](../streaming-pq) and [streaming-fp](../streaming-fp) for the same build with ASH codes, PQ codes and exact scores, and [Streaming builds](../../../../docs/benchyaml-guide.md#streaming-builds). Compare streaming times with other streaming runs, not with batch builds, whose insert order and threads differ.

Files are named for their dataset. Each sets `dataset:`; change it to run the same pipeline on another compatible dataset.

```bash
java -cp "$BENCH_JAR" io.github.jbellis.jvector.example.BenchYAML jvector-examples/yaml-configs/index-parameters/streaming-aint8/*.yml
```
