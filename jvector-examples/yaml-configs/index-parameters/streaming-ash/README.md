# Streaming build with ASH codes

Builds an in-memory graph as vectors arrive, in file order, from one insert thread per construction worker. The first case starts warm: the ASH model is trained first, as one handed on from an earlier index, and each vector is then encoded into ASH codes and added to the graph, which scores with those codes. The second case starts cold: the graph is scored exactly until 10,240 vectors (10 × the dimension) have arrived, then the index trains its own model in the background, encodes every vector and switches to the codes without rebuilding the graph. Searches use the index's codes and rescore with full-precision vectors.

**Use case:** Timing graph construction from ASH codes, as a database builds an index in memory before it flushes it.

**Pipeline:** inMemory streaming: build ASH -> search ASH -> rerank FP32

See [streaming-pq](../streaming-pq) and [streaming-fp](../streaming-fp) for the same build with PQ codes and with exact scores, and [Streaming builds](../../../../docs/benchyaml-guide.md#streaming-builds). Compare streaming times with other streaming runs, not with batch builds, whose insert order and threads differ.

Files are named for their dataset. Each sets `dataset:`; change it to run the same pipeline on another compatible dataset. ASH requires dot-product datasets.

```bash
java -cp "$BENCH_JAR" io.github.jbellis.jvector.example.BenchYAML jvector-examples/yaml-configs/index-parameters/streaming-ash/*.yml
```
