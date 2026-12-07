# In-memory graph with AINT8 rows

Builds an in-memory graph from Affine INT8 (AINT8) rows: each vector is centered on the mean of 1,024 base vectors and quantized with its own offset and scale, so building and searching read a quarter of the bytes. Searches traverse with the rows and rescore the candidates with the source vectors.

**Use case:** In-memory collections that need faster construction and traversal while keeping exact final scores.

**Pipeline:** inMemory: build AINT8 -> search AINT8 -> rerank FP32

Files are named for their dataset. Each sets `dataset:`; change it to run the same pipeline on another compatible dataset.

```bash
java -cp "$BENCH_JAR" io.github.jbellis.jvector.example.BenchYAML jvector-examples/yaml-configs/index-parameters/in-memory-aint8/*.yml
```
