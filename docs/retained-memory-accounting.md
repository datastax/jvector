# Retained memory accounting

`ramBytesUsed()` reports the memory an object retains: its Java heap, plus native memory
for ASH. Callers such as a database's memory limits can read it often: reads allocate
nothing, and their cost does not grow with the number of vectors (a PQ or NVQ model adds
a loop over its subspaces).

## What is counted

- **On-disk graph index:** graph metadata, cached upper layers and fused sources, and each
  feature, including any model read from the index header (fused PQ codebooks, NVQ
  parameters). A model is counted by the feature that owns it.
- **PQ and NVQ models:** the whole model, including caches created later on first use
  (for example the PQ cosine table and the codebook copy that diversity scoring reads).
- **PQ vectors:** their code storage plus the model.
- **ASH:** models can hold native memory (their native projections). `ramBytesUsed()`
  includes it and `nativeBytesUsed()` reports that part, for the index, the `FusedASH`
  feature and the model. See [Native ASH](native-ash-preparation.md#retained-memory-accounting).

- **Graph builders and streaming indexes:** the graph, in-progress inserts, and the scratch
  each inserting or searching thread keeps for the life of the builder or index (its
  searcher and neighbor arrays). A streaming index also counts its running means, its model,
  and codes being encoded before they are published.

Not counted: small fixed per-thread buffers shared by all indexes, the caller's reader
supplier, JVM-global objects, and memory-mapped file pages or the OS page cache, which are
not Java heap.

Totals can grow after loading, as caches are created on first use. A caller that adds a
total when it opens an index and subtracts it at close must subtract the value it added,
not a fresh read.

## Accuracy

Totals match the JVM's measured sizes exactly, except fixed per-index metadata, which is
estimated within 256 bytes and does not grow with the index, and the Java handles of an
ASH model's native segments, estimated within 512 bytes per model. Immutable PQ chunks that
share backing storage are each charged for it, so those totals can err high.

A streaming index's `add()` reports the heap each insert adds, and recounts memory allocated
outside inserts (a model, codes, per-thread scratch) on a schedule of inserts: ordinals 0 to 7,
then four per doubling (8, 10, 12, 14, 16, 20, ...) up to 4096, then every 4096th. Per-thread
scratch and the graph's fixed overhead are charged at twice their size when recounted, since their
arrays grow by doubling, so the sum of `add()` errs high, never low, by at most one such charge.
`ramBytesUsed()` is always the exact current figure.

Sizes follow the running JVM's object layout (compressed or wide references and class
pointers, compact headers, object alignment). No `sun.misc.Unsafe`, Java agent or
`--add-opens` flag is needed.

## Validation

With `JAVA_HOME` pointing to JDK 22 or newer (and the native build set up as in the
installation instructions), run:

```bash
mvn -Pjdk21 -pl jvector-tests -am test \
  -Dtest=TestRetainedMemoryAccounting,TestFusedPQMemoryAccounting,TestMemoryAccountingCost \
  -Dsurefire.failIfNoSpecifiedTests=false \
  -Djvector.vectorization_provider=native
```

Use `-Pjdk20` with provider `panama`, or `-Pjdk11` with provider `default`, for the other
providers. The tests compare totals with sizes measured in forked JVMs across every object
layout the JVM supports, and check that reads allocate nothing.
