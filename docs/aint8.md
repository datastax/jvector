# Affine INT8 graphs

An Affine INT8 (AINT8) graph is built and searched with 8-bit copies of the vectors, and reranks
the best candidates of each search with exact scores from the full-precision vectors. Its scores
read a quarter of the bytes of full-precision scores, which is what limits a full-precision build
on a busy machine, and they are integer dot products (one VNNI instruction per 64 values on x86).
This suits live indexes that are built while vectors arrive, such as a database's in-memory index,
which keeps the full-precision vectors anyway and can rerank from them.

AINT8 is experimental: its API and its on-disk rows may change between releases.

## How vectors are quantized

`AffineInt8Quantization` centers each vector on a fixed mean `m` and stores the centered vector
`y = x - m` as integers `q` in [-127, 127] around its own midpoint: `y_i` is about `o + t * q_i`,
with an offset `o` and a scale `t` per vector, from that vector's range. Every vector uses the full
range of codes, and centering keeps the codes for what differs between vectors rather than what
they share; embeddings often share a large common direction.

The dot product of two vectors expands into one integer dot product of their codes plus a few
terms stored with each vector, as in affine quantization (B. Jacob et al., "Quantization and
Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR 2018). AINT8
adapts that scheme to vector search: the offset and scale belong to each vector rather than to a
tensor; vectors are centered on one mean first, whose share of a dot product is folded into a term
per vector and a constant; the offset is a real number (the vector's midpoint) and the codes are
symmetric, stored as signed bytes, so the plain int8 dot-product kernels score them; and the
result is a float estimate of the similarity, reranked with exact scores.

Each vector is stored as one row: its codes and four floats (scale, offset, scale times the sum
of the codes, and the mean or length term), `dimension + 16` bytes, so a score reads one
contiguous row. The similarity is fixed when the quantization is created:

- `DOT_PRODUCT`: the vector as given.
- `COSINE`: the vector scaled to unit length first (zero vectors are rejected); the mean is the
  mean of unit-length vectors.
- `EUCLIDEAN`: the vector as given; the mean cancels in a distance, which is estimated as the
  distance between the two dequantized vectors.

Scores estimate the same similarity as `VectorSimilarityFunction.compare`, so AINT8 vectors plug
into the usual approximate-score-plus-rerank search.

## Build and search a live index

`StreamingAffineInt8Index` is a `StreamingIndex` that keeps the graph and an AINT8 row per vector,
but no full-precision copy: it reads the caller's vectors when a vector is added and when a search
reranks. Its only model is the mean. An index can start with one, typically from an earlier index
over the same kind of data, or cold:

```java
// cold: a graph over the caller's vectors, built and searched exactly, until 1024 vectors have
// been added; then the mean of a sample of them is fixed, every vector gets its row in the
// background while inserts continue, and the index switches to AINT8 scores without a rebuild
var options = new StreamingAffineInt8Index.Options(); // trainingCount 0 = 1024
var index = StreamingAffineInt8Index.coldStart(vectors, VectorSimilarityFunction.DOT_PRODUCT,
        scores -> new GraphIndexBuilder(scores, dimension, 32, 100, 1.2f, 1.2f, true, false), options);

// from any number of threads, once the vector at that ordinal is readable from `vectors`
index.add(ordinal);

// 10 results from 100 candidates found with AINT8 scores, reranked with exact scores
SearchResult result = index.search(query, 10, 100, Bits.ALL);

// once it has its mean, hand it to the next index over the same kind of data
var next = StreamingAffineInt8Index.withModel(nextVectors, index.model(), builders,
        new StreamingAffineInt8Index.Options());
```

The mean an index centers on is fixed for its life, so no vector is ever re-encoded. Meanwhile the
index keeps the running mean of every vector it adds; `model()` combines it with the mean the index
started from, weighted by their counts, and that is the mean the next index starts with. For
COSINE the means are of the vectors scaled to unit length, so the model carries the index's
similarity, and the next index takes it as its own. An index that never reaches its training
count stays a full-precision graph; `prepareForFlush()` never fixes a mean unless the index was
created with `Options.finishModelAtFlush`.

The lower-level pieces are public too: `AffineInt8Vectors` (the growing rows, safe for concurrent
inserts and searches) and its `buildScoreProvider()` for a `GraphIndexBuilder`, for bulk builds.

Scores of a node's neighbors are batched: a search gathers the unvisited neighbors' codes and
scores them in one call (`VectorUtil.int8DotProducts`).

## Write it to disk

An AINT8 index is written like any graph, with whatever on-disk layout the reader wants, encoded
from the full-precision vectors. AINT8 rows have two on-disk roles, and are never fused:

- **Rows beside the graph.** `AffineInt8Vectors.write` stores the rows in a file of their own, and
  `AffineInt8Vectors.load` reads them back into memory, where they score searches of the on-disk
  graph, reranked from its inline full-precision or NVQ vectors, as PQ codes beside a graph do.
- **Inline rows for reranking.** `InlineAffineInt8Vectors` (format 7) stores each node's row in
  its record, and `rerankerFor` uses them, as it uses NVQ vectors, to rerank searches scored by PQ
  or ASH codes.

```java
index.prepareForFlush();
index.builder().cleanup();
// Cleanup removed the deleted nodes; the writer numbers the rest 0..n-1, and the rows follow that order.
var oldToNew = OnDiskGraphIndexWriter.sequentialRenumbering(index.graph());
int[] newToOld = new int[oldToNew.size()];
oldToNew.forEach((oldOrdinal, newOrdinal) -> newToOld[newOrdinal] = oldOrdinal);
try (var writer = new OnDiskGraphIndexWriter.Builder(index.graph(), path)
        .withMapper(new OrdinalMapper.MapMapper(oldToNew))
        .with(new InlineVectors(dimension)).build()) {
    writer.write(Map.of(FeatureId.INLINE_VECTORS,
            node -> new InlineVectors.State(vectors.getVector(node))));
}
try (var out = new BufferedRandomAccessWriter(rowsPath)) {
    index.codes().write(out, OnDiskGraphIndex.CURRENT_VERSION, newToOld);
}
```

The graph is the one built with AINT8 scores; whatever is written beside or in it scores it on disk.

## Memory

An AINT8 index holds `dimension + 16` bytes per vector beside the graph, about a quarter of a
full-precision copy.
