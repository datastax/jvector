# Graph Index Compaction

`OnDiskGraphIndexCompactor` merges multiple on-disk HNSW graph indexes into a single compacted index. This is useful in write-heavy workloads where data is continuously ingested into small segment indexes that accumulate over time; periodically compacting those segments into one larger index improves search throughput and recall without rebuilding from scratch.

## Overview

```
source[0].index  ─┐
source[1].index  ─┤──► OnDiskGraphIndexCompactor ──► compacted.index
source[N].index  ─┘
```

Each source is an `OnDiskGraphIndex` with an associated `FixedBitSet` marking which of its nodes are live (not deleted). The compactor merges all live nodes into a single graph, assigns the output ordinals (dense over the live nodes, grouped by region), and retrains the Product Quantization codebook for outputs that carry one.

## Usage

```java
List<OnDiskGraphIndex> sources = List.of(index0, index1, index2);

// Mark all nodes live (no deletions)
List<FixedBitSet> liveNodes = sources.stream()
    .map(s -> { var bs = new FixedBitSet(s.size()); bs.set(0, s.size()); return bs; })
    .collect(toList());

var compactor = new OnDiskGraphIndexCompactor(
    sources, liveNodes,
    VectorSimilarityFunction.COSINE,
    /* executor= */ null                  // null = use by default shared threadpool in compactor
);

compactor.compact(Path.of("compacted.index"));

// Where every source node landed, one mapper per source: oldToNew(i) is the output ordinal of
// source node i, or OrdinalMapper.OMITTED for a deleted node.
List<OrdinalMapper> mapping = compactor.ordinalMappers();
```

### Output ordinals

By default the compactor assigns the output ordinals. Live nodes are numbered `0 .. live - 1`, sources in ascending-size order, and within a source by the region of the merged hierarchy each node descends to, so nodes that are close in vector space get adjacent ordinals: records are written sequentially, every cell's members are contiguous (the cell join below relies on this), and consecutive nodes explore the same neighbourhood of every target. Callers that keep external references to nodes (a row id to ordinal table, for instance) translate them through `ordinalMappers()` after `compact` returns.

A caller whose own structures need another order (ordinals ascending by an external id, say) can choose the output ordinals instead, rather than rewrite the graph afterwards:

```java
// outputOrdinals.get(s)[i] is the output ordinal of node i of source s; the live nodes of all the
// sources take every ordinal 0 .. live - 1 exactly once, and what a deleted node is given is not read
compactor.withOutputOrdinals(outputOrdinals).compact(outputPath);
```

The merge is unchanged: it still runs on its own ordinals, and only what is written is renumbered, in the records, the neighbour lists, the upper layers, the entry node and the compressed sidecar; `ordinalMappers()` then reports the caller's ordinals. The level-0 records come out of the merge in its own order, so they are placed through a mapping of the level-0 section rather than written in sequence. For an output streamed to an `IndexWriter` that section is assembled in the work directory first and then copied out in order, which needs as much more space there as the level-0 records take.

### Output format version

The sources may be of any on-disk format version the reader supports (2 to 6); the compactor detects each source's version from its file. The output is written at `OnDiskGraphIndex.CURRENT_VERSION` unless `withVersion(int)` asks for another one, so by default a compaction also upgrades old sources. An output that carries fused PQ needs version 6, and one with upper layers version 4 or above; a version that cannot hold the output is rejected when `compact` starts. A sharded compaction writes every shard at the version of the compactor the session was opened on. A compressed sidecar written beside the graph (`compact(graphPath, compressedPath)`) serializes its merged compressor at the same version, so the two files always share one; a PQ with an anisotropic threshold needs version 3 or above, and `compact` rejects a lower version before it starts.

### Handling Deleted Nodes

Deleted nodes are excluded from the output by marking them as `false` in the corresponding `FixedBitSet`; they get no output ordinal (`ordinalMappers()` reports `OrdinalMapper.OMITTED` for them).

```java
// Example: every 5th node is deleted
FixedBitSet live = new FixedBitSet(source.size());
for (int i = 0; i < source.size(); i++) {
    if (i % 5 != 0) {
        live.set(i);
    }
}
```

### Vectors supplied by the caller

By default the compactor reads every vector from the sources' `INLINE_VECTORS` feature. A caller that already stores its vectors elsewhere can write its graphs topology-only, with `InlineVectors` of dimension 0, and supply the vectors at compaction time instead, one `RandomAccessVectorValues` per source, indexed by that source's own ordinals:

```java
List<RandomAccessVectorValues> vectors = List.of(vectors0, vectors1, vectors2);

var compactor = new OnDiskGraphIndexCompactor(
    sources, vectors, /* sourceCompressed= */ null, liveNodes,
    VectorSimilarityFunction.COSINE,
    /* executor= */ null
);
compactor.compact(Path.of("compacted.index"));
```

Every vector the compaction reads then comes from the caller: the merge store, PQ retraining, and the cross-source searches. The graphs supply only topology and their other features, such as `FUSED_PQ`, and a compressed sidecar works as usual with `compact(graphPath, compressedPath)`. The output stores what the sources stored: a topology-only merge writes a topology-only output, and when the sources do store vectors, the supplied ones replace them in the merge and in the output.

Each `RandomAccessVectorValues` spans its source's `getIdUpperBound()` ordinals but is only asked for the live ones, so a store that has already let go of its deleted vectors can supply them. The cross-source searches still walk through deleted nodes and score them to find their way, so a deleted node is scored by a live node of its neighbourhood: its first live neighbour, else a live neighbour of one of its neighbours, else any live node of its source. On random 64-dimensional data with a third of the nodes deleted this costs about 0.4 points of recall@10 against the deleted vectors themselves; sources with `FUSED_PQ` traverse on their codes and never score a deleted node at all. All of them share one dimension, which must equal the stored one when the sources store vectors. They are read concurrently from the compaction pool, each thread through its own instance from `threadLocalSupplier()`. Topology-only sources without supplied vectors are rejected.

### Writing to a caller-provided output

`compact(Path)` writes a local file, and uses it as working space too: the merge store and the code caches live in scratch sections past the end of the graph until it truncates them, and the spill files sit next to it. A caller that keeps its graphs in its own storage (pages of a database file, a checksummed segment) can instead hand the compactor an `IndexWriter` and a work directory:

```java
try (IndexWriter out = openMyOutput()) {
    compactor.compact(out, Path.of("/tmp/compaction"));
}
// read it back from where it started
OnDiskGraphIndex compacted = OnDiskGraphIndex.load(myReaderSupplier, startPosition);
```

The graph is written strictly sequentially, starting at the writer's current position, and is the same graph `compact(Path)` writes; only the footer's pointer to the header copy differs, since it is an absolute offset in the output. Level-0 records are computed in parallel batches that finish out of order, so a batch that finishes early waits in memory for the ones before it; the output ordinals follow the processing order, so what waits is bounded by the batches in flight. The scratch sections go to a file in the work directory and the spill files next to it; both are deleted before `compact` returns, whether it succeeds or fails, and they need about as much space as the merged graph. The output is left open for the caller.

With a compressed sidecar, `compact(graphOutput, compressedOutput, workDirectory)` writes the merged compressed vectors to the second `IndexWriter` the same way.

### Compacting into several outputs (sharding)

A compaction that splits its output, such as one writing each token range to its own file, can run as N separate compactions, one per output, each over all the sources with only that output's nodes marked live. That repeats per output what does not depend on the output: every one of them trains the codebooks again, on its own slice. A sharded compaction session does it once: the compactor is built over everything that may be written, and each shard is merged by its own `compactShard` call, with that shard's nodes as the live set. The codebooks are trained by the first shard that needs them, on the live nodes of every shard together, and reused by the rest.

```java
// liveNodes: the live nodes of ALL the shards together
var compactor = new OnDiskGraphIndexCompactor(sources, liveNodes, VectorSimilarityFunction.COSINE, null);
var session = compactor.sharded();

// shardNLiveNodes: per source, the nodes of shard N, a subset of liveNodes
List<OrdinalMapper> shard0 = session.compactShard(shard0LiveNodes, output0);   // shard0.get(s).oldToNew(n): ordinal of source s's node n in output0, or OMITTED
List<OrdinalMapper> shard1 = session.compactShard(shard1LiveNodes, output1);   // every shard has its own mapping
```

Shards may become known one at a time (each output is closed as its rows arrive); the session does nothing until the first call. Sources that ship a compressed sidecar use the `compactShard` overload that also takes the compressed path. Each shard is otherwise an ordinary merge of its own nodes: its upper layers, cells, ordinals and merge store are its own, and its cost follows its node count. Since a shard holds a small part of every source, each source is sparse in it; see "Sparse sources" below.

Vectors supplied by the caller work in a session as they do in a single compaction. Shards are written to files only, and a session refuses `withOutputOrdinals`, which numbers the nodes of one output.

Measured on two 1M-node sources (1024 dimensions, cosine, degree 32) split into M shards by a hash of the row, total wall time and recall@10 over all shards (8 cores):

| M | one compaction per shard, retained same-source edges only | one session, same-source join off | one session | rebuild of every shard |
|---|---|---|---|---|
| 4 | 454 s, 0.781 | | 566 s, 0.825 | 876 s, 0.836 |
| 16 | 981 s, 0.823 | 300 s, 0.821 | 567 s, 0.894 | 946 s, 0.903 |
| 64 | 1203 s, 0.875 | 335 s, 0.875 | 627 s, 0.945 | 886 s, 0.947 |

Training once removes the growth with M (the two codebooks take 43 s once instead of about 14 s per shard at M = 64); the same-source join costs about as much again as the rest of the merge and brings the recall to within a point of a rebuild.

## Algorithm

### Ordinal assignment

Each source assigns its own local ordinals. The compactor merges the upper layers first (see "Hierarchical Levels"), then builds the output mapping: sources in ascending-size order, and within a source by the level-1 node of the merged hierarchy each node descends to (an exact greedy descent through the merged upper layers, refined by a width-8 beam over level 1, keyed by a breadth-first walk position over the merged level-1 graph). When no source has an upper layer there are no cells, and level 0 falls back to the graph search.


### PQ Retraining

If the sources carry PQ (FusedPQ, or a compressed sidecar), the compactor retrains the Product Quantization codebook on the combined dataset and re-encodes every live node for the output. This is done by `PQRetrainer`, which
performs **balanced proportional sampling** across all sources (up to `ProductQuantization.MAX_PQ_TRAINING_SET_SIZE` vectors total, at least 1000 per source).

The retrained codebook starts from the first source's model (the first in the list given to the constructor) and keeps its settings: subspaces, centroids per subspace, centering and anisotropic threshold. The other sources' PQ settings are not compared; their nodes are re-encoded under the merged model from their vectors, so the merged settings follow the source order. Sources built with the same settings, such as every segment of one index, merge the same in any order. An anisotropic model is refined with anisotropic k-means, which takes longer than an unweighted refinement.

The merge itself does not run on these codes: whatever the sources carry, it runs on the vectors (see "The merge store" below), so the input type determines the output format and nothing else.


### Neighbor Selection (per node)

For each live node at each graph level, the compactor gathers a candidate neighbor pool and then applies diversity selection:

**1. Gather from same source** (`gatherFromSameSource`)\
Iterate the node's existing neighbors in its source index. Filter out deleted nodes. Score each with the similarity function. No graph search — neighbors are already precomputed.

**2. Gather from other sources** (`gatherFromOtherSource`)\
Keep the top `searchTopK` candidates per larger target, scored exactly: at level 0 through the cell join described below, at the upper levels through a graph search of the target. The graph search also stands in at level 0 for a node without a cell; when the target carries PQ codes the traversal scores through them and the top candidates are rescored exactly, otherwise the traversal is exact.

```
searchTopK  = max(2,  ceil(degree / numSources) * 4)
```

- *Level 0* uses pair-asymmetric cross-linking. Sources are processed smallest first, one source at a time. A node gathers candidates only from the sources **larger** than its own, through the **cell join**. Every candidate is also *offered back* to the node it found, with its exact score: since similarity is symmetric, the offer is exactly the candidate that node's own scan of the smaller source would have produced. Each node holds up to 16 offer slots, kept in a banded, spill-to-disk buffer so peak memory is independent of node count. When a source's turn comes, its nodes union the offers they received with their retained same-source edges and their own candidates before diversity selection. The largest source gathers nothing itself; a node of it that received no offers keeps its retained edges unchanged and skips selection entirely.
- *Level L > 0*: the compactor first descends greedily from the source's entry point through each level above L (one `searchOneLayer` call with topK=1 per level, feeding the result into the next via `setEntryPointsFromPreviousLayer()`), then performs the full beam search at level L. This mirrors standard HNSW construction and gives a much better starting point than jumping directly to level L from the global entry node.


**Sparse sources: the same-source join**\
Step 1 keeps only the live neighbours, and nothing replaces the dead ones. That is the right economy while most of a source is live, since the source's own graph already holds its same-source edges. It fails when a source's live nodes are a minority, which is every source of a shard (a shard of M keeps 1/M of each): a node then keeps `degree × live fraction` of its same-source edges, and the output is close to bipartite between the sources. So in a sharded compaction a source with fewer than half of its nodes live is also searched for the node's own neighbours, exactly as another source is: at level 0 it is one more target of the cell walk (the largest source, which otherwise scans nothing, scans itself), at the upper levels and in merges without cells one more graph search. The node itself and the neighbours it retained are dropped from the result, and no reverse offers are made within a source, since every node of it runs the same scan. An ordinary `compact` never joins a source with itself, however many of its nodes are deleted: its cost and output are unchanged by this.

**3. Diversity selection** (Vamana-style)\
Candidates are sorted by exact score (descending). The compactor selects up to `maxDegree` diverse neighbors using an adaptive alpha. At level 0 the pairwise comparisons between a candidate and the already-selected neighbours run on vectors decoded from the wide code (below), and the candidate's pruning threshold is recomputed against the node from the same decoded vector, so both sides of the inequality carry the same quantization bias; the ordering itself always uses the exact scores.

```
for alpha in [1.0, 1.2]:
    for each candidate c (highest score first):
        if c is already selected: skip
        if ∀ selected neighbor j: similarity(c, j) ≤ threshold(score(c), alpha):
            select c
    if |selected| == maxDegree: stop
```

`threshold(s, alpha)` is `s × alpha` for `s ≥ 0` and `s ÷ alpha` for a negative `s` (DOT_PRODUCT on vectors that are not unit length), so a larger alpha always keeps more candidates; the graph builder uses the same threshold (`VamanaDiversityProvider.diversityThreshold`). When the score and the similarity have the same sign this is Vamana's RobustPrune; with mixed signs the candidate is pruned, at every alpha, only if its score is the negative one.

### Cell join

With an upper layer in any source, level-0 candidates come from a scan rather than a search. The output ordinals group every source's nodes by the level-1 node of the merged hierarchy they descend to, their *cell* — every source's level-1 nodes are cells, so the partition is as fine as the merged index's own level 1; each source's nodes of a cell form a contiguous ordinal range, so their vectors are contiguous in the merge store (the inverted lists of an IVF index whose centroids are the merged level-1 nodes). Level 0 is processed in ranges of consecutive ordinals: for each node of a range a width-64 beam over the merged level-1 graph, seeded at the node's own cell, picks its probe cells (at most 4,096 members per larger source, best cells first; the beam is wide because the merged cells are small, and it must rank enough of them to fill the budget); the range's (cell, node) pairs are then inverted so that each probed cell of each larger source is streamed once and every vector in it is scored against all the range's nodes that probe it (eight queries per pass, the queries kept in L1), keeping each node's best `searchTopK` by exact score. Survivors enter the unchanged pipeline (reverse offers, diversity, write). Nodes without a cell, and merges where no source has an upper layer, use the graph search.

### The merge store

Before level 0 is written, every live vector is copied once into a scratch region of the output file at its output ordinal (`4 × dimension` bytes per node; truncated away when the merge finishes). The cell scan streams it, and survivors, retained edges and offered candidates take their vectors from it, so no source record is read for a candidate during level 0 and every score the output is written from is exact. Outputs that carry PQ (FusedPQ, or a sidecar) get a second cache from the same pass holding the retrained codes by output ordinal: record writes copy neighbour codes from it instead of re-encoding per edge, and for sidecar sources (`compact(graphPath, compressedPath)`) it becomes the merged compressed vectors file.

### Wide code

The compactor also trains a product quantization with four dimensions per subspace (`max(8, dimension / 4)` subspaces of 256 centroids, capped at the dimension: 192 bytes per node at 768 dimensions) and encodes every live node into a third cache in the same pass. It serves one purpose: the pairwise diversity comparisons at level 0, where a candidate's vector is decoded from its code rather than read from the merge store, so a node's selection touches one row per candidate instead of one per (candidate, neighbour) pair. Candidate scores against the node stay exact. The coarser code also collapses near-duplicates onto one code, which the diversity rule then prunes, so the degree is spent on distinct neighbours; a finer two-dimensional code kept them apart and merged to lower recall.

### Hierarchical Levels

Level 0 (base layer) stores inline vectors, FusedPQ codes, and the neighbor list. Upper levels store only the neighbor list (plus PQ codes at level 1 for cross-level searching).

The upper layers are merged before level 0: for each live upper-layer node the compactor keeps its retained same-source edges, adds candidates from a greedy descent and a beam search in every other source's upper layers, and diversity-selects the result. The merged lists are held in memory (a few per cent of the nodes) until the ordinals exist, and the merged level 1 — every source's level-1 nodes with their merged edges — is the cell hierarchy the ordinal assignment and the cell join run on. Its adjacency and the levels above it stay on the heap; the level-1 vectors (about 3 % of the dataset) are written once to a file beside the output and read through a read-only mapping, so they are page cache rather than a fixed heap cost. They are written after level 0.

Processing is batched per source and run in parallel across sources using a `ForkJoinPool`. A backpressure window keeps at most `taskWindowSize` batches in-flight at once, bounding memory use.

### Entry Node

The output's max level is the highest level that still has a live node: a merged level that came out empty (a shard, or a heavily deleted source, can miss every node of the sources' top levels) is dropped. The entry node of the compacted graph is:
1. The designated entry node of the first source that reaches the output's max level, if it is live.
2. Otherwise, the first live node found at that level, scanning those sources in order.

## Benchmarking

Use `CompactorBenchmark` (in `benchmarks-jmh`) to measure compaction performance. See `benchmarks-jmh/src/main/java/io/github/jbellis/jvector/bench/CompactorBenchmark.md` for full instructions.

### Default: partition and compact in one run

Adjust `-Xmx` to fit the dataset in memory (e.g., 220g for large datasets).

```bash
java -Xmx220g --add-modules jdk.incubator.vector \
  -cp benchmarks-jmh/target/compactor-benchmark.jar \
  io.github.jbellis.jvector.bench.CompactorBenchmark \
  -p workloadMode=PARTITION_AND_COMPACT \
  -p datasetNames=<dataset> \
  -p numPartitions=4 \
  -p splitDistribution=UNIFORM \
  -p indexPrecision=FUSEDPQ \
  -wi 0 -i 1 -f 1
```

### Measuring the heap memory footprint

To measure compaction's true heap footprint — without the dataset occupying heap — run the two steps separately.

> **Note:** `measureRecall` defaults to `true`. With the default, even `COMPACT` mode loads the dataset's query vectors and ground truth and runs a search after compacting, which adds heap usage. Set `-p measureRecall=false` so the heap reflects only the compactor itself.

**Step 1: build partitions** (dataset in memory, large heap required)

```bash
java -Xmx220g --add-modules jdk.incubator.vector \
  -cp benchmarks-jmh/target/compactor-benchmark.jar \
  io.github.jbellis.jvector.bench.CompactorBenchmark \
  -p workloadMode=PARTITION \
  -p datasetNames=<dataset> \
  -p numPartitions=4 \
  -p splitDistribution=UNIFORM \
  -p indexPrecision=FUSEDPQ \
  -wi 0 -i 1 -f 1
```

**Step 2: compact only** (dataset not loaded; use a small heap to measure the compactor's footprint)

```bash
java -Xmx5g --add-modules jdk.incubator.vector \
  -cp benchmarks-jmh/target/compactor-benchmark.jar \
  io.github.jbellis.jvector.bench.CompactorBenchmark \
  -p workloadMode=COMPACT \
  -p measureRecall=false \
  -p datasetNames=<dataset> \
  -p numPartitions=4 \
  -p splitDistribution=UNIFORM \
  -p indexPrecision=FUSEDPQ \
  -wi 0 -i 1 -f 1
```

`COMPACT` with `measureRecall=false` skips dataset loading entirely, so `-Xmx5g` is sufficient even for large datasets. This confirms that the compactor itself — not the dataset — drives heap usage.

Key `workloadMode` values:

| Mode | Description |
|---|---|
| `PARTITION_AND_COMPACT` | **(default)** Build partitions, compact them |
| `PARTITION` | Build N partition indexes and exit; use before `COMPACT` |
| `COMPACT` | Compact existing partitions |
| `BUILD` | Build one index over the full dataset |

Results are written as JSONL to `target/benchmark-results/compactor-*/compactor-results.jsonl`. The `durationMs` field records only the compaction time (not dataset loading or JVM startup). When `measureRecall=true`, each result also includes `recall`, `avgSearchLatencyMs`, and `p99SearchLatencyMs` from searching the compacted graph.

Comparison against build-from-scratch (results averaged over three runs).

- Build from scratch: build with PQ, search using FusedPQ with FP reranking.
- Compaction: build source partitions with PQ, compact using FusedPQ with FP rescoring, search using FusedPQ with FP reranking. Source partitions are based on a Fibonacci distribution with 4 partitions.

| Dataset               | Dim  | Build from Scratch | Compaction | Delta  |                                                                                
  |-----------------------|-----:|-------------------:|-----------:|-------:|
| cap-6M                |  768 |              0.626 |      0.619 | -0.008 |                                                                                
| cap-1M                |  768 |              0.656 |      0.656 |  0.000 |                                                                                
| gecko-100k            |  768 |              0.690 |      0.701 | +0.011 |                                                                                
| e5-small-v2-100k      |  384 |              0.572 |      0.586 | +0.014 |                                                                                
| ada002-1M             | 1536 |              0.687 |      0.703 | +0.016 |                                                                                
| e5-base-v2-100k       |  768 |              0.676 |      0.692 | +0.016 |                                                                                
| cohere-english-v3-10M | 1024 |              0.544 |      0.561 | +0.017 |                                                                                
| e5-large-v2-100k      | 1024 |              0.686 |      0.703 | +0.017 |                                                                                
| ada002-100k           | 1536 |              0.751 |      0.769 | +0.018 |                                                                                
| cohere-english-v3-1M  | 1024 |              0.593 |      0.612 | +0.019 |    

# Heap memory footprint

All datasets above can be compacted under `COMPACT` with `measureRecall=false` and `-Xmx5g`. In addition, compaction successfully scales to a dataset with 2560 dimensions and 10M vectors under the same heap constraint.

