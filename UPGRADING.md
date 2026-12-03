# Upgrading from 4.0.x to 4.1.x

## On-disk format version 7
- Version 7 of the on-disk graph format adds three features: fused ASH (`FeatureId.FUSED_ASH`), ASH codes
  stored in the graph alongside each node's neighbors; page alignment (`FeatureId.PAGE_ALIGNMENT`),
  written only when a graph writer builder is given `withPageAlignment(pageBytes)`; and inline int8
  vectors (`FeatureId.INLINE_BYTE_VECTORS`), each node's byte vector stored inline, one byte per
  dimension. It also stores the largest vector length that adaptive dot-product stopping needs: one float
  at the end of each serialized PQ model, and of the inline-vector and separated-vector feature headers.
  The inline int8 header stores it too, as the largest length of the stored byte vectors; nothing reads it
  yet, and int8 adaptive stopping, when added, must map it through int8 scores rather than the float rule.
  Otherwise a version 7 file has the version 6 layout. ASH models (`AsymmetricHashing`, `ASHVectors`) also
  require version 7 or later when they are written or loaded. A model stores its similarity and, for
  `EUCLIDEAN`, a scale unit (8 bytes in all); ASH models written before these fields existed cannot be
  loaded.
- Dot-product searches over indexes and PQ models written before version 7 stop by the standard rule,
  since their largest vector length is unknown; rewriting them at version 7 does not change that for codes
  encoded before, so a PQ model loaded from an older format keeps it unknown.
- JVector 4.0.x reads formats up to 6 and rejects version 7 files. `OnDiskGraphIndex.CURRENT_VERSION`,
  the default for `OnDiskGraphIndexWriter.Builder` and for `CompressedVectors.write(out)`, is now 7.
- To keep a rollback to 4.0.x possible, pass the version explicitly until every reader runs 4.1:
  `withVersion(6)` on graph writer builders and `write(out, 6)` for compressors and compressed vectors.
  Versions 6 and below still write inline vectors, NVQ, separated vectors and fused PQ exactly as before,
  and 4.0.x reads them. A version 6 writer rejects fused ASH, page alignment and inline int8 vectors, and
  ASH models reject version 6.
- `OnDiskGraphIndexCompactor` writes `CURRENT_VERSION` by default; pass `withVersion(6)` to keep a rollback
  to 4.0.x possible (its compressed sidecar is written at the same version). It does not compact page-aligned
  indexes or int8 indexes.

## New features
- Asymmetric Hashing (ASH) quantization, stored separately or fused into the graph (format version 7), with
  native FP16, FP32 and INT8 query projection and bounded queued query execution. See
  [ASH configuration and defaults](docs/ash-configuration.md) and
  [Integrating ASH queries into a database](docs/ash-query-integration.md).
- `AsymmetricHashing.setQueryOptions(ASHQueryProjection, maxBatchSize)` sets a model's query projection
  precision and batch size in code; the `jvector.ash.queryProjection` and `jvector.ash.queryBatchSize`
  properties remain the defaults.
- Page-aligned base-layer records for on-disk indexes: `withPageAlignment(pageBytes)` on graph writer
  builders places records so none crosses a page boundary, so serving a larger-than-memory index reads
  fewer pages per node. See
  [Building and serving larger-than-memory indexes](docs/larger-than-memory-indexes.md).
- ASH supports `EUCLIDEAN` and `COSINE` as well as `DOT_PRODUCT`. A model's similarity is chosen when it is trained,
  with `AsymmetricHashing.initialize(vectors, similarity, ...)`, and saved with it; its scorers reject any
  other similarity with `IllegalArgumentException`. The similarity is a required argument; there is no
  default. ASH does not require normalized vectors; `COSINE` normalizes them itself and throws
  `IllegalArgumentException` for zero vectors and queries, so callers must reject them first. `CompressedVectors.similarityFunction()` and
  `ScoreFunction.similarityFunction()` report a fixed similarity (null when the caller chooses it, as for PQ).
- JVector sets the native BLAS thread count for ASH training: one thread by default, or the size of the
  executor passed to `AsymmetricHashing.initialize(..., ForkJoinPool executor)`.

## Behavior changes
- `ramBytesUsed()` now counts caches created after loading, so its value can grow while an index is open;
  see [Retained memory accounting](docs/retained-memory-accounting.md).
- Saved (immutable) PQ vectors no longer build a scoring table per similarity function for graph-construction
  diversity checks, which took `subspaces × clusters × (clusters + 1) / 2` floats each (17 MB at 128 subspaces of
  256 clusters). Diversity scoring now reads one codebook copy per model, about 4 × clusters × dimension bytes, made
  on first use. `ramBytesUsed()` drops accordingly.
- `MutableBQVectors` is now safe for concurrent `encodeAndSet` and `setZero` calls
  ([#851](https://github.com/datastax/jvector/pull/851)). `setZero` now stores a code of the right length
  (it was 8× too long), and invalid ordinals throw `IllegalArgumentException`, as in `MutablePQVectors`.
  For subclasses, the protected `vectorCount` field is now an `AtomicInteger`.
- `cleanup()` now reconnects nodes that pruning left unreachable from the entry node, in every layer
  ([#863](https://github.com/datastax/jvector/pull/863)). At 1M vectors it adds about 0.2–0.6 s at the default
  overflow, more when many nodes are stranded. To turn it off, set `-Djvector.reconnectOrphans=false`, or call
  `GraphIndexBuilderConfig.getInstance().setReconnectOrphans(false)` before creating a builder. This setting is
  experimental.
- `OnDiskGraphIndexCompactor` makes the base layer of the graph it writes reachable from the entry node, since a
  merge can leave a node with no incoming edge (about one in ten thousand at 60M nodes on a four-way merge of built
  graphs). It writes level 0 in ordinal order and gives every node an in-edge from a smaller ordinal, so reachability
  follows by induction without walking the file; the nodes the merge left without one are linked from their own
  neighbours, or failing those from a nearby ordinal, replacing only edges no other node's chain depends on. It
  follows the same switch, or `withReconnect(false)` on the compactor. The builder's search-based repair runs on its
  own if any node could not be given such an edge, and on request with `-Djvector.compaction.verifyReconnect=true`,
  where it walks the result and repairs whatever it finds unreachable, which should be nothing. The merge's diversity selection also keeps a
  `(source, node)` gathered more than once just once, with its best score, before pruning, and a merge with a
  compressed sidecar under COSINE scores its cross-source searches through the PQ lookup table, as DOT_PRODUCT and
  EUCLIDEAN did, with exact rescoring after.
- `OnDiskGraphIndexCompactor.withHubCodes(bits)` and `withWalkCodes(bits)` (experimental, off by default) run parts of
  the merge on ASH codes: the hub map's cell assignment and probes against codes of the hubs, and the cell walk with
  each probing node as a code against the rows, which the full-precision scratch store then holds rotated by the walk's
  model. With walk codes the hubs use the walk's model at the walk's width. Also settable as
  `-Djvector.compaction.hubAshBits` and `-Djvector.compaction.walkAshBits`.
- `InlineVectors.recordWritten` is removed; a writer that serializes inline vectors itself writes them through
  `InlineVectors.writeInline`, which records the length. `VectorUtil.dotProductMulti` and its `VectorUtilSupport`
  default method, added in 4.0.2 for the compactor, are removed in favour of the bulk
  `VectorUtil.dotProduct(query, targets, count, results)`, which scores one query against many vectors as it did.
  `VectorCompressor` gains a default bulk `encodeTo(vectors, count, codes)` that an implementation may override.

# Upgrading from 3.0.x to 4.0.x

## New features
- Support for Non-uniform Vector Quantization (NVQ, pronounced as "new vec"). This new technique quantizes the values
  in each vector with high accuracy by first applying a nonlinear transformation that is individually fit to each
  vector. These nonlinearities are designed to be lightweight and have a negligible impact on distance computation
  performance.
- Support for hierarchical graph indices. This new type of index blends HNSW and DiskANN in a novel way. An
  HNSW-like hierarchy resides in memory for quickly seeding the search. This also reduces the need for caching the
  DiskANN graph near the entrypoint. The base layer of the hierarchy is a DiskANN-like index and inherits its
  properties. This hierarchical structure can be disabled, ending up with just the base DiskANN layer.
- The feature previously known as Fused ADC has been renamed to Fused PQ. This feature allows to offload the PQ
  codebooks from memory during search, storing them within the graph in a way that does not slow down the search.
  Implementation notes: The implementation of this feature has been overhauled to not require native code acceleration.
  This explores a design space allowing for packed representations of vectors fused into the graph in shapes optimal 
  for approximate score calculation. This new feature of graph indexes is opt-in but fully functional now. Any graph
  degree limitations have been lifted. At this time, only 256-cluster ProductQuantization can use fused PQ.
  Version 6 or greater of the file disk format is required to use this feature.


## API changes
- MemorySegmentReader.Supplier and SimpleMappedReader.Supplier must now be explicitly closed, instead of being
  closed by the first Reader created from them.
- OnDiskGraphIndex no longer closes its ReaderSupplier
- The constructor of GraphIndexBuilder takes an additional parameter which allows to enable or disable the use of the
  hierarchy.
- GraphSearcher can be configured to run pruned searches using GraphSearcher.usePruning. When this is set to true,
  we do early termination of the search. In certain cases, this can accelerate the search at the potential cost of some
  accuracy. It is set to false by default.
- The constructors of GraphIndexBuilder allow to specify different maximum out-degrees for the graphs in each layer.

### API changes in 3.0.6

These were released in 3.0.6 but are spiritually part of 4.0.

- `VectorCompressor.encodeAll()` now returns a `CompressedVectors` object instead of a `ByteSequence<?>[]`.
  This provides better encapsulation of the compression functionality while also allowing for more efficient
  creation of the `CompressedVectors` object.
- The `ByteSequence` interface now includes an `offset()` method to provide offset information for the sequence.
  any time the method `ByteSequence::get` is called, the full backing data is returned, and as such, the `offset()`
  method is necessary to determine the offset of the data in the backing array.
- `PQVectors` has been split into `MutablePQVectors` and `ImmutablePQVectors`.  Generally you will use `new MutablePQVectors()`
  directly, while `ImmutablePQVectors` will usually be accessed via `PQVectors.load` (whose signature has not changed).
  These changes allow PQVectors to represent compressed vectors more efficiently under the hood.
- `BQVectors` has similarly been split into mutable and immutable implementations.
- The `VectorCompressor.createCompressedVectors(Object[])` method is now deprecated in favor of the new API that returns
  `CompressedVectors` directly from `encodeAll()`.
- `PQVectors::getProductQuantization` is removed; it duplicated `CompressedVectors::getCompressor` unnecessarily

# Upgrading from 2.0.x to 3.0.x

## Critical API changes

If you only read one thing, read this!

- `GraphIndexBuilder` `M` parameter now represents the maximum degree of the graph,
  instead of half the maximum degree.  (The former behavior was motivated by making
  it easy to make apples-to-apples comparisons with Lucene HNSW graphs.)  So,
  if you were building a graph of M=16 with JVector2, you should build it with M=32
  with JVector3.
- Support for indexes over byte vectors has been removed. This is because the implementation
  was becoming increasingly specialized for float vectors, leaving byte vector support as a 
  secondary concern. This specializes many structures that were previously generic over vector type.
- JVector 3 adds several optional features to the on-disk storage format, but remains
  compatible with indexes written by JVector 1 and 2.


## New features
- Experimental support for native code acceleration has been added. This currently only supports Linux x86-64 
  with certain AVX-512 extensions. This is opt-in and requires the use of MemorySegment `VectorFloat`/`ByteSequence`
  representations.
- Experimental support for fused ADC graph indexes has been added. These work best in concert with native code acceleration.
  Without the NativeVectorizationProvider, results using fused ADC will be valid but performance will degrade.
  This explores a design space allowing for packed representations of vectors fused into the graph in shapes optimal
  for approximate score calculation. This is a new feature of graph indexes and is opt-in. At this time, only graphs with
  a maximum degree of 32 and 256-cluster ProductQuantization can use fused ADC.
- Support for larger-than-memory graph construction by using quantized vectors + rerank for the searches
  performed during construction.
- Support for Anisotropic Product Quantization as described in "Accelerating Large-Scale Inference with Anisotropic Vector Quantization"
  (https://arxiv.org/abs/1908.10396)
- `GraphIndexBuilder.markNodeDeleted` is now threadsafe
- `GraphIndexBuilder::removeDeletedNodes` is parallelized and significantly faster.

## API changes supporting new features
- `GraphIndexBuilder` and `GraphSearcher` scoring are encapsulated by `BuildScoreProvider` and `SearchScoreProvider`,
  respectively.  `BuildScoreProvider.randomAccessScoreProvider()` and `BuildScoreProvider.pqBuildScoreProvider()`
  offer convenient ways to construct a BSP from full-resolution vectors in memory or with PQ-compressed vectors
  with reranking, respectively.
- `addGraphNode(int node, VectorFloat<?> vector)` is now the preferred way to construct a graph incrementally.
- `GraphIndexSearcher::resume` is added to allow resuming a previous search from where it left off.
- `ProductQuantization::refine` allows fine-tuning a new PQ object with additional vectors, starting with an existing PQ
- Changes to KMeansPlusPlusClusterer to support Anisotropic PQ

## Refactored APIs
- `VectorFloat` and `ByteSequence` are introduced as abstractions over float vectors and byte sequences.
  These are used in place of `float[]` and `byte[]` in many places in the API. This is to permit the
  possibility of alternative implementations of these types. This requires changes to many internal/external API
  surfaces.
- `NodeSimilarity` has been removed.  `ScoreFunction` is now a top-level interface; grouping of functions
  for build and for search are now done by `BuildScoreProvider` and `SearchScoreProvider`.
  - BuildScoreProvider allows the creation of larger-than-memory indexes by using compressed vectors
    during graph construction.
  - Reranking is done using `ExactScoreFunction::similarityTo(int[])` rather than with a Map parameter.
    The map change is because we discovered that (in contrast with the original DiskANN design) it is more
    performant to read vectors lazily from disk at reranking time, since this will only have to fetch vectors for the topK 
    nodes instead of all nodes visited.  Additionally, the extra method taking `int[]` allows native implementations 
    to perform more work per FFM call.
  - `example/Grid.java` shows how to use these.
- `OnDiskGraphIndex`, `CachingGraphIndex`, and `GraphCache` have moved to the package `jvector.graph.disk`
- Writing graphs using the new feature (FusedADC) is performed with `OnDiskGraphIndexWriter`; see `OnDiskGraphIndex.write` for an example of how to use it
- `RandomAccessVectorValues::vectorValue` is deprecated, replaced by `getVector` (which has the same semantics
  as `vectorValue`) and `getVectorInto`.  The latter allows JVector to avoid an unnecessary copy when there
  is a specific destination already created that needs the data.
- `CompressedVectors::approximateScoreFunctionFor` is deprecated, replaced by `precomputedScoreFunctionFor`
  (which has the same semantics as `approximateScoreFunctionFor`) and `scoreFunctionFor`, which does not
  precompute partial similarities across the codebooks and is more suitable for cases when only a few
  similarities will be calculated.
- `VectorUtil.divInPlace` is replaced by its inverse, `VectorUtil.scale`
- `PoolingSupport` is removed in favor of direct usage of `ExplicitThreadLocal`
- `ExplicitThreadLocal` and `GraphIndexBuilder` implement AutoCloseable to make it easier to clean up pooled Views

## Other changes to public classes
- `FixedBitSet.nextSetBit` behaves as expected
- Removed vestigal references to node level in several places that were left over from old HNSW code
- Centering of binary quantization makes things worse, not better, and has been removed.  Saved BQ and BQVectors
  that have centering data will ignore it on load.

# Upgrading from 1.0.x to 2.0.x

## New features

- In-graph deletes are supported through `GraphIndexBuilder.markNodeDeleted`.  Deleted nodes
  are removed when `GraphIndexBuilder.cleanup` is called (which is not threadsafe wrt other concurrent changes).
  To write a graph with deleted nodes to disk, a `Map` must be supplied indicating what ordinals
  to change the remaining node ids to -- on-disk graphs may not contain "holes" in the ordinal sequence.
- `GraphSearcher.search` now has an experimental overload that takes a
  `float threshold` parameter that may be used instead of topK; (approximately) all the nodes with simlarities greater than the given threshold will be returned.
- Binary Quantization is available as an alternative to Product Quantization. Our tests show that it's primarily suitable for ada002 embedding vectors and loses too much accuracy with smaller embeddings.

## Primary API changes

- `GraphIndexBuilder.complete` is now `cleanup`.
- The `Bits` parameter to `GraphSearcher.search` is no longer nullable;
  pass `Bits.ALL` instead of `null` to indicate that all ordinals are acceptable.

## Other changes to public classes

- `NeighborQueue`, `NeighborArray`, and `NeighborSimilarity` have been renamed to
  `NodeQueue`, `NodeArray`, and `NodeSimilarity`, respectively.
