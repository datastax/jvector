# Graph construction

JVector builds a Vamana-style graph (the algorithm behind DiskANN): each new node searches the
graph for its nearest neighbors, keeps a diverse subset of them, and links back to them. On top of
that base layer it can add an HNSW-style hierarchy. Construction is concurrent and incremental:
many threads can insert at once, and a graph can keep growing after it is first searched.

## Ways to build

| Approach | API | Use it when |
| --- | --- | --- |
| **Batch** | `builder.build(vectors)` | All vectors are available up front; inserts them in parallel and cleans up |
| **Incremental** | `builder.addGraphNode(node, ...)` from any number of threads, then `builder.cleanup()` | Vectors arrive over time, or you control the threads; `markNodeDeleted` and cleanup remove nodes |
| **Streaming ASH** | `StreamingASHIndex` | A database's live index: build and search while vectors arrive, holding only the graph and ASH codes, and move to newer ASH models without rebuilding |
| **Merge** | `OnDiskGraphIndexCompactor` | Combine several on-disk indexes into one; see [Compaction](compaction.md) |
| **Continue a graph** | `GraphIndexBuilder.builder(scoreProvider, dimension, existingGraph)` | Add to a graph that was built or loaded earlier |

`cleanup()` must run before a graph is written or handed to readers: it removes deleted nodes,
optionally refines the graph (below), trims every neighbor list back to the maximum degree, and then
reconnects any node that pruning left unreachable (see
[Reconnecting unreachable nodes](#reconnecting-unreachable-nodes)).

`StreamingASHIndex` can start with a trained model or cold. A cold index records the vectors it
is given and answers searches by scoring them exactly, while it keeps a uniform sample. Once
enough have arrived it trains its first model on the sample (or fixes a random projection), then
inserts the recorded vectors into its graph while new inserts continue; inserts never wait for
training. Later models re-encode the codes page by page; the graph is never rebuilt.

## What construction scores with

Every insertion is a search, so the representation used for scoring sets much of the build's
speed and memory.

| Scoring | Provider | Memory | Notes |
| --- | --- | --- | --- |
| Full vectors | `BuildScoreProvider.randomAccessScoreProvider` (or `builder(vectors, similarity, M)`) | The vectors, unless read from a file-backed source | Exact scores; simplest |
| Int8 vectors | `BuildScoreProvider.byteVectorScoreProvider` (or `builder(byteVectors, ByteVectorSimilarityFunction, M)`) | The signed int8 vectors, one byte per dimension | Exact scores; no compression. Write the index with the `InlineByteVectors` feature (format version 7) |
| PQ codes | `BuildScoreProvider.pqBuildScoreProvider` | PQ codes | Builds under a memory limit; see [Tutorial 3](tutorials/3-larger-than-memory-tutorial.md) |
| BQ codes | `BuildScoreProvider.bqBuildScoreProvider` | BQ codes | Cheapest scoring, coarsest graph |
| ASH codes, symmetric | `BuildScoreProvider.ashBuildScoreProvider`, inserting with `provider.searchProviderFor(node)` | ASH codes | Compares stored codes with each other; needs neither the source vectors nor query projection during insertion. The fastest ASH option |
| ASH codes, asymmetric | `ashBuildScoreProvider`, inserting with the original vector | ASH codes, plus each inserted vector while it is inserted | Scores the original vector against codes |

[ASH graph construction](ash-configuration.md#graph-construction) lists every ASH scoring policy,
and [Larger-than-memory indexes](larger-than-memory-indexes.md#construction) shows a complete
symmetric build that streams vectors from a file.

## Hierarchical or flat

| | Hierarchical (default) | Flat |
| --- | --- | --- |
| Layers | A base layer with every node, plus upper layers holding a random, shrinking sample of nodes, as in HNSW | The base layer only |
| Where a search starts | The top layer's entry node; each layer narrows the start for the next | One fixed entry node (the first node inserted) |
| Final refinement | Available (`refineFinalGraph`) | Not run: refinement applies only to graphs with upper layers |
| On disk | Upper layers are loaded into memory; the base layer can stay on disk | Nothing extra to load |

Each node's top layer is drawn at random, so the number of nodes in each upper layer falls by
about a factor of the degree per layer, and the upper layers add little memory. Searches start
closer to the query's region, so they usually take fewer steps. Keep the hierarchy unless you have
measured that a flat graph does as well on your data.

Hierarchy and refinement are set JVM-wide through `GraphIndexBuilderConfig` (also exposed over
JMX), or per builder through the deprecated constructors that take `addHierarchy` and
`refineFinalGraph`. In BenchYAML they are `addHierarchy` and `refineFinalGraph`, and
`upperLayerDegree` sets a different maximum degree for the upper layers; in the API,
`GraphIndexBuilder.builder(scoreProvider, dimension, maxDegrees)` takes one degree per layer.

## Reconnecting unreachable nodes

Pruning a neighbor list can drop the last edge that leads to a node, and no search can return a
node it cannot reach. At the end of `cleanup()`, JVector walks each layer from the entry node and
reinserts every node the walk did not reach: reached nodes nearby get edges to it, and it gets edges
back to them, so searches can both enter and leave its neighborhood. After `cleanup()`, every node
in every layer is reachable from the entry node. The repair never removes an edge another node
needs to stay reachable, keeps the maximum degree, and moves no node between layers.

It is on by default and runs only when nodes are unreachable, which pruning causes in most large
graphs. At 1M vectors it typically adds 0.2–0.6 s to `cleanup()`, more when pruning strands many
nodes (about 6 s for 8,400 nodes on 8 cores); at 10M it added under 2 s. Turn it off JVM-wide with
`-Djvector.reconnectOrphans=false` or `GraphIndexBuilderConfig.getInstance().setReconnectOrphans(false)`
(also over JMX); each builder reads the setting when it is created.

It runs inside `cleanup()`, and `OnDiskGraphIndexCompactor` runs the same repair over the base layer
of the graph it writes (see [Compaction](compaction.md)). Calling `removeDeletedNodes()` on its own does
not reconnect nodes; call `cleanup()` when every node must stay reachable.

## Settings

Degree, beam width, neighbor overflow and alpha trade build time and size against recall; see
[Tuning construction and search](tuning.md#construction-settings).
