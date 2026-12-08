# Tuning construction and search

Most of an index's recall, speed and size come from a handful of settings. Start from the
defaults below, measure on your own data with [BenchYAML](benchyaml-guide.md), and change one
setting at a time.

## Construction settings

| Setting | API | BenchYAML | Typical start | What it does |
| --- | --- | --- | --- | --- |
| Max degree | `M` in `GraphIndexBuilder.builder(..., M)` | `outDegree` | 32 | The most neighbors a node keeps. Higher raises recall and the cost of each search step, and makes the index larger and slower to build. |
| Beam width | `withBeamWidth` | `efConstruction` | 100 | How widely each insertion searches for neighbors. Higher builds a better graph more slowly. |
| Neighbor overflow | `withNeighborOverflow` | `neighborOverflow` | 1.2 | Extra neighbors a node may hold temporarily during construction. Larger values build more efficiently but use more memory. Must be at least 1.0. |
| Alpha | `withAlpha` | — | 1.2 | How aggressively neighbors are pruned for diversity. Above 1.0 keeps some longer edges, which helps search cross the graph; 1.0 is usually too strict. |
| Hierarchy | `GraphIndexBuilderConfig` | `addHierarchy` | on | Adds HNSW-style upper layers for faster entry into the graph; see [Hierarchical or flat](graph-construction.md#hierarchical-or-flat). |
| Refinement | `GraphIndexBuilderConfig` | `refineFinalGraph` | on | During cleanup, searches again for the neighbors of the nodes in the upper layers. Runs only on hierarchical graphs. |
| Reconnection | `GraphIndexBuilderConfig` (`-Djvector.reconnectOrphans`) | — | on | At the end of cleanup, reconnects any node pruning left unreachable from the entry node; see [Reconnecting unreachable nodes](graph-construction.md#reconnecting-unreachable-nodes). |

Construction scoring can use full vectors or compact codes. Building from ASH codes
(`ashBuildScoreProvider`, or `scoring: symmetric` in BenchYAML) needs neither the source vectors
nor query projection during insertion, which keeps build memory small; see
[Larger-than-memory indexes](larger-than-memory-indexes.md#construction) and
[ASH graph construction](ash-configuration.md#graph-construction).

## Search settings

A search returns `topK` results. With compressed traversal it first collects `rerankK`
candidates using the codes, then rescores them with the reranking vectors and keeps the best
`topK`:

```java
int topK = 10;
float overquery = 5.0f;                          // try 1, 2, 5, 10
int rerankK = (int) (topK * overquery);
// no threshold and no rerank floor
SearchResult sr = searcher.search(scoreProvider, topK, rerankK,
                                  Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY, Bits.ALL);
```

| Setting | API | BenchYAML | Effect |
| --- | --- | --- | --- |
| Overquery (rerank depth) | `rerankK` = `topK` × overquery | `topKOverquery` | The main recall knob. More candidates raise recall and lower throughput. |
| Threshold | `threshold` | — | Minimum similarity to return; `Float.NEGATIVE_INFINITY` means none. Don't use 0 for that: it drops results for `DOT_PRODUCT` on vectors that are not unit length and for compressed scores below 0. A threshold above 0 also stops the search once more results above it are unlikely, for "all matches above X" queries. `resume()` keeps it. |
| Rerank floor | `rerankFloor` | — | Candidates whose approximate score is at least this are reranked; `Float.NEGATIVE_INFINITY` reranks all `rerankK`. |
| Filter | `acceptOrds` (`Bits`) | — | Restricts results to accepted nodes. Very selective filters make searches visit more of the graph. |
| Search pruning | `GraphSearcher` option | `useSearchPruning` | Prunes traversal for supported scorers and similarities. |
| Queued execution (ASH) | `QueryPreparer`, `BatchingExecutor` | `queryExecution: queued` | Prepares waiting ASH queries together and bounds the work admitted; see [Integrating ASH queries](ash-query-integration.md). |

A sweep such as this one measures recall, throughput and latency at several rerank depths from
one build:

```yaml
search:
  topKOverquery:
    10: [1.0, 2.0, 5.0, 10.0]
    100: [1.0, 2.0]
```

### Adaptive termination (experimental)

`GraphSearcher.useAdaptiveTermination(true)` makes a top-K search stop by distance instead of
beam width: it stops when the best unexpanded candidate is more than `1 + gamma` times as far
from the query as the k-th best result found (default gamma about 0.005; pass another with
`useAdaptiveTermination(true, gamma)`). Scores are read back as true distances, so gamma means
the same for `DOT_PRODUCT`, `EUCLIDEAN` and `COSINE` and for vectors of any length. For dot
products the distance is measured from the query's length times the largest stored vector length,
which format version 7 stores; without it the standard rule decides. A search stops adaptively when
its score provider names a similarity (or its score function requires it), and the distance is the
index's similarity when the index knows it (see [UPGRADING](../UPGRADING.md)).

A search that stops adaptively expands at least the nodes the standard rule would and at most the
nodes a standard search with twice the beam would. It is off by default for search: with
compressed scores and reranking, raising the overquery has so far given more recall at the same
throughput. ASH graph construction uses it.

## A tuning order that works

1. **Fix the code size first.** It sets the memory budget and the accuracy ceiling; see
   [Choosing an index](choosing-an-index.md) and [Sizing](sizing.md).
2. **Sweep overquery** to find the recall you need at the lowest rerank depth.
3. **If recall tops out too low**, raise degree (for example 32 → 48 or 64) or beam width, or use
   a larger code; rebuild and sweep again.
4. **If builds are too slow**, lower beam width, build from compact codes, or give construction
   more cores.
5. **For indexes served from disk**, use page-aligned records and queued execution with one
   request per worker; see
   [Larger-than-memory indexes](larger-than-memory-indexes.md#serving-queries).

Report recall together with throughput and latency, measured with queries the index has not seen,
so the numbers reflect production behavior; see [Running benchmarks](benchmarking.md).
