# Query tables and search lifetime

A PQ search scores nodes through a query table: one entry per subspace and centroid (subspaces × 256 floats, for
example 192 KB at 192 subspaces). Fused-PQ searches also use a buffer for a node's neighbor codes.

Earlier releases kept one table per PQ model per thread, for as long as the thread lived. A thread that searched many
indexes kept a table for each of them: threads × indexes × table size.

Now a score function **borrows** its table when it is created and **gives it back** when its search ends. Each thread
keeps its free tables for reuse, so a thread that reuses its searchers allocates nothing once warm, and the tables in
use follow the searches open at once rather than every index a thread has searched.

## The rules

- A search ends at `GraphSearcher.endSearch()`, at the searcher's next search with a different score provider, or at
  `close()`. Its score functions must not be used after that: a search or resume started with one throws
  `IllegalStateException`.
- A search and its resumes run on the thread that started it. Ending it on another thread (closing every worker's
  searcher from one thread, for example) is safe, but its buffers then go to the garbage collector, not back for reuse.
- A score function that is never given back is not a leak: the garbage collector reclaims its table. The cost is that
  the next search allocates a new one.

Most code needs no change. The patterns below show which do.

## Patterns

### Searcher in try-with-resources: no change

```java
try (var searcher = new GraphSearcher(graph)) {
    var ssp = new DefaultSearchScoreProvider(pqv.precomputedScoreFunctionFor(q, vsf), reranker);
    var result = searcher.search(ssp, topK, Bits.ALL);
}   // close() gives the table back
```

### Static helper: no change

```java
var result = GraphSearcher.search(q, topK, ravv, vsf, graph, Bits.ALL);   // closes its own searcher
```

### Searcher reused across queries: no change

Each search gives back the previous search's table, so a reused searcher (for example one per thread) allocates no
tables once warm.

```java
var searcher = searchers.get();
for (var q : queries) {
    var ssp = new DefaultSearchScoreProvider(pqv.precomputedScoreFunctionFor(q, vsf), reranker);
    results.add(searcher.search(ssp, topK, Bits.ALL));
}
searcher.endSearch();   // optional: give the last table back now rather than at the next search
```

Searchers that sit idle between queries hold their last table until their next search. Code that keeps many idle
searchers (one per index per thread, say) should call `endSearch()` when each query is done.

### Search, then resume: end the search when done

```java
var first = searcher.search(ssp, 10, Bits.ALL);
var more  = searcher.resume(10, 40);   // same table
searcher.endSearch();                  // no more resumes: give the table back
```

### Searcher created per query and not closed: close it

This still works, but each query now allocates a new table for the garbage collector to reclaim, where earlier
releases reused the thread's table for that index.

```java
// Before
var searcher = new GraphSearcher(index);
var result = searcher.search(ssp, topK, Bits.ALL);

// After: close it (or keep one searcher and reuse it)
try (var searcher = new GraphSearcher(index)) {
    var result = searcher.search(ssp, topK, Bits.ALL);
}
```

### PQ score function without a searcher: release it

Scoring directly (a brute-force scan, custom rescoring) works as before but allocates a table per call unless the
score function is released.

```java
// Before
var sf = pqv.precomputedScoreFunctionFor(q, vsf);
for (int i = 0; i < n; i++) scores[i] = sf.similarityTo(i);

// After
var sf = pqv.precomputedScoreFunctionFor(q, vsf);
try {
    for (int i = 0; i < n; i++) scores[i] = sf.similarityTo(i);
} finally {
    sf.release();
}
```

### Using a score function after its search ended: not allowed

```java
var sfA = pqv.precomputedScoreFunctionFor(qA, vsf);
searcher.search(new DefaultSearchScoreProvider(sfA), topK, Bits.ALL);
searcher.search(new DefaultSearchScoreProvider(pqv.precomputedScoreFunctionFor(qB, vsf)), topK, Bits.ALL);
sfA.similarityTo(42);   // sfA's search ended when the second search started
```

Earlier releases returned wrong scores here when both queries searched the same index (the two score functions shared
the thread's table). Now `sfA` has given its table back, and the call fails with a `NullPointerException`. Keep each
score function within its own search.

## Graph construction

`GraphIndexBuilder` releases the score functions it creates (inserts, rescoring, cleanup, loading), so building
needs no change.

## NVQ reranking

NVQ rerankers fill a per-thread scratch vector within each scoring call, shared by all indexes of the same shape.
There is nothing to release.
