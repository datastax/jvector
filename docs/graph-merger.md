# Merging graphs within a memory limit

`GraphMerger` merges on-disk graphs into a new one, without building it from scratch and without loading the inputs. The caller sets how much memory a merge may use. It is experimental: its API may change.

[`OnDiskGraphIndexCompactor`](compaction.md) also merges graphs. Which to use:

| | `GraphMerger` | `OnDiskGraphIndexCompactor` |
|---|---|---|
| Memory | A limit that the caller sets, on and off the heap | Bounded by its design, but not by a setting |
| Reading | Long sequential reads, which can bypass the page cache | Through the graph's own readers |
| Working codes | Affine INT8, trained and dropped within the merge | Product quantization and full-precision vectors |
| Codes fused into the edges, compressed sidecars | Not supported | Supported |
| Nodes that lose every path from the entry node | Linked again | Not looked for |

## Usage

```java
var builder = GraphMerger.builder(VectorSimilarityFunction.COSINE)
        .source(MergeSource.of(graphA).withFile(pathA))
        .source(MergeSource.of(graphB).withFile(pathB))
        .workDirectory(directory);
long limit = Math.max(myLimit, builder.minimumMemory());

try (var merger = builder.memoryLimit(limit).build()) {
    MergeResult result = merger.merge(MergeOutput.to(output)).get(0);
    OrdinalMapper fromA = result.ordinals(0);
    int moved = fromA.oldToNew(17); // where node 17 of graphA is now
}
```

The graphs stay open until the merger is closed. The caller opens and closes them.

### Inputs

There may be any number, of different sizes, degrees and numbers of layers. All must have the same dimension and the similarity that the merger is given.

- `withFile(path)` lets the merger read the graph's file itself, in long pieces that bypass the page cache where the file system allows. Without it, everything is read through the graph's own reader, which is slower and fills the page cache. The graph may be a part of the file.
- `withVectors(vectors)` gives the full-precision vectors of a graph that does not hold them, for example one with NVQ vectors only. The output always holds full-precision vectors.

Graphs with codes fused into their edges are refused.

### Deleted nodes

```java
MergeOutput.to(output).withLiveNodes(0, liveInA).withLiveNodes(1, liveInB)
```

Nodes whose bits are not set are left out, and so are the edges to them. A node that loses edges this way gets new ones, from its own graph too if the other inputs cannot make up for them. The bits must not change while the merge runs.

### Ordinals

By default the output has no gaps, and the first input's nodes come first, in their order, then the second's, and so on. To choose the ordinals, give a function for every input:

```java
MergeOutput.to(output).withOrdinals(0, i -> rowOfA[i]).withOrdinals(1, i -> rowOfB[i])
```

No two nodes may get the same ordinal. One that no node gets becomes a gap, which takes as much space as a node.

Either way, `MergeResult.ordinals(source)` maps each input's ordinals to the output's; a node that was left out maps to `OrdinalMapper.OMITTED`.

The inputs may have [gaps in their ordinals](ordinal-mapping.md). Bits set at a gap do no harm.

### Formats

The inputs may be of any on-disk format version from 2 on, also different ones in one merge. The output is written in the current version, or in the one that `MergeOutput.withFormatVersion` sets. Versions 2 and 3 hold a single layer and no gaps, so they are refused if an output needs either.

Versions 2 and 3 do not record the largest ordinal. Releases that still wrote gaps in those versions left graphs that seem to end at the number of nodes, which hides the nodes after it. The merger looks at the record after the last known one, and if it seems to belong to the graph, counts the nodes until it has found them all. That reads such a graph's base layer once more. Other graphs cost one small read.

### Memory

`memoryLimit` covers what a merge holds on the heap and off it, and output that waits in the page cache to be written. It does not cover the input graphs, which the caller loaded, or the JVM's own memory. So the heap must leave room for the limit.

`minimumMemory()` is the least that these inputs can be merged with. A lower limit is refused. A higher one makes the merge faster, up to a point.

### Working directory

Temporary files go into `workDirectory`, which must exist. They take a few times the inputs' size at most, and are deleted when the merge ends, also when it fails. A fast local disk is best: most of the reading and writing happens there.

### Several outputs

```java
merger.merge(MergeOutput.to(low).withLiveNodes(0, lowInA).withLiveNodes(1, lowInB),
             MergeOutput.to(high).withLiveNodes(0, highInA).withLiveNodes(1, highInB))
```

All outputs of a call share one pass over the inputs and every stage of the merge. So the time depends on their total size, and hardly on how many there are. Calling `merge` once for each output takes longer, because each call trains and reads the inputs again.

A node may go into several outputs. Outputs may have different format versions.

`minimumMemory(outputs)` is what they need to be made together. With less, but enough for each, the merger makes them in several passes.

An output whose nodes are scattered over the inputs takes longer to write than one whose nodes are together, because its vectors are read from between those of the others.

### Failures

Settings and inputs that cannot work are refused with an `IllegalArgumentException` that says which input and why, before any work is done. If a merge fails later, its temporary files are deleted; an unfinished output is left for the caller to delete.

A merger may be used by many threads. Its merges run one at a time, each on all processors.

## How it works

Each stage reads its input in order, works on all processors, and writes in order. `MergeMonitor` reports their progress.

1. **Train.** A sample of the vectors gives the working codes (Affine INT8, one byte per dimension) and a set of cluster centers.
2. **Scan and order.** Every input is read once. Each node is encoded and assigned to its nearest clusters. Nodes are then ordered by output, and in each output by cluster, so that those near each other in space are near each other on disk. The upper layers are merged in memory.
3. **Sort by position.** An external sort puts the codes and edges into that order. Edges to nodes that are left out, or go to another output, are dropped.
4. **Remote vectors.** The order is cut into intervals that fit in memory. Each gets copies of the codes that its edges lead to outside it.
5. **Prune.** Each node is compared with the other inputs' nodes in its nearest clusters. The best of those and its present neighbors go through the diversity rule that graph construction uses.
6. **Reconcile.** Every new edge is offered to the node it leads to, which chooses its edges again.
7. **Reconnect.** A walk from the entry node finds the nodes that cannot be reached, and links them again.
8. **Write.** The edges are written with the full-precision vectors, which are read from the inputs a second time and never held in memory as a whole.

## Tests

| What | Where |
|---|---|
| Each stage's output against a direct computation | `TestSourceScan`, `TestMergeStages`, `TestNearestAffineInt8`, `TestDiversitySelector`, `TestExternalSorter` |
| Every similarity, vectors of any length, degrees, alphas, layers | `TestGraphParameters` |
| The memory limit, and that it does not change the graph | `TestMemory` |
| Unreachable nodes | `TestReconnect` |
| Settings, refusals, threads, results | `TestGraphMerger` |
| 1 to 16 inputs, unequal inputs, deleted nodes, gaps | `TestManySources` |
| 1 to 8 inputs into 2 to 8 outputs, scattered and unequal outputs, nodes in several outputs, chosen ordinals | `TestManyOutputs` |
| Every format into every format | `TestFormats` |
| Files written by release 4.0.0-rc.8, graphs that are a part of a file, damaged files | `TestOldGraphs` |

`TestManySources`, `TestManyOutputs` and `TestFormats` compare recall with graphs built from scratch from the same vectors. A new format version needs an entry in `TestFormats.FORMATS`; a test fails until it is there.
