# Numbering nodes your own way

An index's node numbers (ordinals) can be the caller's own: row ids, document positions, or any numbering the
caller already keeps. Searches then return the caller's numbers directly, and filters can be built from them, with no
translation table to keep or look up.

## Writing with your own numbering

Pass an `OrdinalMapper` (or a `Map` from built ordinal to written ordinal) to any graph writer. Its
`maxOrdinal()` sets the written ordinal range; `newToOld(n)` names the built node written at ordinal `n`.

```java
// built node i is written at the caller's ordinal rowIdOf(i)
var oldToNew = new HashMap<Integer, Integer>();
for (int i = 0; i < graph.size(0); i++) oldToNew.put(i, rowIdOf(i));
try (var writer = new OnDiskGraphIndexWriter.Builder(graph, path)
        .with(new InlineVectors(dimension))
        .withMap(oldToNew)
        .build()) {
    writer.write(states);
}
```

The random-access (`OnDiskGraphIndexWriter`), parallel (`OnDiskParallelGraphIndexWriter`) and sequential
(`OnDiskSequentialGraphIndexWriter`) writers all accept a mapper.

Compressed vectors kept beside the graph are written in the same order with
`codes.write(out, version, newToOld)`, where `newToOld[n]` is the built ordinal at written ordinal `n`. Every vector
type supports it: PQ, BQ, NVQ, ASH and AINT8, live or immutable.

## Gaps

An ordinal in `[0, maxOrdinal()]` that no node is written at (`newToOld` returns `OrdinalMapper.OMITTED`) is a gap:
for example, the row id of a row with no vector, or of a duplicate row the caller tracks itself. Gaps are supported
by every writer, every vector feature and layout, and the compactor, at on-disk versions 4 and above:

- A gap is written as a placeholder record. It is not a node: `containsNode` and `View.contains` are false for it,
  node listings skip it, and it is never the entry point or a search result.
- Gaps cost searches nothing. No edge points to a gap, so a search never reaches one, and no check runs for it.
  They take space: each gap has a record on disk, and a slot in the code arrays written beside the graph.
- What a gap's vector or code slot holds is unspecified, since nothing scores it.
- The compactor drops gaps, even when the caller's live-node bits mark them live; the merged output has none.

Versions 2 and 3 record no id upper bound, so a reader would lose the nodes numbered past the node count; every
writer rejects a mapper with gaps at those versions. Indexes written without gaps are unchanged.
