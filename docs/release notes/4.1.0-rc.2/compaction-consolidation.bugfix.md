### Compaction Reconnects Unreachable Nodes and Runs on the Shared Scoring Paths

**Description**

Merging on-disk graphs with `OnDiskGraphIndexCompactor` selects each node's edges on its own, so a node whose every
incoming edge lost out to diversity pruning is left unreachable from the entry node, and no search can return it. On a
four-way merge of built graphs this was about one node in ten thousand at 60M nodes, and about one in a hundred on
small merges. The compactor now proves the base layer reachable as it writes it: level 0 is written in ordinal order
and every node receives an in-edge from a node of smaller ordinal, so reachability follows by induction from the first
node, which the entry node links to. The nodes the merge left without such an edge are linked from their own
neighbours in the finished file, or failing those from a nearby ordinal, each fused feature's inline code rewritten
with the edge, without removing an edge another node's chain depends on and without exceeding the degree; only those
records are touched, where a walk of the file to find unreachable nodes read the whole graph at random under a memory
cap. The builder's tree-safe reconnect (`GraphReconnector`, shared with `GraphIndexBuilder.cleanup()`) runs on its own
when a node could not be given such an edge, and on request behind `-Djvector.compaction.verifyReconnect=true`, where
it walks the result and repairs whatever it finds unreachable. The repair covers the base layer, where every node
lives; the upper layers are the sources' merged, with deleted nodes removed, and serve only as the search's descent.

The merge's diversity selection keeps a `(source, node)` gathered more than once just once, with its best score,
before pruning, where it used to reject the later copy after the first was selected; this is a deliberate change.
The merge also computes its scores through the library's own paths rather than private copies: exact scores through the
search path's score provider and its bulk scoring, diversity pruning through `VamanaDiversityProvider`, approximate
scores for compressed sources through `PQVectors`' decoders, records through the shared layout and writer helpers, and
its tasks through one bounded window that the parallel graph writer uses too. Merges are about 6 % faster at 60M and
240M nodes with recall unchanged, and the cell walk's pair table stays within its memory budget on large merges.

**How to Enable**

Enabled by default. The reconnect follows the builder's switch, `-Djvector.reconnectOrphans=false` or
`GraphIndexBuilderConfig.getInstance().setReconnectOrphans(false)`, or `withReconnect(false)` on the compactor.

**Notes**

`InlineVectors.recordWritten` is removed (see UPGRADING.md). A merge with a compressed sidecar under COSINE now scores
its cross-source searches through the PQ lookup table, with exact rescoring after, as DOT_PRODUCT and EUCLIDEAN did.
