### Compaction on ASH Codes

**Description**

`OnDiskGraphIndexCompactor` runs the full-precision merge's cell join on ASH codes (`AsymmetricHashing`: a rotation
and 2 bits per dimension, one model trained on the merge's sample), where it scored exact vectors before:

- The merged hub map, which assigns every node to a cell and picks the cells a node probes, holds the hubs as ASH
  codes and scores a node's exact vector against them with the asymmetric kernel.
- The cell walk sweeps with each probing node as a code against the rows, so what a range of nodes keeps resident is
  a code row per node rather than its vector, and the stores are streamed that many times less; the node pass scores
  every candidate's code against the node's exact vector and prunes for diversity code against code. The scratch
  store holds the vectors rotated by the model, so neither the sweep nor the probes rotate anything; the output's
  vectors come from the sources and are unchanged.

On a sample of a 384-dimension graph, ranking every row for a thousand probing nodes, the probing node as the coded
side recovers more of the exact top-k than the rows as the coded side at every k: at 2 bits 0.82 against 0.80 of the
top 10 and 0.84 against 0.82 of the top 64; at 4 bits 0.94 against 0.93 and 0.95 against 0.94 (code against code:
0.73 and 0.75 at 2 bits). The tool is `ASHSweepOverlap` in jvector-examples.

**How to Enable**

Always on, with no setting: two bits measured equal in recall to the exact join and a quarter faster on the merges
below, so the exact join has no switch. EUCLIDEAN merges keep the exact sweep (the coded kernel estimates dot
products, not distances); their node pass scores codes. Merges of fused or sidecar-compressed sources are unchanged:
their candidates come from the searches, not the cell join.

The native backend (`-Djvector.vectorization_provider=native`, the default where the native library loads) runs every
kernel of the coded merge in C++: the per-code and symmetric kernels it already had, and now the sweep's block table
kernel and the query table build (`ash_lut_score_f32`, `ash_build_query_lut_f32`). The Panama backend's versions of
the latter two are Vector API code, fast once C2 has compiled them with their intrinsics; under tiered compilation on
JDK 25 that has taken most of a merge in some runs, so a merge on Panama is best measured with
`-XX:-TieredCompilation`.

**Notes**

New public API: `AsymmetricHashing.decodedDotProjected` and `landmarkTermsOfProjected` (a code as the query against an
exact vector given rotated), `ASHQueryPreparer.prepareProjected` (a query given rotated), `ASHCodeRows` (ASH codes as
fixed-size rows for memory-mapped stores, the rotated vector store, and the rows packed for the block kernel).
