# Streaming index construction

A streaming index is an in-memory graph index built and searched while vectors arrive, from any
number of threads. It holds no copy of the vectors: the caller owns them and supplies them by
ordinal (`RandomAccessVectorValues`, or `RandomAccessByteVectorValues` for INT8), and every exact
score is read from them. Every vector type is built the same way; only the model, its training,
its encoding and its scoring kernels differ.

| Vector type | Streaming index |
| --- | --- |
| Full precision (FP) | `StreamingExactIndex.forFloats` |
| INT8 | `StreamingExactIndex.forBytes` |
| PQ | `StreamingPQIndex` |
| ASH | `StreamingASHIndex` |
| Affine INT8 (AINT8) | `StreamingAffineInt8Index` |

## How an index is built

1. **Cold phase: a graph over the caller's vectors.** Nodes hold only ordinals. Inserts link nodes
   with exact scores read from the caller's vectors, and searches walk the graph with exact scores.
   A source that implements `InPlaceVectorValues` is scored where its vectors are stored, with no
   copy.
2. **Train once, at the type's training count.** The model is trained on a uniform sample of the
   vectors added, in the background; inserts never wait for it. Every node then gets its code, with
   inserts helping, and the index switches to scoring with the codes, reranked with exact scores.
   The graph is never rebuilt.
3. **The model is fixed for the life of the index.** No vector is ever re-encoded.
4. **The model is handed to the next index**, which starts with its codes and has no cold phase. The
   model carries the index's similarity, and the next index takes it as its own (`withModel` takes
   no similarity).
5. **Flush never trains by default.** `prepareForFlush` waits for a training under way but starts
   none, unless the index was created with `finishModelAtFlush`.
6. **Close before freeing the vectors.** `close` drops a training still waiting its turn and waits
   for one under way. An index dropped without `close` may still train later, when its queued
   training gets its turn, and read the caller's vectors then.

FP and INT8 indexes never switch: the graph over the caller's vectors is their index. An index that
never reaches its training count stays a graph over the caller's vectors and works normally.
Hierarchical and flat graphs are both supported: the index builds with the caller's
`GraphIndexBuilder` settings.

## Models and training counts

| Type | Model | Training count (default; settable) | Handed to the next index |
| --- | --- | --- | --- |
| FP | none | none: never switches | nothing |
| INT8 | none | none: never switches | nothing |
| PQ | codebooks, trained once on the sample | 64 vectors per cluster (16,384 for 256 clusters) | the codebooks and similarity (`model()`) |
| ASH | projection, ITQ trained once on the sample | 10 × the dimension | the trained model (`model()`) |
| AINT8 | the mean of the sample (of unit-length vectors for COSINE) | 1,024 | the running mean of every vector added, combined with the mean the index started from (`model()`) |

Why these counts: each is enough to train the model well, and no more, since the index scores
exactly until it is reached.

- **PQ**: k-means is commonly trained on 39 to 256 vectors per cluster (FAISS warns below 39 and
  samples at most 256). 64 gives each cluster well over the minimum while a cold index switches to
  codes early. Bulk training (`ProductQuantization.compute`) still samples up to 128,000 vectors.
- **ASH**: 10 times the dimension is the training size of the ASH paper (M. Tepper and T. Willke,
  [arXiv:2606.07870](https://arxiv.org/abs/2606.07870), Section 3): 10x oversampling, enough for the
  cross-covariance the projection is learned from to converge to its expected value.
- **AINT8**: the mean of 1,024 vectors estimates each dimension's mean to about 1/32 of its
  standard deviation. Centering only removes what the vectors share, and scores are correct for any
  fixed mean, so more vectors would only delay the switch.

Each count is set with the type's `Options.trainingCount`. A caller that restarts without a model
starts its first index cold. With `finishModelAtFlush`, an index that never reached its count
trains at flush on the vectors it has: PQ when it has at least as many vectors as clusters, and ASH
with a random projection when it has no more vectors than projected dimensions.

## Supported configurations

| Capability | FP | INT8 | PQ | ASH | AINT8 | BQ |
| --- | --- | --- | --- | --- | --- | --- |
| Bulk build | yes | yes | yes | yes | yes | yes |
| Incremental build primitives | yes | yes | yes | yes | yes | yes |
| Streaming index | yes | yes | yes | yes | yes | no |
| In memory: graph on the vectors in RAM | yes | yes | n/a | n/a | yes | n/a |
| On disk: own vectors inline | yes | yes | n/a | n/a | yes (for reranking) | n/a |
| On disk: vectors separated | yes | yes | n/a | n/a | no | n/a |
| On disk: neighbors' codes fused | n/a | n/a | yes | yes | never | no |
| Codes in RAM beside an on-disk graph | n/a | n/a | yes | yes | yes | yes |
| On-disk compactor | yes | not yet | yes | yes (fused) | not yet | no |

On disk, inline FP, NVQ and AINT8 vectors rerank searches scored by codes (`rerankerFor`); INT8
vectors rerank with an INT8 query (`byteVectorRerankerFor`). Separated vectors are not used for
reranking. INT8 vectors, inline or separated, and inline AINT8 rows need on-disk format 7.

The live type and the on-disk type are independent: a streaming index of any type may be written
in any on-disk layout, encoded from the caller's vectors.
