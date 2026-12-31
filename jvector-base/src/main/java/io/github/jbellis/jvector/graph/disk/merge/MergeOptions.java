/*
 * Copyright DataStax, Inc.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package io.github.jbellis.jvector.graph.disk.merge;


import java.util.function.IntFunction;

/**
 * The merge's settings. Those of 0 are chosen: the cells from the number of nodes, the memory sizes by {@link MemoryPlan}
 * from the limit the merge is given. A size set here is kept, and counts towards the least memory the merge needs.
 */
final class MergeOptions {
    /** What the merge compares to choose edges. */
    WorkingCodes.Kind working = Int8Codes.KIND;
    /** What the merged index stores for reranking, by dimension. */
    IntFunction<OutputVectors> output = OutputVectors::fullPrecision;
    /** Vectors sampled to fit the working codes and the clusters, or 0 for 32 per cell. */
    int trainingVectors;
    /** K-means cells the nodes are sorted by, or 0. */
    int cells;
    /** Nodes per vertex interval: what is in memory at once, plus halo; or 0. */
    int intervalNodes;
    /** At most this many intervals are in memory, 1 or 2: with 2, one is read while the other is computed. */
    int intervalsInMemory = 2;
    /**
     * Nodes an interval also holds of each neighbouring interval, so that cells cut by its ends are mostly whole. They
     * are kept from the interval before or read ahead for the one after, so they cost memory but no I/O.
     */
    int halo = 4096;
    /** Nearest cells a node is compared with, as far as they are in memory with its interval; see {@link Probes}. */
    int probes = Integer.getInteger("merge.probes", 4);
    /**
     * Whether a node also visits the intervals that hold those of its nearest cells that its own does not: its vector is
     * sent there, compared, and the best nodes it finds are offered to it as reverse edges are.
     */
    boolean visits = Boolean.getBoolean("merge.visits");
    /** Edges a visit offers at most. */
    int visitEdges = Integer.getInteger("merge.visitEdges", 8);
    /** The nearest nodes a visit chooses them from. */
    int visitPool = Integer.getInteger("merge.visitPool", 32);
    /** 1 to offer them to the visitor, 2 to the nodes it found, 3 to both. */
    int visitOffers = Integer.getInteger("merge.visitOffers", 3);

    /** Whether a node is also looked for wherever its neighbours are, among what those found: see {@link EdgeFollower}. */
    boolean follow = Boolean.getBoolean("merge.follow");
    /** Whether that includes a node's own interval. */
    boolean followHere = Boolean.parseBoolean(System.getProperty("merge.followHere", "true"));
    /** Edges it offers at most for a node and an interval; the nearest nodes it chooses them from; and the closest whose own edges it follows. */
    int followEdges = Integer.getInteger("merge.followEdges", 8), followPool = Integer.getInteger("merge.followPool", 32), followSeeds = Integer.getInteger("merge.followSeeds", 0);
    /** As {@link #visitOffers}. */
    int followOffers = Integer.getInteger("merge.followOffers", 2);

    /** An upper layer of no more nodes than this is merged by comparing all of them, not by cells. */
    int wholeLayerNodes = 8192;
    /** Nodes pruned together, sharing one pass over their cells. */
    int tileNodes = 128;
    /** Other-graph nodes whose edges are followed per round. */
    int seeds = 8;
    /** Rounds of following edges; the proposal's one-hop expansion is 1. */
    int rounds = 1;
    /** Candidates a node's edges are chosen from, the node's existing edges included; or 0 for three times its degree, and 96 or more. */
    int poolSize;
    /** Reverse edges considered per node in Phase 3; more than this are dropped and counted. */
    int maxOffers = 1024;
    /** The diversity rule's largest alpha. An index does not record the one it was built with: the caller has to give it. */
    float alpha = 1.2f;
    /** False chooses the nearest candidates without the diversity rule, to measure what the rule is worth. */
    boolean diverse = true;
    /** Memory for the vectors that the most intervals want, which are then not copied to disk for each of them; or 0. */
    long popularBytes;
    /** Memory of one external sorter; at most two fill at a time; or 0. */
    long sortBytes;
    int threads = Runtime.getRuntime().availableProcessors();
    /** Threads of the stages whose workers wait for their own reads and writes; more than there are processors. */
    int scanThreads = threads * 3 / 2;
    /** Transfers in flight. */
    int queueDepth = 16;
    long seed = 1;
    /** Whether nodes the merge leaves unreachable are linked again. */
    boolean reconnect = true;

    /** The cells for {@code nodes} nodes: through the numbers tested, 1024 for 2M nodes and 4096 for 20M. */
    int cells(int nodes) {
        if (cells > 0) return cells;
        long k = Math.round(1024 * Math.pow(nodes / 2e6, 0.6) / 64) * 64;
        return (int) Math.max(1, Math.min(Math.max(64, k), Math.max(1, nodes / 32)));
    }

    int poolSize(int degree) {
        if (poolSize == 0) return Math.max(96, 3 * degree);
        if (poolSize <= degree) throw new IllegalArgumentException("the pool of " + poolSize + " must exceed the degree " + degree);
        return poolSize;
    }

    /** @param nodes in all, and of these the {@code typical} number that one output has: see {@link Selection#typicalNodes} */
    int trainingVectors(int nodes, int typical) {
        return Math.min(nodes, trainingVectors > 0 ? trainingVectors : 32 * cells(typical));
    }
}
