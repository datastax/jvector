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

package io.github.jbellis.jvector.example.merge;

/** The merge's settings; the defaults suit a few million nodes. */
final class MergeOptions {
    /** Vectors sampled to train the clusters and the AINT8 mean. */
    int trainingVectors = 32_768;
    /** K-means cells the nodes are sorted by. */
    int cells = 1024;
    /** Nodes per vertex interval: what is in memory at once, twice, plus halo. */
    int intervalNodes = 31_250;
    /**
     * Nodes an interval also holds of each neighbouring interval, so that cells cut by its ends are mostly whole. They
     * are kept from the interval before or read ahead for the one after, so they cost memory but no I/O.
     */
    int halo = 4096;
    /** Nearest cells a node is compared with, as far as they are in memory with its interval. */
    int probes = 4;
    /** An upper layer of no more nodes than this is merged by comparing all of them, not by cells. */
    int wholeLayerNodes = 8192;
    /** Nodes pruned together, sharing one pass over their cells. */
    int tileNodes = 128;
    /** Other-graph nodes whose edges are followed per round. */
    int seeds = 8;
    /** Rounds of following edges; the proposal's one-hop expansion is 1. */
    int rounds = 1;
    /** Candidates a node's edges are chosen from, the node's existing edges included. */
    int poolSize = 96;
    /** Reverse edges considered per node in Phase 3; more than this are dropped and counted. */
    int maxOffers = 1024;
    /** The diversity rule's largest alpha. */
    float alpha = 1.2f;
    /** Memory for the vectors that the most intervals want, which are then not copied to disk for each of them. */
    long popularBytes = 128L << 20;
    /** Memory of one external sorter; at most two fill at a time. */
    long sortBytes = 64L << 20;
    int threads = Runtime.getRuntime().availableProcessors();
    /** Threads of the stages whose workers wait for their own reads and writes; more than there are processors. */
    int scanThreads = threads * 3 / 2;
    /** Transfers in flight. */
    int queueDepth = 16;
    long seed = 1;
}
