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

package io.github.jbellis.jvector.management;

/**
 * Runtime-tunable settings for {@link io.github.jbellis.jvector.graph.GraphIndexBuilder}
 * construction: graph topology, write path, and build-time compression.
 *
 * <p>This is a plain domain interface with no dependency on any particular management
 * transport. It is implemented by {@link GraphIndexBuilderConfig} and exposed externally by
 * whichever {@link io.github.jbellis.jvector.management.spi.ManagementBackend} is active in
 * this JVM &mdash; by default, {@code io.github.jbellis.jvector.management.jmx.JmxManagementBackend}
 * exposes it as a JMX MBean, inspectable and updatable at runtime via any JMX client (JConsole,
 * jvisualvm, jmxterm, etc.) without restarting the application. See
 * {@link io.github.jbellis.jvector.management.ManagementBackendProvider} for how to select a
 * different backend or disable external exposure entirely.
 *
 * <p>Changes to these attributes take effect the next time a
 * {@link io.github.jbellis.jvector.graph.GraphIndexBuilder} reads the value from
 * {@link GraphIndexBuilderConfig#getInstance()}.  They do not affect indexes that are
 * already being built or have already been built.
 */
public interface GraphIndexBuilderSettings {

    // ── Graph topology ────────────────────────────────────────────────────────

    /**
     * Returns whether HNSW-style hierarchy layers are added on top of the base Vamana
     * graph during index construction.
     *
     * <p>When {@code true}, the graph has multiple levels (like HNSW), which improves
     * search speed on large datasets by reducing the number of distance computations
     * needed to reach the entry point region.  When {@code false}, only the flat
     * level-0 graph is built (equivalent to a plain Vamana index), which uses less
     * memory and may build faster on small datasets.
     */
    boolean isAddHierarchy();

    /**
     * Enables or disables HNSW-style hierarchy layers for subsequent index builds.
     *
     * @param addHierarchy {@code true} to enable hierarchy (default), {@code false} to disable
     */
    void setAddHierarchy(boolean addHierarchy);

    /**
     * Returns whether a second refinement pass is run over each node's edges after
     * the initial graph build completes.
     *
     * <p>Refinement improves recall at the cost of additional build time.
     */
    boolean isRefineFinalGraph();

    /**
     * Enables or disables the final graph refinement pass.
     *
     * @param refineFinalGraph {@code true} to enable refinement (default), {@code false} to skip
     */
    void setRefineFinalGraph(boolean refineFinalGraph);

    /**
     * Returns whether {@code cleanup()} reconnects the nodes, in any layer, that pruning left unreachable from the entry
     * node.
     * The default comes from the {@code jvector.reconnectOrphans} system property ({@code true} if unset).
     */
    boolean isReconnectOrphans();

    /**
     * Enables or disables reconnecting unreachable nodes for builders created after this call.
     *
     * @param reconnectOrphans {@code true} to reconnect (default), {@code false} to leave them as they are
     */
    void setReconnectOrphans(boolean reconnectOrphans);

    // ── Write path ────────────────────────────────────────────────────────────

    /**
     * Returns whether graph index writes use the parallel writer
     * ({@link io.github.jbellis.jvector.graph.disk.OnDiskParallelGraphIndexWriter}) or the
     * sequential writer ({@link io.github.jbellis.jvector.graph.disk.OnDiskGraphIndexWriter}).
     *
     * <p>The parallel writer serialises level-0 records concurrently via an
     * {@code AsynchronousFileChannel}, which substantially reduces wall-clock write time for
     * large indexes.  Both writers produce an identical on-disk format; switching this flag
     * does not require re-reading or re-indexing existing data.
     */
    boolean isParallelBuild();

    /**
     * Enables or disables the parallel graph index writer for subsequent builds.
     *
     * @param parallelBuild {@code true} to use the parallel writer, {@code false} for sequential (default)
     */
    void setParallelBuild(boolean parallelBuild);

    /**
     * Returns the compression type used during graph construction scoring.
     * Valid values are the names of {@link CompressionType} constants: {@code "NONE"}, {@code "PQ"}, {@code "BQ"},
     * {@code "ASH"}. ASH has no settings here: it uses the builder's defaults (as many projected dimensions as
     * the vectors have, {@code AsymmetricHashing.DEFAULT_BITS_PER_DIMENSION} bits each), trained for the build's
     * similarity function.
     */
    String getBuildCompressionType();

    /**
     * Sets the compression type used during graph construction scoring.
     * Matching is case-insensitive; the value is normalized to the canonical enum name on storage.
     *
     * @param compressionType one of {@code "NONE"}, {@code "PQ"}, {@code "BQ"}, {@code "ASH"} (case-insensitive)
     * @throws IllegalArgumentException if the value does not match any {@link CompressionType}
     */
    void setBuildCompressionType(String compressionType);

    // ── PQ build compression parameters ──────────────────────────────────────
    // These are only consulted when BuildCompressionType is "PQ".

    /**
     * Returns the PQ subspace divisor. The number of PQ subspaces {@code m} is computed as
     * {@code dimension / mFactor}. Ignored when {@code BuildCompressionType} is not {@code "PQ"}.
     */
    int getPqMFactor();

    /**
     * Sets the PQ subspace divisor.
     *
     * @param mFactor must be a positive integer that evenly divides the vector dimension
     */
    void setPqMFactor(int mFactor);

    /**
     * Returns the number of centroids per PQ subspace (default 256).
     * Ignored when {@code BuildCompressionType} is not {@code "PQ"}.
     */
    int getPqK();

    /**
     * Sets the number of centroids per PQ subspace.
     *
     * @param k must be positive; conventionally a power of two (typical value 256)
     */
    void setPqK(int k);

    /**
     * Returns whether PQ training globally centers the data before clustering.
     * Recommended {@code true} for Euclidean similarity, {@code false} otherwise.
     * Ignored when {@code BuildCompressionType} is not {@code "PQ"}.
     */
    boolean isPqCenterData();

    /**
     * Enables or disables global centering during PQ training.
     *
     * @param centerData {@code true} to center, {@code false} to skip (default)
     */
    void setPqCenterData(boolean centerData);

    /**
     * Returns the anisotropic loss threshold used during PQ encoding.
     * {@code -1.0} disables anisotropic weighting (default).
     * Ignored when {@code BuildCompressionType} is not {@code "PQ"}.
     */
    float getPqAnisotropicThreshold();

    /**
     * Sets the anisotropic loss threshold.
     *
     * @param threshold use {@code -1.0} to disable anisotropic weighting (default)
     */
    void setPqAnisotropicThreshold(float threshold);

    /**
     * Returns how PQ graph builds score pairs of PQ codes for diversity: {@code auto} (the default) uses a
     * centroid-pair table where the provider finds it faster (subspaces of 16 floats or more) and scores from the
     * codebooks otherwise; {@code table} always uses a table; {@code direct} never builds one. A table holds
     * M * k * (k + 1) / 2 floats per similarity function for the duration of a build. The starting value comes from
     * the {@code jvector.pq.pairScoring} system property.
     */
    String getPqPairScoring();

    /**
     * Sets how PQ code pairs are scored ({@code auto}, {@code table} or {@code direct}, case-insensitive) for PQ
     * models created or loaded afterwards; models already in use keep their choice.
     *
     * @param mode the scoring mode
     */
    void setPqPairScoring(String mode);
}
