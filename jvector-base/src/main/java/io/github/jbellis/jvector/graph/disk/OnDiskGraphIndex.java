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

package io.github.jbellis.jvector.graph.disk;

import io.github.jbellis.jvector.annotations.VisibleForTesting;
import io.github.jbellis.jvector.disk.IndexWriter;
import io.github.jbellis.jvector.disk.RandomAccessReader;
import io.github.jbellis.jvector.disk.ReaderSupplier;
import io.github.jbellis.jvector.graph.GraphIndex;
import io.github.jbellis.jvector.graph.NodesIterator;
import io.github.jbellis.jvector.graph.PersistableGraphIndex;
import io.github.jbellis.jvector.graph.RandomAccessVectorValues;
import io.github.jbellis.jvector.graph.disk.feature.Feature;
import io.github.jbellis.jvector.graph.disk.feature.FeatureId;
import io.github.jbellis.jvector.graph.disk.feature.FeatureSource;
import io.github.jbellis.jvector.graph.disk.feature.FusedASH;
import io.github.jbellis.jvector.graph.disk.feature.FusedPQ;
import io.github.jbellis.jvector.graph.disk.feature.FusedFeature;
import io.github.jbellis.jvector.graph.disk.feature.IndexSimilarity;
import io.github.jbellis.jvector.graph.disk.feature.InlineAffineInt8Vectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.InlineVectors;
import io.github.jbellis.jvector.graph.disk.feature.NVQ;
import io.github.jbellis.jvector.graph.disk.feature.PageAlignment;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedByteVectors;
import io.github.jbellis.jvector.graph.disk.feature.SeparatedFeature;
import io.github.jbellis.jvector.graph.similarity.ScoreFunction;
import org.agrona.collections.Int2ObjectHashMap;

import java.io.FileNotFoundException;
import java.util.ArrayList;
import io.github.jbellis.jvector.util.Bits;
import io.github.jbellis.jvector.util.RamUsageEstimator;
import io.github.jbellis.jvector.vector.ByteVectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorSimilarityFunction;
import io.github.jbellis.jvector.vector.VectorizationProvider;
import io.github.jbellis.jvector.vector.types.ByteSequence;
import io.github.jbellis.jvector.vector.types.VectorFloat;
import io.github.jbellis.jvector.vector.types.VectorTypeSupport;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Path;
import java.util.EnumMap;
import java.util.Collections;
import java.util.Objects;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import static io.github.jbellis.jvector.graph.disk.AbstractGraphIndexWriter.FOOTER_MAGIC;
import static io.github.jbellis.jvector.graph.disk.AbstractGraphIndexWriter.FOOTER_MAGIC_SIZE;
import static io.github.jbellis.jvector.graph.disk.AbstractGraphIndexWriter.FOOTER_OFFSET_SIZE;

/**
 * A class representing a graph index stored on disk. The base graph contains only graph structure.
 * <p> * The base graph

 * This graph may be extended with additional features, which are stored inline in the graph and in headers.
 * At runtime, this class may choose the best way to use these features.
 */
public class OnDiskGraphIndex implements PersistableGraphIndex
{
    private static final Logger logger = LoggerFactory.getLogger(OnDiskGraphIndex.class);
    public static final int CURRENT_VERSION = 8;
    static final int MAGIC = 0xFFFF0D61; // FFFF to distinguish from old graphs, which should never start with a negative size "ODGI"
    static final VectorTypeSupport vectorTypeSupport = VectorizationProvider.getInstance().getVectorTypeSupport();
    final ReaderSupplier readerSupplier;
    final int version;
    final GraphIndexFormat format;
    final int dimension;
    final NodeAtLevel entryNode;
    final int idUpperBound;
    private final RecordedCompression recordedCompression;
    /** Whether {@link #warnIfNotRecorded} has logged for this graph. */
    private final java.util.concurrent.atomic.AtomicBoolean similarityMismatchLogged =
            new java.util.concurrent.atomic.AtomicBoolean();
    final int inlineBlockSize; // total size of all inline elements contributed by features
    /** Placement of base-layer records. */
    final L0Layout l0Layout;
    final Map<FeatureId, ? extends Feature> features;
    final EnumMap<FeatureId, Integer> inlineOffsets;
    // The features again, for reporting their live totals without allocating an iterator.
    private final Feature[] featureList;

    private final List<CommonHeader.LayerInfo> layerInfo;
    // offset of L0 adjacency data
    private final long neighborsOffset;
    // Immutable shared storage: established once, after all resident caches and views are loaded.
    private final long retainedBytes;
    // For layers > 0, store adjacency fully in memory.
    private final List<Int2ObjectHashMap<int[]>> inMemoryNeighbors;
    // When using fused features, store the features fully in memory for layers > 0
    private final Int2ObjectHashMap<FusedFeature.InlineSource> inMemoryFeatures;
    // The index's similarity: recorded in a version 7 file, or given when an older one is opened.
    private VectorSimilarityFunction similarity;
    private ByteVectorSimilarityFunction byteSimilarity;

    private OnDiskGraphIndex(ReaderSupplier readerSupplier, Header header, long neighborsOffset, RandomAccessReader reader) throws IOException
    {
        this.readerSupplier = readerSupplier;
        this.version = header.common.version;
        this.format = header.common.getGraphIndexFormat();
        this.layerInfo = header.common.layerInfo;
        this.dimension = header.common.dimension;
        if (header.common.entryNode == ENTRY_NODE_ABSENT) {
            this.entryNode = null;
        } else {
            this.entryNode = new NodeAtLevel(header.common.layerInfo.size() - 1, header.common.entryNode);
        }
        this.idUpperBound = header.common.idUpperBound;
        this.recordedCompression = header.common.compression;
        // The similarity is recorded among the header's features but is a property of the index, not one of its
        // features; the header was just read for this index, so it is taken out here.
        var recorded = (IndexSimilarity) header.features.remove(FeatureId.SIMILARITY);
        if (recorded != null) {
            this.similarity = recorded.similarityFunction();
            this.byteSimilarity = recorded.byteSimilarityFunction();
            // The index's similarity governs everything in it; a model that records its own must agree.
            var fusedASH = (FusedASH) header.features.get(FeatureId.FUSED_ASH);
            if (fusedASH != null && fusedASH.getASH().similarityFunction() != similarity) {
                throw new IOException("The index records similarity " + recorded + ", but its fused ASH model was"
                        + " trained for " + fusedASH.getASH().similarityFunction());
            }
            var aint8 = (InlineAffineInt8Vectors) header.features.get(FeatureId.INLINE_AINT8_VECTORS);
            if (aint8 != null && aint8.getQuantization().similarityFunction() != similarity) {
                throw new IOException("The index records similarity " + recorded + ", but its inline AINT8 rows were"
                        + " quantized for " + aint8.getQuantization().similarityFunction());
            }
        } else if (format.supportsFeature(FeatureId.SIMILARITY)) {
            throw new IOException("A version " + version + " index records its similarity, and this one does not");
        }
        this.features = Collections.unmodifiableMap(header.features);
        this.featureList = header.features.values().toArray(new Feature[0]);
        this.neighborsOffset = neighborsOffset;
        var inlineBlockSize = 0;
        inlineOffsets = new EnumMap<>(FeatureId.class);
        for (var entry : features.entrySet()) {
            var feature = entry.getValue();
            // Header-only features, such as page alignment, add no bytes to records.
            if (!(feature instanceof SeparatedFeature) && !entry.getKey().isHeaderOnly()) {
                inlineOffsets.put(entry.getKey(), inlineBlockSize);
                inlineBlockSize += feature.featureSize();
            }
        }
        this.inlineBlockSize = inlineBlockSize;
        int recordBytes = L0Layout.recordBytes(inlineBlockSize, layerInfo.get(0).degree);
        var alignment = (PageAlignment) features.get(FeatureId.PAGE_ALIGNMENT);
        this.l0Layout = alignment == null ? L0Layout.unaligned(recordBytes) : L0Layout.aligned(recordBytes, alignment.pageBytes());
        var loadedNeighbors = loadInMemoryLayers(reader);
        inMemoryNeighbors = loadedNeighbors.cache;
        LoadedCache<Int2ObjectHashMap<FusedFeature.InlineSource>> loadedSources = null;
        for (var feature : features.values()) {
            if (feature.isFused()) {
                loadedSources = loadInMemoryFeatures(reader);
                break;
            }
        }

        inMemoryFeatures = loadedSources == null ? null : loadedSources.cache;

        retainedBytes = metadataBytes(header.features) + loadedNeighbors.bytes
                + (loadedSources == null ? 0 : loadedSources.bytes);
    }

    /** A HashMap or LinkedHashMap node: hash, key, value, next, and the two LinkedHashMap links. */
    private static final long LINKED_NODE_BYTES = RamUsageEstimator.alignObjectSize(
            (long) RamUsageEstimator.NUM_BYTES_OBJECT_HEADER + Integer.BYTES + 5L * RamUsageEstimator.NUM_BYTES_OBJECT_REF);

    /**
     * Fixed per-index metadata. Containers built by the header loaders (an EnumMap or LinkedHashMap
     * of features, a list of layers) are sized from their known construction, not by inspecting JDK
     * internals, so this part is an estimate. It does not grow with the number of nodes.
     */
    private long metadataBytes(Map<FeatureId, ? extends Feature> headerFeatures) {
        // Collection views retain storage on their map. Prepare the exposed views now so
        // later metadata reads cannot change this immutable index's retained footprint.
        long bytes = RamUsageEstimator.shallowSizeOf(this)
                + RamUsageEstimator.shallowSizeOf(features) + RamUsageEstimator.shallowSizeOf(features.keySet())
                + RamUsageEstimator.shallowSizeOf(features.values()) + RamUsageEstimator.shallowSizeOf(features.entrySet())
                + RamUsageEstimator.shallowSizeOf(headerFeatures)
                + RamUsageEstimator.shallowSizeOf(headerFeatures.keySet())
                + RamUsageEstimator.shallowSizeOf(headerFeatures.values())
                + RamUsageEstimator.shallowSizeOf(headerFeatures.entrySet());
        if (headerFeatures instanceof EnumMap) {
            bytes += RamUsageEstimator.sizeOfArray(FeatureId.values().length, RamUsageEstimator.NUM_BYTES_OBJECT_REF);
        } else if (!headerFeatures.isEmpty()) {
            // Built by put() from the default capacity, resized at a 0.75 load factor.
            int capacity = 16;
            while (capacity / 4 * 3 < headerFeatures.size()) capacity <<= 1;
            bytes += RamUsageEstimator.sizeOfArray(capacity, RamUsageEstimator.NUM_BYTES_OBJECT_REF)
                    + headerFeatures.size() * LINKED_NODE_BYTES;
        }
        bytes += RamUsageEstimator.shallowSizeOf(featureList);
        bytes += RamUsageEstimator.shallowSizeOf(l0Layout);

        bytes += RamUsageEstimator.shallowSizeOf(inlineOffsets)
                + RamUsageEstimator.sizeOfArray(FeatureId.values().length, RamUsageEstimator.NUM_BYTES_OBJECT_REF);
        for (FeatureId id : FeatureId.values()) {
            // Lookups, not values(): a view would be retained by the map. Cached boxes are shared.
            Integer offset = inlineOffsets.get(id);
            if (offset != null && offset != Integer.valueOf(offset.intValue())) bytes += RamUsageEstimator.sizeOf(offset);
        }

        int layers = layerInfo.size();
        int slots = layers;
        if (layerInfo instanceof ArrayList) {
            // Header loaders build the list by appending, from ArrayList's default capacity.
            slots = 10;
            while (slots < layers) slots += slots >> 1;
        }
        bytes += RamUsageEstimator.shallowSizeOf(layerInfo)
                + RamUsageEstimator.sizeOfArray(slots, RamUsageEstimator.NUM_BYTES_OBJECT_REF)
                + layers * RamUsageEstimator.shallowSizeOfInstance(CommonHeader.LayerInfo.class);
        if (entryNode != null) bytes += RamUsageEstimator.shallowSizeOf(entryNode);
        return bytes;
    }

    /** A temporary load result; neither the object nor per-node tracking is retained. */
    private static final class LoadedCache<T> {
        final T cache;
        final long bytes;
        LoadedCache(T cache, long bytes) { this.cache = cache; this.bytes = bytes; }
    }

    private static long referenceArrayBytes(int capacity) {
        return RamUsageEstimator.sizeOfArray(capacity, RamUsageEstimator.NUM_BYTES_OBJECT_REF);
    }

    /** Agrona's actual capacity sizes its parallel key/value arrays; no load-factor estimate. */
    private static long mapStorageBytes(Int2ObjectHashMap<?> map) {
        return RamUsageEstimator.shallowSizeOf(map) + RamUsageEstimator.sizeOfArray(map.capacity(), Integer.BYTES)
                + referenceArrayBytes(map.capacity());
    }

    private LoadedCache<List<Int2ObjectHashMap<int[]>>> loadInMemoryLayers(RandomAccessReader in) throws IOException {
        var imn = new ArrayList<Int2ObjectHashMap<int[]>>(layerInfo.size());
        // For levels > 0, we load adjacency into memory
        imn.add(null); // L0 placeholder so we don't have to mangle indexing
        // ArrayList was created with exactly layerInfo.size() capacity and never grows.
        long bytes = RamUsageEstimator.shallowSizeOf(imn) + referenceArrayBytes(layerInfo.size());
        long L0size = l0Layout.totalBytes(idUpperBound);
        in.seek(neighborsOffset + L0size);

        for (int lvl = 1; lvl < layerInfo.size(); lvl++) {
            CommonHeader.LayerInfo info = layerInfo.get(lvl);
            Int2ObjectHashMap<int[]> edges = new Int2ObjectHashMap<>();

            for (int i = 0; i < info.size; i++) {
                int nodeId = in.readInt();
                assert nodeId >= 0 && nodeId < idUpperBound :
                        String.format("Node ID %d out of bounds for layer %d", nodeId, lvl);
                int neighborCount = in.readInt();
                assert neighborCount >= 0 && neighborCount <= info.degree
                        : String.format("Node %d neighborCount %d > M %d", nodeId, neighborCount, info.degree);
                int[] neighbors = new int[neighborCount];
                in.read(neighbors, 0, neighborCount);

                // skip any padding up to 'degree' neighbors
                int skip = info.degree - neighborCount;
                if (skip > 0) in.seek(in.getPosition() + ((long) skip * Integer.BYTES));

                var previous = edges.put(nodeId, neighbors);
                bytes += RamUsageEstimator.sizeOf(neighbors);
                if (previous != null) bytes -= RamUsageEstimator.sizeOf(previous);
            }
            // getNodes(level) retains this view and its reusable iterator. Prepare them now.
            var keys = edges.keySet();
            bytes += mapStorageBytes(edges) + RamUsageEstimator.shallowSizeOf(keys)
                    + RamUsageEstimator.shallowSizeOf(keys.iterator());
            imn.add(edges);
        }
        return new LoadedCache<>(imn, bytes);
    }

    private LoadedCache<Int2ObjectHashMap<FusedFeature.InlineSource>> loadInMemoryFeatures(RandomAccessReader in) throws IOException {
        Int2ObjectHashMap<FusedFeature.InlineSource> hierarchyFeatures = new Int2ObjectHashMap<>();
        long sourceBytes = 0;

        long L0size = l0Layout.totalBytes(idUpperBound);
        long inMemorySize = 0;
        for (int lvl = 1; lvl < layerInfo.size(); lvl++) {
            CommonHeader.LayerInfo info = layerInfo.get(lvl);
            inMemorySize += Integer.BYTES * info.size * (1L + 1L + info.degree);
        }

        in.seek(neighborsOffset + L0size + inMemorySize);

        FusedFeature fusedFeature = null;
        for (var feature : features.values()) {
            if (feature.isFused()) {
                fusedFeature = (FusedFeature) feature;
                break;
            }
        }

        if (fusedFeature == null) {
            return new LoadedCache<>(hierarchyFeatures, 0);
        }

        // V6+ layout: fused source features for the in-memory hierarchy are written
        // after the upper-layer graph data. Level 1 contains all higher-level nodes,
        // so reading level 1 is sufficient.
        if (format.supportsFeature(fusedFeature.id())) {
            if (layerInfo.size() >= 2) {
                int level = 1;
                CommonHeader.LayerInfo info = layerInfo.get(level);

                for (int i = 0; i < info.size; i++) {
                    int nodeId = in.readInt();
                    var inlineSource = fusedFeature.loadSourceFeature(in);
                    var previous = hierarchyFeatures.put(nodeId, inlineSource);
                    sourceBytes += inlineSource.ramBytesUsed();
                    if (previous != null) sourceBytes -= previous.ramBytesUsed();
                }
            } else {
                int nodeId = in.readInt();
                var inlineSource = fusedFeature.loadSourceFeature(in);
                var previous = hierarchyFeatures.put(nodeId, inlineSource);
                sourceBytes += inlineSource.ramBytesUsed();
                if (previous != null) sourceBytes -= previous.ramBytesUsed();
            }
        }
        // The internal read-only cache exposes all three collection views. Their iterators
        // are retained by Agrona, so materialize and count them exactly once while loading.
        var keys = hierarchyFeatures.keySet();
        var values = hierarchyFeatures.values();
        var entries = hierarchyFeatures.entrySet();
        long bytes = sourceBytes + mapStorageBytes(hierarchyFeatures)
                + RamUsageEstimator.shallowSizeOf(keys) + RamUsageEstimator.shallowSizeOf(keys.iterator())
                + RamUsageEstimator.shallowSizeOf(values) + RamUsageEstimator.shallowSizeOf(values.iterator())
                + RamUsageEstimator.shallowSizeOf(entries) + RamUsageEstimator.shallowSizeOf(entries.iterator());
        return new LoadedCache<>(hierarchyFeatures, bytes);
    }

    /**
     * Load an index from the given reader supplier where header and graph are located on the same file,
     * where the index starts at `offset`.
     *
     * @param readerSupplier the reader supplier to use to read the graph and index.
     * @param offset the offset in bytes from the start of the file where the index starts.
     */
    public static OnDiskGraphIndex load(ReaderSupplier readerSupplier, long offset) {
        return load(readerSupplier, offset, true);
    }

    /**
     * Constructs an {@link OnDiskGraphIndex} and eagerly primes its in-memory caches (upper-layer
     * adjacency and, for fused graphs, hierarchy features) using the given reader. Used by every
     * {@link GraphIndexFormat#loadOnDiskIndex} implementation so that priming happens exactly once,
     * regardless of whether the format is header- or footer-based.
     */
    static OnDiskGraphIndex construct(ReaderSupplier readerSupplier, Header header, long neighborsOffset, RandomAccessReader reader) throws IOException {
        return new OnDiskGraphIndex(readerSupplier, header, neighborsOffset, reader);
    }

    /**
     * Load an index from the given reader supplier where header and graph are located on the same file,
     * where the index starts at `offset`.
     *
     * @param readerSupplier the reader supplier to use to read the graph and index.
     * @param offset the offset in bytes from the start of the file where the index starts.
     * @param useFooter whether to use the footer to load the index.
     * @return the loaded index.
     */
    public static OnDiskGraphIndex load(ReaderSupplier readerSupplier, long offset, boolean useFooter) {
        try (var reader = readerSupplier.get()) {
            return GraphIndexFormat.loadOnDiskIndex(reader, offset, useFooter, readerSupplier);
        } catch (Exception e) {
            throw new RuntimeException("Error initializing OnDiskGraph at offset " + offset, e);
        }
    }

    /**
     * Load an index from the given reader supplier where header and graph are located on the same file at offset 0.
     *
     * @param readerSupplier the reader supplier to use to read the graph index.
     */
    public static OnDiskGraphIndex load(ReaderSupplier readerSupplier) {
        return load(readerSupplier, 0);
    }

    /**
     * As {@link #load(ReaderSupplier, long)}, for an index over float vectors searched with {@code similarity}. An
     * index written before version 7, which does not record its similarity, takes this one as its own; a version 7
     * index records its own, which must be this one.
     *
     * @throws IllegalArgumentException when the index records another similarity
     */
    public static OnDiskGraphIndex load(ReaderSupplier readerSupplier, long offset, VectorSimilarityFunction similarity) {
        Objects.requireNonNull(similarity, "similarity");
        var index = load(readerSupplier, offset);
        if (index.similarity == null && index.byteSimilarity == null) {
            index.similarity = similarity;
        } else if (index.similarity != similarity) {
            throw new IllegalArgumentException("The index records similarity "
                    + (index.similarity != null ? index.similarity : index.byteSimilarity) + ", not " + similarity);
        }
        return index;
    }

    /** As {@link #load(ReaderSupplier, long, VectorSimilarityFunction)}, for an index at offset 0. */
    public static OnDiskGraphIndex load(ReaderSupplier readerSupplier, VectorSimilarityFunction similarity) {
        return load(readerSupplier, 0, similarity);
    }

    /**
     * Load an index from the given reader supplier where we will use the footer of the file to find the header.
     * In this implementation we will assume that the {@link ReaderSupplier} must vend slices of IndexOutput that contain the graph index and nothing else.
     * @param readerSupplier the reader supplier to use to read the graph index.
     *                       This reader supplier must vend slices of IndexOutput that contain the graph index and nothing else.
     * @return the loaded index.
     */
    protected static OnDiskGraphIndex loadFromFooter(ReaderSupplier readerSupplier, long neighborsOffset) {
        try (var in = readerSupplier.get()) {
            final long magicOffset = in.length() - FOOTER_MAGIC_SIZE;
            logger.debug("Loading OnDiskGraphIndex footer from offset={}", magicOffset);
            in.seek(magicOffset);
            int version = in.readInt();
            if (version != FOOTER_MAGIC) {
                logger.error("Found an invalid footer, magic doesn't match any known version: {}", version);
                throw new RuntimeException("Unsupported version " + version);
            }
            final long metadataOffset = magicOffset - FOOTER_OFFSET_SIZE;
            logger.debug("Loading header offset={}", metadataOffset);
            in.seek(metadataOffset);
            final long headerOffset = in.readLong();
            logger.debug("Loading OnDiskGraphIndex header from offset={}", headerOffset);
            var header = Header.load(in, headerOffset);
            logger.debug("Header loaded: version={}, dimension={}, entryNode={}, layerInfoCount={}, Position after reading header={}",
                    header.common.version,
                    header.common.dimension,
                    header.common.entryNode,
                    header.common.layerInfo.size(),
                    in.getPosition());
            return construct(readerSupplier, header, neighborsOffset, in);

        } catch (Exception e) {
            throw new RuntimeException("Error initializing OnDiskGraph", e);
        }
    }

    public Set<FeatureId> getFeatureSet() {
        return features.keySet();
    }

    /** Read-only feature metadata for this immutable index. */
    public Map<FeatureId, ? extends Feature> getFeatures() {
        return features;
    }

    @Override
    public boolean isHierarchical() {
        return layerInfo.size() > 1;
    }

    @Override
    public int getDimension() {
        return dimension;
    }

    @Override
    public VectorSimilarityFunction similarityFunction() {
        return similarity;
    }

    @Override
    public ByteVectorSimilarityFunction byteSimilarityFunction() {
        return byteSimilarity;
    }

    @Override
    public int size(int level) {
        return layerInfo.get(level).size;
    }

    /**
     * False for a gap: an ordinal below {@link #getIdUpperBound} written with no node. On an index with gaps each
     * call opens a view; to check many ordinals, hold a view and use {@link View#contains}.
     */
    @Override
    public boolean containsNode(int nodeId) {
        if (nodeId < 0 || nodeId >= idUpperBound) return false;
        if (idUpperBound == size(0)) return true;
        try (var view = getView()) {
            return view.contains(0, nodeId);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override
    public int getDegree(int level) {
        return layerInfo.get(level).degree;
    }

    @Override
    public List<Integer> maxDegrees() {
        return layerInfo.stream().map(l -> l.degree).collect(Collectors.toList());
    }

    @Override
    public int getIdUpperBound() {
        return idUpperBound;
    }

    @Override
    public NodesIterator getNodes(int level) {
        int size = size(level);
        int maxDegree = getDegree(level);

        long layerUpperNodeSize = (long) Integer.BYTES // ids
                + (Integer.BYTES * (long) (maxDegree + 1)); // neighbor count + neighbors)

        long layerOffset = neighborsOffset;
        layerOffset += level > 0? l0Layout.totalBytes(size(0)) : 0;
        for (int lvl = 1; lvl < level; lvl++) {
            layerOffset += layerUpperNodeSize * size(lvl);
        }

        try (var reader = readerSupplier.get()) {
            if (level > 0) {
                var imn = inMemoryNeighbors;
                var validIntegerNodes = imn.get(level).keySet().stream().sorted().toArray(Integer[]::new);
                var validNodes = new int[validIntegerNodes.length];
                for (int i = 0; i < validNodes.length; i++) {
                    validNodes[i] = validIntegerNodes[i];
                }
                return new NodesIterator.ArrayNodesIterator(validNodes, size);
            }

            int[] validNodes = new int[size(level)];
            int upperBound = level == 0 ? getIdUpperBound() : size(level);
            int pos = 0;
            for (int nodeOrd = 0; nodeOrd < upperBound; nodeOrd++) {
                long nodeOffset = layerOffset + (level == 0 ? l0Layout.offset(nodeOrd) : nodeOrd * layerUpperNodeSize);
                reader.seek(nodeOffset);
                int nodeId = reader.readInt();
                if (nodeId != -1) {
                    validNodes[pos++] = nodeId;
                }
            }
            return new NodesIterator.ArrayNodesIterator(validNodes, size);
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    /**
     * Retained shared graph heap, including metadata, cache containers at their allocated capacity,
     * source buffers, and upper-layer adjacency arrays. Computed once during loading, with
     * shared backing objects counted once. Repeated reads are allocation-free, and their cost does
     * not grow with the number of vectors; a feature's model adds a loop over its subspaces.
     *
     * <p>Includes each feature's live {@link Feature#ramBytesUsed()}, so models read from the header,
     * and caches they create later, are counted here. The caller owns the reader supplier; format/enum metadata is JVM-global; per-worker
     * scratch is excluded. Fixed per-index metadata is estimated; the cached adjacency and fused
     * sources, which grow with the index, are counted exactly.
     * This measures resident heap, not mapped file pages. The index's resident caches are
     * immutable after loading; callers must not modify the internal source-cache map.
     */
    @Override
    public long ramBytesUsed() {
        // Features can grow lazy caches (a model's cosine table, native views), so they are read live.
        long bytes = retainedBytes;
        for (Feature feature : featureList) bytes += feature.ramBytesUsed();
        return bytes;
    }

    /** The part of {@link #ramBytesUsed} held in native memory: its features' models' native projections. */
    public long nativeBytesUsed() {
        long bytes = 0;
        for (Feature feature : featureList) bytes += feature.nativeBytesUsed();
        return bytes;
    }

    @Override
    public OnDiskParallelGraphIndexWriter.Builder getParallelWriterBuilder(Path path) throws FileNotFoundException {
        return new OnDiskParallelGraphIndexWriter.Builder(this, path);
    }

    @Override
    public OnDiskGraphIndexWriter.Builder getWriterBuilder(Path path) throws FileNotFoundException {
        return new OnDiskGraphIndexWriter.Builder(this, path);
    }

    @Override
    public OnDiskSequentialGraphIndexWriter.Builder getWriterBuilder(IndexWriter out) {
        return new OnDiskSequentialGraphIndexWriter.Builder(this, out);
    }

    public void close() throws IOException {
        // caller is responsible for closing ReaderSupplier
    }

    @Override
    public String toString() {
        return String.format("OnDiskGraphIndex(layers=%s, entryPoint=%s, features=%s)", layerInfo, entryNode,
                features.keySet().stream().map(Enum::name).collect(Collectors.joining(",")));
    }

    @Override
    public int getMaxLevel() {
        return entryNode == null ? 0 : entryNode.level;
    }

    @Override
    public int maxDegree() {
        return layerInfo.stream().mapToInt(li -> li.degree).max().orElseThrow();
    }

    /**
     * Streams the L0 records of ordinals {@code [minNode, maxNode]} (inclusive) into the page
     * cache; see {@link ReaderSupplier#prefetch(long, long)}. An L0 record holds the node's id,
     * inline features (vector, fused codes), and adjacency, so warming it covers every read a
     * bulk scan makes for that node. Best-effort no-op when unsupported.
     */
    public void prefetchL0Records(int minNode, int maxNode) {
        if (maxNode < minNode) {
            return;
        }
        long start = neighborsOffset + l0Layout.offset(minNode);
        long end = neighborsOffset + l0Layout.offset(maxNode) + l0Layout.recordBytes;
        readerSupplier.prefetch(start, end - start);
    }

    /**
     * Announces the L0 record of {@code node} to the page cache ahead of its read; see
     * {@link ReaderSupplier#announce(long, long)}. Asynchronous where the reader supports it, so a
     * caller that knows which record it will read a few steps from now keeps the device busy instead
     * of faulting the records in one at a time. Best-effort no-op when unsupported.
     */
    public void announceL0Record(int node) {
        readerSupplier.announce(neighborsOffset + l0Layout.offset(node), l0Layout.recordBytes);
    }

    // re-declared to specify type
    @Override
    public View getView() {
        try {
            return new View(readerSupplier.get());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    @Override
    public double getAverageDegree(int level) {
        var view = this.getView();
        var it = this.getNodes(level);
        long sum = 0;
        while (it.hasNext()) {
            int node = it.next();
            sum += view.getNeighborsIterator(level, node).size();
        }
        return (double) sum / it.size();
    }

    /**
     * The compression of the codes this graph is searched with: PQ or ASH for fused codes, or the type its writer
     * declared for codes stored beside it ({@code withCompressionType}, format version 8). {@code NONE} means it is
     * searched with its stored vectors alone. Empty when unknown: nothing was declared, or the file was written
     * before version 8 and has no fused codes.
     */
    public java.util.Optional<io.github.jbellis.jvector.management.CompressionType> compressionType() {
        var recorded = recordedCompression.type();
        return recorded.isPresent() ? recorded : java.util.Optional.ofNullable(RecordedCompression.fusedType(features));
    }

    /**
     * Logs a warning, once per loaded graph, when an explicit-function search scores by a function other than the one
     * the graph records. The search still proceeds: some mismatches are deliberate, such as COSINE over a
     * DOT_PRODUCT graph of unit vectors. (Fused ASH graphs reject a mismatch instead.)
     *
     * @return whether this call logged
     */
    boolean warnIfNotRecorded(VectorSimilarityFunction vsf) {
        if (similarity == null || similarity == vsf || similarityMismatchLogged.getAndSet(true)) {
            return false;
        }
        logger.warn("The graph records {} similarity but is being searched by {}; its scores use {}. Search with "
                + "GraphSearcher.search(query, topK, rerankK, acceptOrds) to score by the recorded function. "
                + "Logged once per graph.", similarity, vsf, vsf);
        return true;
    }

    /** As {@link #warnIfNotRecorded(VectorSimilarityFunction)}, for a graph of int8 vectors. */
    boolean warnIfNotRecorded(ByteVectorSimilarityFunction bvsf) {
        if (byteSimilarity == null || byteSimilarity == bvsf || similarityMismatchLogged.getAndSet(true)) {
            return false;
        }
        logger.warn("The graph records {} similarity but is being searched by {}; its scores use {}. "
                + "Logged once per graph.", byteSimilarity, bvsf, bvsf);
        return true;
    }

    /**
     * Returns a preparer for queries scored by this graph's similarity function: one for its fused ASH model, or
     * one for its fused PQ codes, NVQ vectors or inline float vectors. Empty for a graph that doesn't know its float
     * similarity function (written before format version 7 and opened without one) or stores no float scorer, such
     * as an int8 graph; search those through the explicit-function path.
     * <p>
     * Reranking a prepared query ({@code scoreProviderFor(prepared, true)}) needs vectors the view can read: inline
     * vectors or NVQ. A fused-PQ graph whose vectors are stored only as separated features is still offered a
     * preparer, as its fused codes score prepared queries without reranking, but reranking throws
     * {@link UnsupportedOperationException}, as {@link View#rerankerFor} does for that graph.
     */
    @Override
    public java.util.Optional<io.github.jbellis.jvector.graph.similarity.QueryPreparer> queryPreparer() {
        var feature = features.get(FeatureId.FUSED_ASH);
        if (feature != null) {
            return java.util.Optional.of(new io.github.jbellis.jvector.quantization.ASHQueryPreparer(((FusedASH) feature).getASH()));
        }
        boolean scores = features.containsKey(FeatureId.FUSED_PQ) || features.containsKey(FeatureId.NVQ_VECTORS)
                || features.containsKey(FeatureId.INLINE_VECTORS);
        if (similarity == null || !scores) {
            return java.util.Optional.empty();
        }
        return java.util.Optional.of(new OnDiskQueryPreparer(this, similarity));
    }

    public class View implements FeatureSource, ScoringView, RandomAccessVectorValues {
        protected final RandomAccessReader reader;
        private final int[] neighbors;
        private int nodeDegree;
        // The node whose layer-0 neighbors are in neighbors[0, nodeDegree), or -1
        private int neighborsNode = -1;
        private EnumMap<FeatureId, Object> featureScratch;
        // the unvisited neighbors of a node and their scores, for score functions that score a batch at once
        private int[] batchNodes = new int[64];
        private float[] batchScores = new float[64];

        /**
         * Returns scratch confined to this view, allocating it on first use only.
         * Views and their scratch are not thread safe. A feature may reuse its scratch
         * for the next query only after the current query (including resume) is finished.
         * The feature owns any invalidation needed for previously returned scorers.
         */
        public <T> T getOrCreateFeatureScratch(FeatureId id, Class<T> type, Supplier<? extends T> factory) {
            Objects.requireNonNull(id, "id");
            Objects.requireNonNull(type, "type");
            Objects.requireNonNull(factory, "factory");
            if (!features.containsKey(id)) {
                throw new IllegalArgumentException("Feature is not present in this graph: " + id);
            }
            Object scratch = featureScratch == null ? null : featureScratch.get(id);
            if (scratch != null) return type.cast(scratch);
            T created = type.cast(Objects.requireNonNull(factory.get(), "feature scratch"));
            if (featureScratch == null) featureScratch = new EnumMap<>(FeatureId.class);
            featureScratch.put(id, created);
            return created;
        }

        public View(RandomAccessReader reader) {
            this.reader = reader;
            this.neighbors = new int[layerInfo.stream().mapToInt(li -> li.degree).max().orElse(0)];
        }

        @Override
        public int dimension() {
            return dimension;
        }

        // getVector isn't called on the hot path, only getVectorInto, so we don't bother using a shared value
        @Override
        public boolean isValueShared() {
            return false;
        }

        // vectors this view reads into when scoring in bulk (a view is used by one thread)
        private VectorFloat<?>[] bulkTargets;
        private final float[] bulkScores = new float[4];

        /** Reads the vectors into ones this view reuses, so scoring in bulk makes no new vector per read. */
        @Override
        public void similarityTo(VectorFloat<?> query, VectorSimilarityFunction vsf, int[] nodes, int count, float[] results) {
            if (bulkTargets == null) {
                bulkTargets = new VectorFloat<?>[4];
                for (int j = 0; j < 4; j++) {
                    bulkTargets[j] = vectorTypeSupport.createFloatVector(dimension);
                }
            }
            for (int i = 0; i < count; i += 4) {
                int n = Math.min(4, count - i);
                for (int j = 0; j < n; j++) {
                    getVectorInto(nodes[i + j], bulkTargets[j], 0);
                }
                vsf.compare(query, bulkTargets, n, bulkScores);
                System.arraycopy(bulkScores, 0, results, i, n);
            }
        }

        @Override
        public RandomAccessVectorValues copy() {
            throw new UnsupportedOperationException(); // need to copy reader
        }

        // package-private: OnDiskGraphIndexCompactor uses this for in-place neighbor refinement
        long offsetFor(int node, FeatureId featureId) {
            Feature feature = features.get(featureId);

            // Separated features are just global offset + node offset
            if (feature instanceof SeparatedFeature) {
                SeparatedFeature sf = (SeparatedFeature) feature;
                return sf.getOffset() + (node * (long) feature.featureSize());
            }

            // Inline features are in layer 0 only
            // skip node ID and get to the desired inline feature
            long skipInNode = Integer.BYTES + inlineOffsets.get(featureId);
            return baseNodeOffsetFor(node) + skipInNode;
        }

        // package-private: OnDiskGraphIndexCompactor uses this for in-place neighbor refinement
        long neighborsOffsetFor(int level, int node) {
            assert level == 0; // higher layers are in memory

            // skip node ID + inline features
            long skipInline = Integer.BYTES + inlineBlockSize;
            return baseNodeOffsetFor(node) + skipInline;
        }

        private long baseNodeOffsetFor(int node) {
            return neighborsOffset + l0Layout.offset(node);
        }


        @Override
        public RandomAccessReader featureReaderForNode(int node, FeatureId featureId) throws IOException {
            long offset = offsetFor(node, featureId);
            reader.seek(offset);
            return reader;
        }

        @Override
        public VectorFloat<?> getVector(int node) {
            VectorFloat<?> vec = vectorTypeSupport.createFloatVector(dimension);
            getVectorInto(node, vec, 0);
            return vec;
        }

        @Override
        public void getVectorInto(int node, VectorFloat<?> vector, int offset) {
            var feature = features.get(FeatureId.INLINE_VECTORS);
            if (feature == null) {
                feature = features.get(FeatureId.SEPARATED_VECTORS);
            }
            if (feature == null) {
                throw new UnsupportedOperationException("No full-resolution vectors in this graph");
            }

            try {
                long diskOffset = offsetFor(node, feature.id());
                reader.seek(diskOffset);
                vectorTypeSupport.readFloatVector(reader, dimension, vector, offset);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        /**
         * Returns the signed int8 vector stored for {@code node} via the
         * {@link FeatureId#INLINE_BYTE_VECTORS} or {@link FeatureId#SEPARATED_BYTE_VECTORS} feature.
         *
         * @throws UnsupportedOperationException if the graph was not written with
         *         {@link InlineByteVectors} or {@link SeparatedByteVectors}
         */
        public ByteSequence<?> getByteVector(int node) {
            ByteSequence<?> vec = vectorTypeSupport.createByteSequence(dimension);
            getByteVectorInto(node, vec);
            return vec;
        }

        /**
         * Reads the signed int8 vector stored for {@code node} into {@code destination}, which must have
         * exactly {@link #dimension()} elements. Use this instead of {@link #getByteVector(int)} on hot paths
         * to avoid allocating a new vector per read.
         *
         * @throws UnsupportedOperationException if the graph was not written with
         *         {@link InlineByteVectors} or {@link SeparatedByteVectors}
         */
        public void getByteVectorInto(int node, ByteSequence<?> destination) {
            var feature = features.get(FeatureId.INLINE_BYTE_VECTORS);
            if (feature == null) {
                feature = features.get(FeatureId.SEPARATED_BYTE_VECTORS);
            }
            if (feature == null) {
                throw new UnsupportedOperationException("No byte vectors in this graph");
            }
            try {
                long diskOffset = offsetFor(node, feature.id());
                reader.seek(diskOffset);
                vectorTypeSupport.readByteSequence(reader, destination);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        /**
         * Returns a {@link ScoreFunction.ExactScoreFunction} that scores candidates by reading
         * their int8 vectors from disk and comparing them byte×byte against {@code queryBytes}.
         * The resulting function reuses a single scratch vector and is NOT thread-safe.
         *
         * @throws UnsupportedOperationException if the graph was not written with
         *         {@link InlineByteVectors}
         * @throws IllegalArgumentException for a query {@code bvsf} can't score, such as a zero vector under COSINE
         */
        public ScoreFunction.ExactScoreFunction byteVectorRerankerFor(ByteSequence<?> queryBytes,
                                                                       ByteVectorSimilarityFunction bvsf) {
            if (!features.containsKey(FeatureId.INLINE_BYTE_VECTORS)) {
                throw new UnsupportedOperationException("No inline byte vectors in this graph");
            }
            warnIfNotRecorded(bvsf);
            var query = bvsf.similarityInput(queryBytes);
            return new ScoreFunction.ExactScoreFunction() {
                private final ByteSequence<?> scratch = vectorTypeSupport.createByteSequence(dimension);

                @Override
                public float similarityTo(int node) {
                    getByteVectorInto(node, scratch);
                    return bvsf.compare(query, scratch);
                }
            };
        }

        /**
         * Exact scores of {@code queryBytes} by the index's int8 similarity; see
         * {@link #byteVectorRerankerFor(ByteSequence, ByteVectorSimilarityFunction)}.
         *
         * @throws IllegalStateException when the index does not record an int8 similarity
         */
        public ScoreFunction.ExactScoreFunction byteVectorRerankerFor(ByteSequence<?> queryBytes) {
            if (byteSimilarity == null) {
                throw new IllegalStateException("The index does not record an int8 similarity");
            }
            return byteVectorRerankerFor(queryBytes, byteSimilarity);
        }

        public NodesIterator getNeighborsIterator(int level, int node) {
            try {
                int[] stored;

                if (level == 0) {
                    // For layer 0, read from disk
                    reader.seek(neighborsOffsetFor(level, node));
                    nodeDegree = reader.readInt();
                    assert nodeDegree <= neighbors.length
                            : String.format("Node %d neighborCount %d > M %d", node, nodeDegree, neighbors.length);
                    reader.read(neighbors, 0, nodeDegree);
                    neighborsNode = node;
                    stored = neighbors;
                } else {
                    // For levels > 0, read from memory
                    var imn = inMemoryNeighbors;
                    stored = imn.get(level).get(node);
                    nodeDegree = stored.length;
                    neighborsNode = -1;
                    assert stored != null : String.format("No neighbors found for node %d at level %d", node, level);

                }
                return new NodesIterator.ArrayNodesIterator(stored, nodeDegree);
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        public void getPackedNeighbors(int node, FeatureId featureId, Consumer<RandomAccessReader> featureConsumer) throws IOException {
            Feature feature = features.get(featureId);
            if (!feature.isFused()) {
                throw new UnsupportedOperationException("Only fused features are supported with packed neighbors");
            }

            long offset = offsetFor(node, featureId);
            reader.seek(offset);
            featureConsumer.accept(reader);

            if (!format.supportsFusedFeatures()) {
                reader.seek(neighborsOffsetFor(0, node));
            }

            nodeDegree = reader.readInt();
            assert nodeDegree <= neighbors.length
                    : String.format("Node %d neighborCount %d > M %d", node, nodeDegree, neighbors.length);
            reader.read(neighbors, 0, nodeDegree);
            neighborsNode = node;
        }

        /**
         * Internal source cache shared by scoring instances. This map is read-only: modifying
         * it invalidates the immutable graph's scoring state and retained-memory accounting.
         */
        public Int2ObjectHashMap<FusedFeature.InlineSource> getInlineSourceFeatures() {
            return OnDiskGraphIndex.this.inMemoryFeatures;
        }

        @Override
        public void processNeighbors(int level, int node, ScoreFunction scoreFunction, IntMarker visited, NeighborProcessor neighborProcessor) {
            var useEdgeLoading = scoreFunction.supportsSimilarityToNeighbors();
            if (useEdgeLoading && level == 0) {
                scoreFunction.enableSimilarityToNeighbors(node);
                // A score function bound to another view loads the neighbors there, not here
                if (neighborsNode != node) getNeighborsIterator(0, node);

                for (int i = 0; i < nodeDegree; i++) {
                    var friendOrd = neighbors[i];
                    if (visited.mark(friendOrd)) {
                        float friendSimilarity = scoreFunction.similarityToNeighbor(node, i);
                        neighborProcessor.process(friendOrd, friendSimilarity);
                    }
                }
            } else if (scoreFunction.supportsBatchScoring()) {
                // Gather the unvisited neighbors, score them in one batch, then hand them on in neighbor order.
                int count = 0;
                for (var it = getNeighborsIterator(level, node); it.hasNext(); ) {
                    var friendOrd = it.nextInt();
                    if (visited.mark(friendOrd)) {
                        if (count == batchNodes.length) {
                            batchNodes = java.util.Arrays.copyOf(batchNodes, count * 2);
                            batchScores = java.util.Arrays.copyOf(batchScores, count * 2);
                        }
                        batchNodes[count++] = friendOrd;
                    }
                }
                scoreFunction.similarityTo(batchNodes, count, batchScores);
                for (int i = 0; i < count; i++) neighborProcessor.process(batchNodes[i], batchScores[i]);
            } else {
                var it = getNeighborsIterator(level, node);
                while (it.hasNext()) {
                    var friendOrd = it.nextInt();
                    if (visited.mark(friendOrd)) {
                        float friendSimilarity = scoreFunction.similarityTo(friendOrd);
                        neighborProcessor.process(friendOrd, friendSimilarity);
                    }
                }
            }
        }

        @Override
        public int size() {
            // For vector operations we only care about layer 0
            return OnDiskGraphIndex.this.size(0);
        }

        @Override
        public NodeAtLevel entryNode() {
            return entryNode;
        }

        @Override
        public int getIdUpperBound() {
            return idUpperBound;
        }

        @Override
        public boolean contains(int level, int node) {
            if (level == 0) {
                if (node < 0 || node >= idUpperBound) return false;
                // a gap's record holds id -1; an index without gaps has none to read for
                return idUpperBound == layerInfo.get(0).size || isNodeRecord(node);
            }
            return inMemoryNeighbors.get(level).containsKey(node);
        }

        private boolean isNodeRecord(int node) {
            try {
                reader.seek(baseNodeOffsetFor(node));
                return reader.readInt() != -1;
            } catch (IOException e) {
                throw new UncheckedIOException(e);
            }
        }

        @Override
        public Bits liveNodes() {
            return Bits.ALL;
        }

        /**
         * True for this class, whose neighbor lists come from the file. A subclass may change the neighbors it
         * reports, so it reports false unless it overrides this.
         */
        @Override
        public boolean neighborsAreFixed() {
            return getClass() == View.class;
        }

        @Override
        public void close() throws IOException {
            featureScratch = null;
            reader.close();
        }

        @Override
        public VectorSimilarityFunction similarityFunction() {
            return similarity;
        }

        @Override
        @SuppressWarnings("deprecation")
        public ScoreFunction.ExactScoreFunction rerankerFor(VectorFloat<?> queryVector, VectorSimilarityFunction vsf) {
            // An ASH index scores only by its model's similarity, so its reranker must use the same one.
            var ashFeature = (FusedASH) features.get(FeatureId.FUSED_ASH);
            if (ashFeature != null && vsf != ashFeature.getASH().similarityFunction()) {
                throw new IllegalArgumentException("The index's ASH model was trained for "
                        + ashFeature.getASH().similarityFunction() + "; requested reranking by " + vsf);
            }
            // Otherwise scored by vsf; a different similarity than the index's is logged, not refused.
            warnIfNotRecorded(vsf);
            if (features.containsKey(FeatureId.INLINE_VECTORS)) {
                // Exact scores of the inline vectors, reporting the dot-product bound adaptive stopping needs: the
                // query's length times the largest stored length (NaN when the header did not store it).
                float maxNorm = ((InlineVectors) features.get(FeatureId.INLINE_VECTORS)).maxVectorNorm();
                return new ScoreFunction.ExactScoreFunction() {
                    private final VectorFloat<?> scratch = vectorTypeSupport.createFloatVector(dimension);

                    @Override
                    public float similarityTo(int node2) {
                        getVectorInto(node2, scratch, 0);
                        return vsf.compare(queryVector, scratch);
                    }

                    @Override
                    public float dotProductBound() {
                        return (float) Math.sqrt(io.github.jbellis.jvector.vector.VectorUtil.dotProduct(queryVector, queryVector))
                                * maxNorm;
                    }
                };
            } else if (features.containsKey(FeatureId.NVQ_VECTORS)) {
                return ((NVQ) features.get(FeatureId.NVQ_VECTORS)).rerankerFor(queryVector, vsf, this);
            } else if (features.containsKey(FeatureId.INLINE_AINT8_VECTORS)) {
                return ((InlineAffineInt8Vectors) features.get(FeatureId.INLINE_AINT8_VECTORS))
                        .rerankerFor(queryVector, vsf, this);
            } else if (features.containsKey(FeatureId.INLINE_BYTE_VECTORS)) {
                // A float query cannot score int8 vectors; they are reranked by an int8 query.
                throw new UnsupportedOperationException("This graph stores int8 vectors; rerank with byteVectorRerankerFor");
            } else {
                throw new UnsupportedOperationException("No reranker available for this graph");
            }
        }

        /**
         * {@inheritDoc}
         *
         * @throws UnsupportedOperationException if {@code rerank} is true, or the graph has no fused codes, and
         *         the graph stores its vectors only as separated features, which this view can't read
         */
        @Override
        public io.github.jbellis.jvector.graph.similarity.SearchScoreProvider scoreProviderFor(
                io.github.jbellis.jvector.graph.similarity.PreparedQuery prepared, boolean rerank) {
            var feature = (FusedASH) features.get(FeatureId.FUSED_ASH);
            if (feature != null) {
                var asf = feature.approximateScoreFunctionFor(prepared, this);
                // The ASH model fixes the similarity: approximate and exact scores both use it.
                var similarity = feature.getASH().similarityFunction();
                var rr = rerank ? rerankerFor(prepared.queryVector(), similarity) : null;
                return new io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider(asf, rr, similarity);
            }
            var state = OnDiskQueryPreparer.prepared(OnDiskGraphIndex.this, prepared);
            var fusedPQ = (FusedPQ) features.get(FeatureId.FUSED_PQ);
            if (fusedPQ == null) {
                // the exact scores are the only ones, so there is nothing to rerank
                return new io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider(
                        preparedReranker(state), null, state.similarity);
            }
            var rr = rerank ? preparedReranker(state) : null;
            var asf = fusedPQ.approximateScoreFunctionFor(state.query, state.partialSums, state.queryMagnitudeSquared,
                    state.similarity, this, rr);
            return new io.github.jbellis.jvector.graph.similarity.DefaultSearchScoreProvider(asf, rr, state.similarity);
        }

        /** As {@link #rerankerFor}, from a prepared query's state. */
        private ScoreFunction.ExactScoreFunction preparedReranker(OnDiskQueryPreparer.State state) {
            if (features.containsKey(FeatureId.INLINE_VECTORS)) {
                return rerankerFor(state.query, state.similarity);
            } else if (state.nvqFunction != null) {
                return ((NVQ) features.get(FeatureId.NVQ_VECTORS)).rerankerFor(state.nvqFunction, this);
            } else {
                throw new UnsupportedOperationException("No reranker available for this graph");
            }
        }

        @Override
        public boolean hasApproximateScores() {
            return features.containsKey(FeatureId.FUSED_PQ) || features.containsKey(FeatureId.FUSED_ASH);
        }

        @Override
        @SuppressWarnings("deprecation")
        public ScoreFunction.ApproximateScoreFunction approximateScoreFunctionFor(VectorFloat<?> queryVector, VectorSimilarityFunction vsf) {
            warnIfNotRecorded(vsf);
            if (features.containsKey(FeatureId.FUSED_PQ)) {
                return ((FusedPQ) features.get(FeatureId.FUSED_PQ)).approximateScoreFunctionFor(queryVector, vsf, this, rerankerFor(queryVector, vsf));
            } else if (features.containsKey(FeatureId.FUSED_ASH)) {
                return ((FusedASH) features.get(FeatureId.FUSED_ASH)).approximateScoreFunctionFor(queryVector, vsf, this, rerankerFor(queryVector, vsf));
            } else {
                throw new UnsupportedOperationException("No approximate score function available for this graph");
            }
        }
    }

    /** Convenience function for writing a vanilla DiskANN-style index with no extra Features. */
    public static void write(GraphIndex graph, RandomAccessVectorValues vectors, Path path) throws IOException {
        write(graph, vectors, OnDiskGraphIndexWriter.sequentialRenumbering(graph), path);
    }

    /** Convenience function for writing a vanilla DiskANN-style index with no extra Features. */
    public static void write(GraphIndex graph,
                             RandomAccessVectorValues vectors,
                             Map<Integer, Integer> oldToNewOrdinals,
                             Path path)
            throws IOException
    {
        try (var writer = new OnDiskGraphIndexWriter.Builder(graph, path).withMap(oldToNewOrdinals)
                .with(new InlineVectors(vectors.dimension()))
                .build())
        {
            var suppliers = Feature.singleStateFactory(FeatureId.INLINE_VECTORS,
                    nodeId -> new InlineVectors.State(vectors.getVector(nodeId)));
            writer.write(suppliers);
        }
    }

    @VisibleForTesting
    static boolean areHeadersEqual(OnDiskGraphIndex g1, OnDiskGraphIndex g2) {
        return g1.version == g2.version &&
                g1.dimension == g2.dimension &&
                g1.entryNode.equals(g2.entryNode) &&
                g1.layerInfo.equals(g2.layerInfo);
    }
}