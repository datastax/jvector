#!/usr/bin/env python3
"""Randomized end-to-end stress testing with BenchYAML.

Each case is one randomly generated index-parameters YAML: an index type, a construction
and a search compression, reranking, graph settings and search settings, sampled from
the combinations BenchYAML accepts. Every case runs in its own JVM, so a crash fails one
case and leaves an hs_err file behind. A case can also run under several variants
(vectorization providers and native ISA caps) and their results are compared.

Each case gets one outcome:
  pass          ran, and every row's recall is above the floor
  low-recall    ran, but a row's recall is below the floor for its kind of search
  mismatch      variants of the case disagree on recall by more than the tolerance
  rejected      BenchYAML rejected the generated config; a sampler bug or a gap between
                the documented and the enforced rules
  error         the JVM exited with an exception
  crash         the JVM died on a signal or wrote an hs_err file
  timeout       the case ran longer than --timeout

Commands:
  run        generate and run cases until --cases or --hours is reached
  replay     rerun one saved case directory, with its YAML and variants
  summarize  rebuild results.csv, cases.csv and summary.txt from an output directory

See docs/stress-testing.md.
"""
# Copyright DataStax, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parent.parent
YAML_CONFIGS = REPO / "jvector-examples/yaml-configs"

# Datasets from the public catalog: (dimension, base vectors). The sampler keeps compression
# settings valid and meaningful for the dimension (no BQ on small vectors, ASH projections of
# at least MIN_ASH_DIMS, PQ subspaces of at least 4 dimensions) and builds the larger datasets
# on several workers. Int8 datasets are left out: they accept only uncompressed on-disk indexes.
DATASETS = {
    "e5-small-v2-100k": (384, 99_443),
    "gecko-100k": (768, 98_391),
    "cohere-english-v3-100k": (1024, 99_685),
    "ada002-100k": (1536, 99_287),
    "openai-v3-small-1536-100k": (1536, 100_000),
    "e5-base-v2-100k": (768, 99_446),
    "glove-25-angular": (25, 1_183_514),
    "glove-50-angular": (50, 1_183_514),
    "glove-100-angular": (100, 1_183_514),
    "nytimes-256-angular": (256, 290_000),
    "lastfm-64-dot": (65, 292_385),
    "sift-128-euclidean": (128, 1_000_000),
}
# Fewer projected dimensions than this make ASH scores close to noise: a graph built or searched
# with them measures nothing useful (a 50-dimensional dataset once got 8, and recall 0.03).
MIN_ASH_DIMS = 16
# Datasets with more base vectors than this are never built on fewer than 2 workers: one worker
# took up to 22 minutes on glove-50.
SINGLE_WORKER_MAX_VECTORS = 300_000
DEFAULT_DATASETS = ["e5-small-v2-100k", "gecko-100k", "cohere-english-v3-100k", "glove-50-angular",
                    "sift-128-euclidean"]

OUTCOMES = ["pass", "low-recall", "mismatch", "rejected", "error", "crash", "timeout"]


# ---------------------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------------------

def ash_projected_dims(dim, ratio, bits):
    """Projected dimensions BenchYAML derives from compressionRatio (yaml/Compression.java)."""
    header = 40
    target = max(header + 64, dim * 32 // ratio)
    minimum = (64 + bits - 1) // bits * bits
    payload_target = max(minimum, target - header)
    lower = max(minimum, payload_target // bits * bits)
    upper = max(minimum, (payload_target + bits - 1) // bits * bits)
    payload = lower if abs(lower - payload_target) <= abs(upper - payload_target) else upper
    return payload // bits


def sample_ash(rng, dim, construction_scoring=None):
    """ASH parameters whose projected dimension count is at least MIN_ASH_DIMS (a quarter of a
    smaller dataset's dimension) and at most the dataset dimension."""
    least = min(MIN_ASH_DIMS, max(1, dim // 4))
    choices = [(ratio, bits) for ratio in (8, 16, 32, 64, 128, 256) for bits in (1, 1, 2, 2, 3, 4, 4, 8)
               if least <= ash_projected_dims(dim, ratio, bits) <= dim]
    ratio, bits = rng.choice(choices)
    return {
        "compressionRatio": ratio,
        "optimizer": rng.choice(["ITQ", "RANDOM"]),
        "bitsPerDimension": bits,
        # Symmetric and mixed construction scoring require one landmark.
        "landmarkCount": 1 if construction_scoring in ("symmetric", "mixed") or rng.random() < 0.6
        else rng.choice([2, 4, 16]),
    }


def sample_pq(rng, dim, fused):
    factors = [f for f in (2, 4, 8, 16) if dim // f >= 4] or [1]
    params = {"mFactor": rng.choice(factors), "k": 256 if fused or rng.random() < 0.8 else rng.choice([16, 64])}
    if rng.random() < 0.2:
        params["anisotropicThreshold"] = rng.choice([0.2, 0.4])
    if rng.random() < 0.2:
        params["centerData"] = rng.choice(["Yes", "No"])
    return params


def compression_entry(kind, params=None, scoring=None):
    entry = {"type": kind}
    if scoring:
        entry["scoring"] = scoring
    if params:
        entry["parameters"] = params
    return entry


def sample_case(rng, datasets, onDiskIndexVersion):
    """One index-parameters config as a dict, within BenchYAML's documented rules."""
    dataset = rng.choice(datasets)
    dim, base_vectors = DATASETS[dataset]
    big = dim >= 256

    index_type = rng.choice(["inMemory", "onDisk"])
    streaming = rng.random() < 0.25
    construction = {"type": index_type}

    # Construction compression. Streaming builds take one ASH, PQ, AINT8 or None entry.
    build_kinds = ["None", "ASH", "PQ", "AINT8"] + (["BQ"] if big and not streaming else [])
    build_kind = rng.choice(build_kinds)

    fused = index_type == "onDisk" and not streaming and rng.random() < 0.5
    cold_start = 0
    if streaming:
        construction["streaming"] = "Yes"
        if build_kind in ("ASH", "PQ", "AINT8"):
            # A PQ cold start must be at least k (at most 256) vectors.
            cold_start = rng.choice([0, 0, 5000, 20000])
            construction["coldStartSize"] = [cold_start]
    if index_type == "onDisk":
        construction["writerMode"] = rng.choice(["parallel", "sequential"])
        if rng.random() < 0.2:
            construction["pageAlignment"] = 4096
        construction["fusedGraph"] = ["Yes" if fused else "No"]

    if rng.random() < 0.3:
        construction["workers"] = rng.choice([1, 2, 4] if base_vectors <= SINGLE_WORKER_MAX_VECTORS else [2, 4])
    construction["outDegree"] = [rng.choice([8, 16, 32, 48, 64])]
    construction["efConstruction"] = [rng.choice([32, 64, 100, 200])]
    construction["neighborOverflow"] = [rng.choice([1.0, 1.2, 1.5, 2.0])]
    hierarchy = rng.random() < 0.7
    construction["addHierarchy"] = ["Yes" if hierarchy else "No"]
    if hierarchy and not streaming and rng.random() < 0.2:
        construction["upperLayerDegree"] = [rng.choice([8, 16, 32])]
    construction["refineFinalGraph"] = [rng.choice(["Yes", "No"])]

    scoring = None
    if build_kind == "ASH":
        scoring = rng.choice([None, "symmetric", "asymmetric", "mixed"])
        build_entry = compression_entry("ASH", sample_ash(rng, dim, scoring or "symmetric"), scoring)
        if cold_start > 0:
            # A cold start trains a model with one landmark.
            build_entry["parameters"]["landmarkCount"] = 1
    elif build_kind == "PQ":
        build_entry = compression_entry("PQ", sample_pq(rng, dim, False))
    else:
        build_entry = compression_entry(build_kind)
    construction["compression"] = [build_entry]

    # Search compression. A fused graph needs ASH or PQ (PQ with k=256). BQ is searched
    # only with a reranker; on its own it measures nothing useful.
    if fused:
        search_kind = rng.choice(["ASH", "PQ"])
    else:
        search_kind = rng.choice(["None", "ASH", "PQ", "AINT8"] + (["BQ"] if big else []))
    if search_kind == "ASH":
        # Reusing the construction model is a path of its own, so do it half the time.
        if build_kind == "ASH" and rng.random() < 0.5:
            search_params = {k: v for k, v in build_entry["parameters"].items()}
        else:
            search_params = sample_ash(rng, dim)
        search_entry = compression_entry("ASH", search_params)
    elif search_kind == "PQ":
        if build_kind == "PQ" and (not fused or build_entry["parameters"]["k"] == 256) and rng.random() < 0.5:
            search_params = dict(build_entry["parameters"])
        else:
            search_params = sample_pq(rng, dim, fused)
        search_entry = compression_entry("PQ", search_params)
    else:
        search_entry = compression_entry(search_kind)

    # Reranking. Search None scores source vectors, so it takes no reranker. A fused graph
    # needs FP32, NVQ or AINT8. An inMemory streaming index reranks from source vectors.
    # AINT8 reranking reads rows stored in the index, so it is onDisk only.
    if search_kind == "None":
        reranking = "None"
    elif fused:
        reranking = rng.choice(["FP32", "NVQ", "AINT8"])
    elif streaming and index_type == "inMemory":
        reranking = "FP32" if search_kind == "BQ" else rng.choice(["FP32", "None"])
    elif search_kind == "BQ":
        reranking = rng.choice(["FP32", "NVQ", "AINT8"] if index_type == "onDisk" else ["FP32"])
    else:
        reranking = rng.choice(["FP32", "NVQ", "AINT8", "None"] if index_type == "onDisk" else ["FP32", "None"])
    construction["reranking"] = {"type": reranking}
    construction["useSavedIndexIfExists"] = "No"

    # One ASH query projection per JVM: every ASH entry gets the same one or none.
    projection = rng.choice([None, None, "auto", "fp32"])
    if projection:
        for entry in (build_entry, search_entry):
            if entry["type"] == "ASH" and (entry is search_entry or entry.get("scoring") in ("asymmetric", "mixed")):
                entry["parameters"]["queryProjection"] = projection

    top_k = rng.choice([10, 10, 100])
    multipliers = sorted(rng.sample([1.0, 1.5, 2.0, 4.0], rng.randint(1, 3)))
    search = {
        "topKOverquery": {top_k: multipliers},
        "useSearchPruning": [rng.choice(["Yes", "No"])],
    }
    if rng.random() < 0.3:
        search["queryExecution"] = "queued"
        if search_kind == "ASH" and rng.random() < 0.5:
            search_entry["parameters"]["maxBatchSize"] = rng.choice([1, 4, 8, 16])
        if rng.random() < 0.3:
            search["requestsPerWorker"] = rng.choice([1, 8])
    if rng.random() < 0.3:
        search["workers"] = rng.choice([[1], [4], [1, "max"]])
    search["compression"] = [search_entry]

    return {
        "yamlSchemaVersion": 3,
        "onDiskIndexVersion": onDiskIndexVersion,
        "dataset": dataset,
        "construction": construction,
        "search": search,
    }


def code_bits_per_dimension(entry, dim):
    """Bits of search code per original dimension; 32 for source vectors."""
    params = entry.get("parameters", {})
    if entry["type"] == "ASH":
        bits = params["bitsPerDimension"]
        return round(ash_projected_dims(dim, params["compressionRatio"], bits) * bits / dim, 2)
    if entry["type"] == "PQ":
        return round(max(1, dim // params["mFactor"]) * math.log2(params["k"]) / dim, 2)
    return {"BQ": 1.0, "AINT8": 8.0}.get(entry["type"], 32.0)


def describe(config):
    """Flat summary of a sampled config, used for the per-dimension breakdown."""
    c, s = config["construction"], config["search"]
    b, q = c["compression"][0], s["compression"][0]
    # A streaming ASH, PQ or AINT8 index is searched with the codes it built, whatever search says.
    if c.get("streaming") == "Yes" and b["type"] in ("ASH", "PQ", "AINT8"):
        q = b
    return {
        "dataset": config["dataset"],
        "index_type": c["type"],
        "streaming": c.get("streaming", "No"),
        "fused": (c.get("fusedGraph") or ["No"])[0],
        "build": b["type"],
        "build_scoring": b.get("scoring", ""),
        "search": q["type"],
        "reranking": c["reranking"]["type"],
        "writer": c.get("writerMode", ""),
        "page_alignment": c.get("pageAlignment", ""),
        "M": c["outDegree"][0],
        "hierarchy": c["addHierarchy"][0],
        "upper_degree": (c.get("upperLayerDegree") or [""])[0],
        "query_execution": s.get("queryExecution", "direct"),
        "pruning": s["useSearchPruning"][0],
        "ash_bits": q.get("parameters", {}).get("bitsPerDimension", "") if q["type"] == "ASH" else "",
        "ash_landmarks": q.get("parameters", {}).get("landmarkCount", "") if q["type"] == "ASH" else "",
        "cold_start": (c.get("coldStartSize") or [""])[0],
        "code_bits_per_dim": code_bits_per_dimension(q, DATASETS[config["dataset"]][0]),
    }


# ---------------------------------------------------------------------------------------
# YAML output (BenchYAML reads Yes/No as booleans, so values are written unquoted)
# ---------------------------------------------------------------------------------------

def scalar(value):
    if isinstance(value, float):
        return repr(value)
    return str(value)


def to_yaml(value, indent=0):
    pad = " " * indent
    lines = []
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(item, dict):
                lines.append(f"{pad}{key}:")
                lines.append(to_yaml(item, indent + 2))
            elif isinstance(item, list) and item and isinstance(item[0], dict):
                lines.append(f"{pad}{key}:")
                for entry in item:
                    body = to_yaml(entry, indent + 4).splitlines()
                    lines.append(f"{pad}  - {body[0].strip()}")
                    lines.extend(body[1:])
            elif isinstance(item, list):
                lines.append(f"{pad}{key}: [{', '.join(scalar(v) for v in item)}]")
            else:
                lines.append(f"{pad}{key}: {scalar(item)}")
    return "\n".join(lines)


RUN_CONFIG = """\
# Generated by run-stress.py: short measurements, recall and visited nodes logged to CSV.
yamlSchemaVersion: 1
onDiskIndexVersion: {version}
benchmarks:
  throughput: [ AVG ]
  count:      [ visited ]
  accuracy:   [ recall ]
measurement:
  throughput:
    warmup: none
    warmupPasses: 0
    passes: 1
    minSeconds: 0
console:
  benchmarks:
    count:      [ visited ]
    accuracy:   [ recall ]
  metrics:
    construction: [ index_build_time_s ]
logging:
  dir: logging
  jvectorRef: "{ref}"
  runId: "{run_id}"
  type: csv
  benchmarks:
    throughput: [ AVG ]
    count:      [ visited ]
    accuracy:   [ recall ]
  metrics:
    construction: [ index_build_time_s ]
"""


# ---------------------------------------------------------------------------------------
# Running
# ---------------------------------------------------------------------------------------

def source_ref():
    try:
        ref = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                                        text=True).strip()
        return ref + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_jar(java_home):
    """Build jvector-examples with its dependencies and return the jar-with-dependencies."""
    mvn = shutil.which("mvn") or str(REPO / "mvnw")
    env = dict(os.environ)
    if java_home:
        env["JAVA_HOME"] = java_home
        env["PATH"] = f"{java_home}/bin:{env['PATH']}"
    for var in ("JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS"):
        env.pop(var, None)
    log = REPO / "jvector-examples/target/stress-build.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"Building BenchYAML from {REPO} (log: {log}) ...", flush=True)
    with open(log, "w") as out:
        rc = subprocess.call([mvn, "-B", "-q", "package", "-DskipTests", "-pl", "jvector-examples", "-am"],
                             cwd=REPO, env=env, stdout=out, stderr=subprocess.STDOUT)
    if rc != 0:
        sys.exit(f"Build failed; see {log}")
    jars = sorted((REPO / "jvector-examples/target").glob("*-jar-with-dependencies.jar"),
                  key=lambda p: p.stat().st_mtime)
    if not jars or jars[-1].stat().st_mtime < started:
        sys.exit("The build did not write a jar-with-dependencies in jvector-examples/target")
    return jars[-1]


def prepare_config_tree(output, data_dir, extra_catalogs):
    """The yaml-configs tree BenchYAML reads relative to its working directory."""
    tree = output / "work/jvector-examples/yaml-configs"
    catalogs = tree / "dataset-catalogs"
    if catalogs.exists():
        shutil.rmtree(catalogs)
    catalogs.mkdir(parents=True)
    for name in ("dataset-metadata.yml", "datasets.yml"):
        shutil.copy(YAML_CONFIGS / name, tree / name)
    shutil.copy(YAML_CONFIGS / "dataset-catalogs/public-catalog.yaml", catalogs / "public-catalog.yaml")
    for catalog in extra_catalogs:
        text = Path(catalog).read_text().replace("${JVECTOR_BENCH_DATA_DIR}", str(data_dir))
        (catalogs / Path(catalog).name).write_text(text)
    return tree


def parse_variant(spec):
    """'native', 'panama', 'default' or 'native@avx2' -> (name, provider, isa cap)."""
    provider, _, isa = spec.partition("@")
    if provider not in ("native", "panama", "default"):
        raise argparse.ArgumentTypeError(f"unknown provider in variant {spec!r}")
    if isa and provider != "native":
        raise argparse.ArgumentTypeError(f"an ISA cap applies only to the native provider: {spec!r}")
    return spec.replace("@", "-")


def variant_parts(name):
    provider, _, isa = name.partition("-")
    return provider, isa


def run_variant(case_dir, variant, settings, config_tree):
    """Run one case under one variant; return its record (outcome before recall checks)."""
    provider, isa = variant_parts(variant)
    work = case_dir / variant
    if work.exists():
        shutil.rmtree(work)
    (work / "jvector-examples").mkdir(parents=True)
    (work / "jvector-examples/yaml-configs").symlink_to(config_tree.resolve())
    tmp = work / "tmp"
    tmp.mkdir()
    run_config = work / "run.yml"
    run_config.write_text(RUN_CONFIG.format(version=settings["onDiskIndexVersion"], ref=settings["ref"],
                                            run_id=f"{case_dir.name}-{variant}"))

    java = Path(settings["java_home"]) / "bin/java" if settings["java_home"] else "java"
    command = [str(java), "--add-modules=jdk.incubator.vector", "--enable-native-access=ALL-UNNAMED",
               "-ea" if settings["assertions"] else "-da", f"-Xmx{settings['heap']}",
               f"-XX:ErrorFile={work}/hs_err_pid%p.log", f"-Djava.io.tmpdir={tmp}",
               "-Djava.util.logging.SimpleFormatter.format=%5$s%6$s%n",
               f"-Djvector.vectorization_provider={provider}",
               "-Djvector.bench.verifyConcurrentResults=true",
               f"-Djvector.bench.sourceRef={settings['ref']}",
               f"-Djvector.bench.runConfig={run_config}",
               *settings["jvm_args"],
               "-cp", str(settings["jar"]), "io.github.jbellis.jvector.example.BenchYAML",
               str(case_dir / "index.yml")]
    env = {k: v for k, v in os.environ.items()
           if k not in ("JAVA_TOOL_OPTIONS", "JDK_JAVA_OPTIONS", "_JAVA_OPTIONS", "JVECTOR_MAX_ISA")}
    env["DATASET_CACHE_DIR"] = str(settings["data_dir"])
    if isa:
        env["JVECTOR_MAX_ISA"] = isa
    (work / "command.txt").write_text(
        (f"JVECTOR_MAX_ISA={isa} " if isa else "") + f"DATASET_CACHE_DIR={settings['data_dir']} \\\n  "
        + " \\\n  ".join(command) + "\n")

    started = time.time()
    with open(work / "output.log", "w") as log:
        process = subprocess.Popen(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            rc = process.wait(timeout=settings["timeout"])
            timed_out = False
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            rc = process.wait()
            timed_out = True
        except KeyboardInterrupt:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
            raise
    seconds = round(time.time() - started, 1)

    output = (work / "output.log").read_text(errors="replace")
    hs_err = sorted(work.glob("hs_err_pid*.log"))
    rows = read_rows(work)
    if timed_out:
        outcome, detail = "timeout", f"killed after {settings['timeout']} s"
    elif rc < 0 or rc >= 128 or hs_err:
        sig = -rc if rc < 0 else rc - 128 if rc >= 128 else None
        outcome = "crash"
        detail = (f"signal {sig}" if sig else f"exit {rc}") + (f", {hs_err[0].name}" if hs_err else "")
    elif rc != 0:
        outcome, detail = classify_exception(output, rc)
    elif not rows:
        outcome, detail = "error", "exited 0 but logged no results"
    else:
        outcome, detail = "pass", ""

    if outcome == "pass" and not settings["keep"]:
        for leftover in ("tmp", "index_cache", "compressor_cache", "pq_cache"):
            shutil.rmtree(work / leftover, ignore_errors=True)
    # Checks that matched only when repeated: the JIT recompiled a kernel between two searches.
    transients = sum(int(m.replace(",", "")) for m in
                     re.findall(r"\[Validation\] ([\d,]+) of [\d,]+ queries matched only when repeated", output))
    return {"variant": variant, "outcome": outcome, "detail": detail, "exit": rc, "seconds": seconds,
            "transients": transients, "rows": rows}


# Frames of BenchYAML's config validation: the YAML classes, Grid's case checks and the
# compressor parameter checks they call.
VALIDATION_FRAME = re.compile(r"\.example\.(yaml\.|Grid\.validate|util\.CompressorParameters\S*validateFor"
                              r"|StreamingBuild\.validate)")


def classify_exception(output, rc):
    """rejected for a config validation failure, error for any other exception."""
    lines = output.splitlines()
    top = next((i for i, l in enumerate(lines) if l.startswith('Exception in thread "main" ')), None)
    if top is None:
        tail = " | ".join(l.strip() for l in lines[-3:] if l.strip())
        return "error", f"exit {rc}: {tail}"[:300]
    # The deepest cause names the exception that started it; its frames say where it was thrown.
    start, header = top, lines[top][len('Exception in thread "main" '):]
    for i in range(top + 1, len(lines)):
        if lines[i].lstrip().startswith("Caused by: "):
            start, header = i, lines[i].lstrip()[len("Caused by: "):]
    match = re.match(r"([\w.$]+(?:Exception|Error|Throwable))(?::\s*(.*))?$", header)
    exception, message = (match.group(1), match.group(2) or "") if match else ("Exception", header)
    frames = [l.strip() for l in lines[start + 1:start + 20] if l.strip().startswith("at ")]
    rejected = (exception.endswith("IllegalArgumentException")
                and any(VALIDATION_FRAME.search(f) for f in frames[:6]))
    detail = f"{exception.rsplit('.', 1)[-1]}: {message.strip()}"[:300]
    return ("rejected" if rejected else "error"), detail


def read_rows(work):
    rows = []
    for path in sorted((work / "logging").rglob("experiments.csv")):
        with open(path, newline="") as f:
            rows.extend(csv.DictReader(f))
    return rows


IGNORED_KEY_COLUMNS = {"schema_version", "run_id", "run_uuid", "system_id", "jvector_ref", "query_threads",
                       "ash_query_projection_effective"}


def row_key(row):
    return tuple((k, v) for k, v in sorted(row.items())
                 if k and k not in IGNORED_KEY_COLUMNS and not k.startswith("search."))


def recall_of(row):
    for key, value in row.items():
        if key and key.startswith("search.accuracy.recall_at_") and value not in (None, ""):
            try:
                return float(value)
            except ValueError:
                return None
    return None


def floor_for(row, settings, described):
    """The recall floor for a row of the case described. Exact search, and ASH or PQ codes
    of at least one bit per dimension rescored from at least twice the candidates, should come
    close to the graph's own recall. Anything else can be weak without being wrong: smaller codes
    lose more, and BQ depends heavily on the data, whether it searches the graph or built it."""
    code_bits = described.get("code_bits_per_dim", 1.0)
    compressor = row.get("search_compressor") or "None"
    if compressor.startswith("Binary") or described.get("build") == "BQ":
        return settings["floor_bq"]
    if compressor.startswith("None"):
        return settings["floor"]
    try:
        overquery = float(row.get("overquery") or 1)
    except ValueError:
        overquery = 1.0
    if row.get("reranking_type") in ("FP32", "NVQ") and overquery >= 2 and code_bits >= 1:
        return settings["floor"]
    # Codes under one bit per dimension only have to beat a collapse, such as codes scored
    # against the wrong vectors.
    return settings["floor_unreranked"] if code_bits >= 1 else settings["floor_unreranked"] / 4


def check_recall(record, settings, described):
    if record["outcome"] != "pass":
        return
    for row in record["rows"]:
        recall = recall_of(row)
        floor = floor_for(row, settings, described)
        if recall is not None and recall < floor:
            record["outcome"] = "low-recall"
            record["detail"] = (f"recall {recall:.3f} < {floor} at topK {row.get('topK')} overquery "
                                f"{row.get('overquery')} ({row.get('search_compressor')}, rerank "
                                f"{row.get('reranking_type')})")
            return


def compare_variants(records, tolerance):
    """Mark variants whose recall differs from the first variant's on a matching row."""
    base = records[0]
    if base["outcome"] not in ("pass", "low-recall"):
        return
    base_recall = {row_key(r): recall_of(r) for r in base["rows"]}
    for record in records[1:]:
        if record["outcome"] not in ("pass", "low-recall"):
            continue
        for row in record["rows"]:
            expected = base_recall.get(row_key(row))
            actual = recall_of(row)
            if expected is not None and actual is not None and abs(expected - actual) > tolerance:
                record["outcome"] = "mismatch"
                record["detail"] = (f"recall {actual:.3f} vs {expected:.3f} on {base['variant']} at topK "
                                    f"{row.get('topK')} overquery {row.get('overquery')}")
                break


def run_case(case_dir, case, config, variants, settings, config_tree):
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "index.yml").write_text(to_yaml(config) + "\n")
    (case_dir / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    records = []
    for variant in variants:
        record = run_variant(case_dir, variant, settings, config_tree)
        check_recall(record, settings, case["describe"])
        records.append(record)
        if record["outcome"] in ("rejected",):
            break  # the config itself is at fault; other variants would reject it too
    compare_variants(records, settings["tolerance"])
    return records


def case_line(case, record):
    return (f"{case['case']}  {record['variant']:<14} {record['outcome']:<10} {record['seconds']:>7.1f}s  "
            f"{case['describe']['dataset']} {case['describe']['index_type']} build={case['describe']['build']} "
            f"search={case['describe']['search']} rerank={case['describe']['reranking']}"
            + (f"  -- {record['detail']}" if record["detail"] else ""))


def append_record(output, case, records):
    with open(output / "cases.jsonl", "a") as f:
        for record in records:
            f.write(json.dumps({**case, **{k: v for k, v in record.items() if k != "rows"}}) + "\n")


def settings_from(args, jar, ref):
    return {
        "jar": jar, "ref": ref, "java_home": args.java_home, "heap": args.heap, "timeout": args.timeout,
        "assertions": not args.no_assertions, "jvm_args": args.jvm_arg or [], "keep": args.keep_artifacts,
        "data_dir": args.data.resolve(), "floor": args.recall_floor, "floor_unreranked": args.recall_floor_unreranked,
        "floor_bq": args.recall_floor_bq,
        "tolerance": args.compare_tolerance, "onDiskIndexVersion": args.on_disk_version,
    }


def command_run(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    datasets = args.datasets or DEFAULT_DATASETS
    unknown = [d for d in datasets if d not in DATASETS]
    if unknown:
        sys.exit(f"Unknown datasets {unknown}; known: {sorted(DATASETS)}")
    jar = args.jar.resolve() if args.jar else build_jar(args.java_home)
    ref = source_ref()
    settings = settings_from(args, jar, ref)
    config_tree = prepare_config_tree(output, settings["data_dir"], args.catalog or [])

    seed = args.seed if args.seed is not None else random.SystemRandom().randrange(2 ** 31)
    master = random.Random(seed)
    existing = len(list((output / "cases").glob("*"))) if (output / "cases").exists() else 0
    # One line per invocation: a later run into the same directory adds cases and its own line.
    with open(output / "runs.jsonl", "a") as f:
        f.write(json.dumps({
            "seed": seed, "first_case": f"{existing:05d}", "source_ref": ref, "jar": str(jar), "datasets": datasets,
            "variants": args.variants, "compare_rate": args.compare_rate,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "argv": sys.argv}) + "\n")
    print(f"Seed {seed}, source {ref}, variants {args.variants}, output {output}", flush=True)

    deadline = time.time() + args.hours * 3600 if args.hours else None
    counts = Counter()
    n = 0
    try:
        while (args.cases is None or n < args.cases) and (deadline is None or time.time() < deadline):
            n += run_one(master, datasets, args, output, existing + n, settings, config_tree, counts)
    except KeyboardInterrupt:
        print("\nInterrupted; the case in progress is not recorded.")
    summarize(output)
    print(f"\n{n} cases, {sum(counts.values())} runs: " + ", ".join(f"{counts[o]} {o}" for o in OUTCOMES if counts[o]))
    print(f"Summary: {output / 'summary.txt'}")
    return 0 if all(counts[o] == 0 for o in OUTCOMES if o != "pass") else 1


def run_one(master, datasets, args, output, index, settings, config_tree, counts):
    """Sample, run and record one case."""
    case_seed = master.randrange(2 ** 31)
    rng = random.Random(case_seed)
    config = sample_case(rng, datasets, args.on_disk_version)
    variants = [args.variants[0]] + ([v for v in args.variants[1:]] if rng.random() < args.compare_rate else [])
    case_id = f"{index:05d}-{case_seed}"
    case = {"case": case_id, "seed": case_seed, "describe": describe(config)}
    records = run_case(output / "cases" / case_id, case, config, variants, settings, config_tree)
    append_record(output, case, records)
    for record in records:
        counts[record["outcome"]] += 1
        print(case_line(case, record), flush=True)
    return 1


def command_replay(args):
    case_dir = args.case.resolve()
    output = case_dir.parent.parent
    if not (case_dir / "index.yml").exists():
        sys.exit(f"{case_dir} has no index.yml")
    variants = args.variants or sorted(p.name for p in case_dir.iterdir() if (p / "command.txt").exists())
    jar = args.jar.resolve() if args.jar else build_jar(args.java_home)
    settings = settings_from(args, jar, source_ref())
    config_tree = prepare_config_tree(output, settings["data_dir"], args.catalog or [])
    case_file = case_dir / "case.json"
    described = json.loads(case_file.read_text())["describe"] if case_file.exists() else {}
    replay_dir = case_dir / f"replay-{time.strftime('%Y%m%d-%H%M%S')}"
    replay_dir.mkdir()
    shutil.copy(case_dir / "index.yml", replay_dir / "index.yml")
    records = []
    for variant in variants:
        record = run_variant(replay_dir, variant, settings, config_tree)
        check_recall(record, settings, described)
        records.append(record)
    compare_variants(records, settings["tolerance"])
    for record in records:
        print(f"{record['variant']:<14} {record['outcome']:<10} {record['seconds']:>7.1f}s"
              + (f"  -- {record['detail']}" if record["detail"] else ""))
        for row in record["rows"]:
            print(f"    topK {row.get('topK')} overquery {row.get('overquery')}: recall {recall_of(row)}")
    print(f"Output: {replay_dir}")
    return 0 if all(r["outcome"] == "pass" for r in records) else 1


def summarize(output):
    """Write results.csv (one row per result row), cases.csv (one per case and variant) and summary.txt."""
    path = output / "cases.jsonl"
    if not path.exists():
        print(f"No cases in {output}")
        return
    entries = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    case_columns = ["case", "seed", "variant", "outcome", "detail", "exit", "seconds", "transients"]
    describe_columns = list(entries[0]["describe"].keys()) if entries else []
    with open(output / "cases.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(case_columns + describe_columns)
        for e in entries:
            writer.writerow([e.get(c, "") for c in case_columns] + [e["describe"].get(c, "") for c in describe_columns])

    result_rows, header = [], []
    for e in entries:
        for row in read_rows(output / "cases" / e["case"] / e["variant"]):
            merged = {"case": e["case"], "variant": e["variant"], "outcome": e["outcome"], **row}
            for key in merged:
                if key not in header:
                    header.append(key)
            result_rows.append(merged)
    with open(output / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        writer.writerows(result_rows)

    counts = Counter(e["outcome"] for e in entries)
    lines = [f"{len(entries)} runs ({len({e['case'] for e in entries})} cases): "
             + ", ".join(f"{counts[o]} {o}" for o in OUTCOMES if counts[o]), ""]
    failures = [e for e in entries if e["outcome"] != "pass"]
    if failures:
        lines.append("Runs that did not pass:")
        for e in failures:
            lines.append(f"  {e['case']}  {e['variant']:<14} {e['outcome']:<10} {e['detail']}")
        lines.append("")
        # For each config dimension, the values whose runs fail most often.
        lines.append("Failure rate by config value (values with at least one failure):")
        for column in describe_columns:
            totals, bad = Counter(), Counter()
            for e in entries:
                value = str(e["describe"].get(column, ""))
                totals[value] += 1
                bad[value] += e["outcome"] != "pass"
            hits = sorted(((bad[v] / totals[v], v) for v in totals if bad[v]), reverse=True)
            if hits:
                lines.append(f"  {column}: " + ", ".join(f"{v or '-'} {bad[v]}/{totals[v]}" for _, v in hits))
        lines.append("")
        lines.append("Same exception or message, grouped:")
        groups = defaultdict(list)
        for e in failures:
            groups[re.sub(r"\d+(\.\d+)?", "#", e["detail"])[:120]].append(e["case"])
        for detail, cases in sorted(groups.items(), key=lambda g: -len(g[1])):
            lines.append(f"  {len(cases):>4}  {detail}  (e.g. {cases[0]})")
    (output / "summary.txt").write_text("\n".join(lines) + "\n")


def default_on_disk_version():
    """The onDiskIndexVersion this checkout's default index parameters use."""
    text = (YAML_CONFIGS / "index-parameters/default.yml").read_text()
    match = re.search(r"^onDiskIndexVersion:\s*(\d+)", text, re.M)
    return int(match.group(1)) if match else 7


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--data", type=Path, default=REPO / "dataset_cache",
                       help="dataset download directory, reused between runs (default: <repo>/dataset_cache)")
        p.add_argument("--catalog", action="append",
                       help="additional dataset catalog; ${JVECTOR_BENCH_DATA_DIR} becomes --data (repeatable)")
        p.add_argument("--jar", type=Path, help="BenchYAML jar-with-dependencies (default: build this checkout)")
        p.add_argument("--java-home", default=os.environ.get("JAVA_HOME"),
                       help="JDK to build and run with (default: $JAVA_HOME)")
        p.add_argument("--heap", default="16g", help="maximum Java heap per JVM (default 16g)")
        p.add_argument("--timeout", type=int, default=1800, help="seconds before a JVM is killed (default 1800)")
        p.add_argument("--no-assertions", action="store_true", help="run without -ea")
        p.add_argument("--jvm-arg", action="append", help="extra JVM argument (repeatable)")
        p.add_argument("--keep-artifacts", action="store_true",
                       help="keep indexes and caches of passing runs (default: only failures keep them)")
        p.add_argument("--recall-floor", type=float, default=0.5,
                       help="minimum recall for exact search, and for ASH or PQ codes of at least one "
                            "bit per dimension reranked at overquery 2 or more (default 0.5)")
        p.add_argument("--recall-floor-unreranked", type=float, default=0.2,
                       help="minimum recall for every other row; a quarter of it for codes under one "
                            "bit per dimension (default 0.2)")
        p.add_argument("--recall-floor-bq", type=float, default=0.05,
                       help="minimum recall for cases that search or build with BQ, which depends heavily on the "
                            "data (default 0.05)")
        p.add_argument("--compare-tolerance", type=float, default=0.03,
                       help="largest recall difference between variants of a case (default 0.03)")
        p.add_argument("--on-disk-version", type=int, default=default_on_disk_version(),
                       help="onDiskIndexVersion (default: the one in index-parameters/default.yml)")

    run = commands.add_parser("run", help="generate and run cases")
    common(run)
    run.add_argument("--output", type=Path, required=True, help="directory for cases and results")
    run.add_argument("--cases", type=int, help="stop after this many cases")
    run.add_argument("--hours", type=float, help="stop starting cases after this many hours")
    run.add_argument("--seed", type=int, help="master seed (default: random, recorded in runs.jsonl)")
    run.add_argument("--datasets", nargs="+", help=f"datasets to sample from (default: {' '.join(DEFAULT_DATASETS)})")
    run.add_argument("--variants", nargs="+", type=parse_variant, default=["native", "panama"],
                     help="provider[@isa] variants; the first runs every case (default: native panama)")
    run.add_argument("--compare-rate", type=float, default=0.25,
                     help="fraction of cases also run under the other variants (default 0.25)")

    replay = commands.add_parser("replay", help="rerun a saved case")
    common(replay)
    replay.add_argument("case", type=Path, help="case directory, for example <output>/cases/00012-123456")
    replay.add_argument("--variants", nargs="+", type=parse_variant,
                        help="variants to run (default: those the case ran)")

    summary = commands.add_parser("summarize", help="rebuild results.csv, cases.csv and summary.txt")
    summary.add_argument("output", type=Path)

    args = parser.parse_args()
    # SIGTERM (kill, a closed nohup session) stops the run like Ctrl-C, so the JVM is killed too.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if args.command == "run":
        if args.cases is None and args.hours is None:
            parser.error("give --cases, --hours or both")
        return command_run(args)
    if args.command == "replay":
        return command_replay(args)
    summarize(args.output.resolve())
    print((args.output / "summary.txt").read_text())
    return 0


if __name__ == "__main__":
    sys.exit(main())
