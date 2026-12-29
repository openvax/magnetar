"""Select declared files from completed runplz publications for dependent calls."""

import hashlib
import json
import os
import re
from importlib import import_module
from pathlib import Path


def _resolve_object_endpoint(uri, endpoint=None):
    """Resolve an S3/R2 endpoint URL, falling back to standard env vars for r2:// and s3:// URIs."""
    if endpoint:
        return endpoint
    low = str(uri or "").lower()
    if low.startswith("r2://"):
        for key in ("MAGNETAR_R2_ENDPOINT_URL", "R2_ENDPOINT_URL", "MAGNETAR_S3_ENDPOINT_URL", "AWS_ENDPOINT_URL"):
            val = os.environ.get(key, "").strip()
            if val:
                return val
        acct = (os.environ.get("CLOUDFLARE_ACCOUNT_ID") or os.environ.get("R2_ACCOUNT_ID") or "").strip()
        return f"https://{acct}.r2.cloudflarestorage.com" if acct else None
    if low.startswith("s3://"):
        for key in ("MAGNETAR_S3_ENDPOINT_URL", "AWS_ENDPOINT_URL"):
            val = os.environ.get(key, "").strip()
            if val:
                return val
    return None


def _expand(stage, shard, paths):
    key = stage.get("scatter_by")
    for rel in paths:
        if key and shard is not None:
            rel = rel.replace("{" + key + "}", str(shard))
        yield rel


def plan_handoff(stages, root, run_id):
    """Map explicit producer/consumer file edges to run-scoped publication roots."""
    if not root:
        return {}
    if not run_id or not re.fullmatch(r"[a-zA-Z0-9-]+", run_id):
        raise ValueError("handoff_root requires a named workflow")
    if not (Path(root).is_absolute() or re.fullmatch(r"(?:gs|s3|r2)://[A-Za-z0-9._-]+(?:/[A-Za-z0-9_./-]*)?", root)):
        raise ValueError("handoff_root must be a worker-visible absolute path, gs://, s3:// or r2:// prefix")
    if ".." in Path(root).parts:
        raise ValueError("Unsafe handoff_root")
    available = {}
    for key, stage in stages.items():
        for shard in stage.get("scatter_items") or [None]:
            for rel in _expand(stage, shard, stage["outputs"].values()):
                if rel in available:
                    raise ValueError(f"Multiple producers for {rel}")
                available[rel] = key
    plans = {}
    for child, stage in stages.items():
        for shard in stage.get("scatter_items") or [None]:
            paths = list(stage["inputs"].values())
            paths.extend(p for group in stage.get("file_lists", {}).values() for p in group)
            for rel in _expand(stage, shard, paths):
                if rel not in available:
                    continue
                parent = available[rel]
                if parent not in stage["depends_on"]:
                    raise ValueError(f"{child} consumes {rel} without a dependency on {parent}")
                prefix = root.rstrip("/") + "/runs/" + run_id + "/work/" + parent.replace("_", "-")
                plan = plans.setdefault(parent, {"prefix": prefix, "files": {}})
                names = plan["files"].setdefault(child, {})
                needed = names.setdefault(str(shard), [])
                for path in (rel, rel + ".bai", rel + ".csi", rel + ".tbi", rel + ".crai"):
                    if available.get(path) == parent and path not in needed:
                        needed.append(path)
    for rel, producer in available.items():
        if producer not in plans:
            continue
        if (
            not rel
            or Path(rel).is_absolute()
            or ".." in Path(rel).parts
            or str(Path(rel)) != rel
            or any(c in rel for c in "*?[]{}\\")
        ):
            raise ValueError("Handoff requires concrete relative output file paths")
        plans[producer].setdefault("publish", []).append(rel)
    return plans


def checkpoint_prefix(root, key):
    """Separate scratch destination for a worker's immutable early copies."""
    return root.rstrip("/") + "/" + key.replace("_", "-")


def temporary_only(stage):
    return bool(stage["outputs"]) and set(stage["outputs"].values()) <= set(stage.get("temp_outputs", ()))


class ReceiptHandoff:
    def __init__(self, plans, stages):
        self.plans = plans
        self.stages = stages
        self.artifacts = {}
        self.receipts = []

    def save(self, root, invocation):
        if invocation and re.fullmatch("[a-f0-9]{32}", invocation) and self.receipts:
            tmp = root / (".handoffs-" + invocation)
            with tmp.open("x") as stream:
                json.dump({"invocation": invocation, "publications": self.receipts}, stream)
            tmp.replace(root / "handoffs.json")

    def inputs(self, key, shard):
        selected = {}
        for parent in self.stages[key]["depends_on"]:
            files = self.plans.get(parent, {}).get("files", {})
            for rel in files.get(key, {}).get(str(shard), ()):
                selected[rel] = self.artifacts[rel]
        return selected

    def commit(self, key, shard, future):
        if key not in self.plans:
            return
        publication = import_module("runplz.storage.publication")
        path = Path(future.outputs_dir) / publication.PUBLICATION_RECEIPT_RELPATH
        receipt = publication.read_publication_receipt(path)
        dest = receipt.destination("default")
        if (
            receipt.compute_status != "succeeded"
            or not receipt.delivery_ok
            or dest.status != "published"
            or not dest.manifest_uri
        ):
            raise RuntimeError(f"No committed publication for {key}")
        plan = self.plans[key]
        prefix = plan["prefix"]
        if Path(prefix).is_absolute():
            prefix = Path(prefix).resolve().as_uri()
        if not dest.manifest_uri.startswith(prefix + "/"):
            raise ValueError("Publication belongs to another workflow or stage")
        base = dest.manifest_uri.rsplit("/", 1)[0] + "/"
        expected = set(_expand(self.stages[key], shard, self.stages[key]["outputs"].values()))
        for item in dest.files:
            if item.path not in expected:
                continue
            if (
                not item.verified
                or not re.fullmatch("sha256:[0-9a-f]{64}", item.sha256)
                or not item.uri.startswith(base)
                or ".." in Path(item.uri).parts
                or item.path in self.artifacts
            ):
                raise ValueError("Unverified or ambiguous handoff artifact")
            self.artifacts[item.path] = item.to_dict()
        if expected - self.artifacts.keys():
            raise RuntimeError(f"Publication for {key} lacks required outputs")
        if temporary_only(self.stages[key]) and getattr(dest, "retention", None) == "ephemeral":
            self.receipts.append({"stage": key, "receipt": receipt.to_dict()})


def sync_companion_index_mtimes(paths) -> list[str]:
    """Ensure genomic index mtimes are never older than their companion data files.

    Concurrent downloads (for example a 10 GiB ``rna.bam`` and its 3 MiB ``rna.bam.bai``)
    typically finish writing the small index file minutes before the alignment finishes,
    causing htslib to emit repeated ``The index file is older than the data file`` warnings.

    Parameters
    ----------
    paths : Iterable[str | Path]
        Local file paths materialized by a handoff batch.

    Returns
    -------
    list[str]
        String paths of index files whose modification times were updated.
    """
    index_suffixes = (".bai", ".csi", ".crai", ".tbi", ".fai")
    alt_companions = {".bai": ".bam", ".crai": ".cram"}
    updated: list[str] = []
    for raw in paths:
        idx_path = Path(raw)
        if not idx_path.is_file():
            continue
        suffix = idx_path.suffix.lower()
        if suffix not in index_suffixes:
            continue
        candidates = [idx_path.with_name(idx_path.name[: -len(suffix)])]
        alt_ext = alt_companions.get(suffix)
        if alt_ext is not None:
            candidates.append(idx_path.with_suffix(alt_ext))
        companion = next((c for c in candidates if c.is_file()), None)
        if companion is None:
            continue
        idx_stat = idx_path.stat()
        data_stat = companion.stat()
        if idx_stat.st_mtime_ns < data_stat.st_mtime_ns:
            os.utime(
                idx_path,
                ns=(max(idx_stat.st_atime_ns, data_stat.st_mtime_ns), data_stat.st_mtime_ns),
            )
            updated.append(str(idx_path))
    return updated


def fetch_handoff(bindings, directory, workers=1, *, metrics=None):
    """Download at the consumer. Never trust a preexisting file in the work directory."""
    storage = import_module("runplz.storage")

    import time
    from concurrent.futures import ThreadPoolExecutor

    if type(workers) is not int or workers < 1:
        raise ValueError("Invalid handoff concurrency")

    started_wall = time.time()
    started = time.monotonic()

    def fetch(rel):
        item = bindings[rel]
        path = directory / rel
        if path.resolve() != directory.resolve() / rel or Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError("Invalid handoff path")
        path.parent.mkdir(parents=True, exist_ok=True)
        ref = storage.ref(
            item["uri"], kind="file", digest=item["sha256"], version=item.get("version"), profile=item.get("profile")
        )
        transient_types: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError, OSError)
        try:
            storage_errors = import_module("runplz.storage.errors")
            transient_cls = getattr(storage_errors, "StorageTransientError", None)
            if isinstance(transient_cls, type) and issubclass(transient_cls, BaseException):
                transient_types = (transient_cls, *transient_types)
        except ImportError:
            pass
        result = None
        for attempt in range(4):
            try:
                result = ref.materialize(path, verify_digest=True)
                break
            except transient_types:
                if attempt == 3:
                    raise
                path.unlink(missing_ok=True)
                time.sleep(2**attempt)
        # Only verified_digest attests to actual bytes. A plain digest can be metadata.
        digest = getattr(result, "verified_digest", None)
        if digest is None:
            with path.open("rb") as stream:
                digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
        if (item.get("size") is not None and path.stat().st_size != item["size"]) or digest != item["sha256"]:
            raise ValueError("Incorrect handoff checksum")
        return rel, str(path), result

    if len(bindings) < 2 or workers == 1:
        results = list(map(fetch, bindings))
    else:
        # Largest transfers first. Record wall time once, including verification.
        ordered = sorted(bindings, key=lambda name: -int(bindings[name].get("size") or 0))
        with ThreadPoolExecutor(max_workers=min(workers, len(ordered))) as pool:
            results = list(pool.map(fetch, ordered))
    if results:
        sync_companion_index_mtimes([path for _, path, _ in results])
    if metrics is not None and results:
        finished_wall = time.time()
        metrics.update(
            started_at=started_wall,
            at=finished_wall,
            elapsed_s=round(time.monotonic() - started, 6),
            files=len(results),
            verified_bytes=sum(int(item.get("size") or 0) for item in bindings.values()),
            transfers=min(workers, len(results)),
        )
        # Preserve unknowns, especially local disk reads with no network counters.
        for name in ("bytes_transferred", "retries", "peak_concurrency"):
            values = [getattr(result, name, None) for _, _, result in results]
            counts = [v for v in values if type(v) is int and v >= 0]
            if len(counts) == len(results) and (name != "peak_concurrency" or max(counts) > 0):
                metrics[name] = max(counts) if name == "peak_concurrency" else sum(counts)
    return {rel: path for rel, path, _ in results}


def combine_handoff_metrics(batches: dict[str, dict]) -> dict:
    """Aggregate distinct handoff transfer batches without overwriting per-batch telemetry (#165).

    Preserves each batch independently under ``batches`` and computes an overlap-aware
    total wall duration alongside exact summed file/byte counters. Optional transport
    counters (``bytes_transferred``, ``retries``, ``peak_concurrency``) are included in
    the combined summary only when reported by every non-empty batch so missing counters
    from one batch are never conflated with another.
    """
    non_empty = {k: dict(v) for k, v in batches.items() if isinstance(v, dict) and v}
    if not non_empty:
        return {"batches": {}, "files": 0, "verified_bytes": 0, "wall_elapsed_s": 0.0, "cumulative_elapsed_s": 0.0}
    files_total = sum(int(b.get("files", 0)) for b in non_empty.values())
    verified_total = sum(int(b.get("verified_bytes", 0)) for b in non_empty.values())
    cum_elapsed = round(sum(float(b.get("elapsed_s", 0.0)) for b in non_empty.values()), 6)
    starts: list[float] = []
    ends: list[float] = []
    for b in non_empty.values():
        at_val = b.get("at")
        el_val = b.get("elapsed_s")
        st_val = b.get("started_at")
        if isinstance(st_val, (int, float)) and isinstance(at_val, (int, float)):
            starts.append(float(st_val))
            ends.append(float(at_val))
        elif isinstance(at_val, (int, float)) and isinstance(el_val, (int, float)):
            starts.append(float(at_val) - float(el_val))
            ends.append(float(at_val))
    wall_elapsed = round(max(0.0, max(ends) - min(starts)), 6) if (starts and ends) else cum_elapsed
    summary: dict = {
        "batches": non_empty,
        "files": files_total,
        "verified_bytes": verified_total,
        "wall_elapsed_s": wall_elapsed,
        "cumulative_elapsed_s": cum_elapsed,
        "elapsed_s": wall_elapsed,
        "at": max(ends) if ends else None,
        "started_at": min(starts) if starts else None,
    }
    for counter in ("bytes_transferred", "retries", "peak_concurrency"):
        vals = [b.get(counter) for b in non_empty.values()]
        if all(type(v) is int and v >= 0 for v in vals):
            int_vals = [int(v) for v in vals if v is not None]
            summary[counter] = max(int_vals) if counter == "peak_concurrency" else sum(int_vals)
    return summary


def external_files(stage):
    """Enumerate source files, keeping paired lanes and implicit indexes separate."""
    lists = stage.get("file_lists", {})
    all_values = set(stage["inputs"].values())
    for group in lists.values():
        all_values.update(group)
    for key, value in stage["inputs"].items():
        paths = lists.get(key) or (value.split(",") if key in ("rna_r1", "rna_r2") else [value])
        for uri in paths:
            if "://" not in uri:
                continue
            yield uri, uri
            low = uri.lower()
            if key in ("ref", "reference", "ref_fa") and low.endswith((".fa", ".fasta", ".fna")):
                yield uri, uri + ".fai"
            if "bam" in key and "ubam" not in key and low.endswith((".bam", ".cram")):
                yield uri, uri + (".bai" if low.endswith(".bam") else ".crai")
            if low.endswith(".vcf.gz"):
                yield uri, uri + (".csi" if (uri + ".csi") in all_values else ".tbi")


def describe_external(uri, endpoint=None):
    """Identify a readable single file without fetching the payload on the driver."""
    storage = import_module("runplz.storage")
    eff_endpoint = _resolve_object_endpoint(uri, endpoint)
    kwargs = {"endpoint_url": eff_endpoint} if uri.startswith(("s3://", "r2://")) and eff_endpoint else {}
    ref = storage.ref(uri, kind="file", **kwargs)
    info = ref.stat()
    if info.is_dir or not info.size or not (info.digest or info.version or info.etag):
        raise ValueError("A worker input needs nonempty content and a digest, version or ETag")
    return {"size": info.size, "version": info.version, "digest": info.digest, "etag": info.etag}


def fetch_external(stage, registry, directory, workers, endpoint=None):
    """Materialize only this worker's inputs and validate the pinned versions."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlsplit

    storage = import_module("runplz.storage")
    paths = {}
    for parent, uri in external_files(stage):
        target_uri = uri
        if target_uri not in registry and target_uri.lower().endswith(".vcf.gz.tbi"):
            alt_csi = target_uri[:-4] + ".csi"
            if alt_csi in registry:
                target_uri = alt_csi
        name = Path(urlsplit(target_uri).path).name
        if not name or name in (".", ".."):
            raise ValueError("Expected a single input object")
        # A sibling index must share a directory with its data file. Equally
        # named objects in different buckets must never overwrite one another.
        path = directory / hashlib.sha256(parent.encode()).hexdigest() / name
        paths[target_uri] = path

    def fetch(uri):
        identity = registry[uri]
        eff_endpoint = _resolve_object_endpoint(uri, endpoint)
        options = {"endpoint_url": eff_endpoint} if uri.startswith(("s3://", "r2://")) and eff_endpoint else {}
        ref = storage.ref(uri, kind="file", version=identity["version"], digest=identity["digest"], **options)
        dest = paths[uri]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not identity["version"] and not identity["digest"] and describe_external(uri, eff_endpoint) != identity:
            raise ValueError("Input changed after preflight")
        ref.materialize(dest, verify_digest=True)
        if dest.stat().st_size != identity["size"] or describe_external(uri, eff_endpoint) != identity:
            raise ValueError("Input changed during materialization")
        return uri, str(dest)

    with ThreadPoolExecutor(max_workers=max(1, min(len(paths), workers))) as pool:
        result = dict(pool.map(fetch, paths))
    for key in ("rna_r1", "rna_r2"):
        value = stage["inputs"].get(key, "")
        if "," in value and "://" in value:
            result[value] = ",".join(result.get(part, part) for part in value.split(","))
    return result
