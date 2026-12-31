"""Exact-release Isovar fan-out and ranking package pins for Magnetar cloud workers.

This is an internal transport between jobs from one invocation. Never
deserialize a user-supplied input, a cache hit or a bucket-provided digest.
"""

import gzip
import hashlib
import importlib
import json
import pickle
import resource
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

PAYLOAD = "rna-evidence.bin"
PINS = {
    "vaxrank": "3.134.0", "isovar": "2.8.1", "topiary": "6.18.0", "varcode": "14.11.0",
    "pyensembl": "2.47.0", "mhcflurry": "2.5.45", "mhctools": "4.31.0", "orfdata": "0.70.0",
}
LATEST_PINS = {
    "vaxrank": "4.5.2", "isovar": "2.41.3", "topiary": "6.73.2", "varcode": "15.21.15",
    "pyensembl": "2.48.10", "mhcflurry": "2.5.47", "mhctools": "4.55.2", "orfdata": "0.89.1",
}
WORKER_BASE_PINS = {
    "runplz": "5.31.1",
    "google-crc32c": "1.9.1",
    "parakeet": "2.3.0",
    "serializable": "2.1.3",
    "datacache": "2.1.3",
    "mhcgnomes": "3.108.0",
    "gtfparse": "3.4.12",
    "oncoref": "1.68.0",
    "hitlist": "2.226.0",
    "flyby": "0.2.14",
    "pirlygenes": "6.5.3",
}
MAX_EVIDENCE_PAYLOAD_BYTES = 8 << 30


def worker_pip_specs(ranking_pins: dict[str, str] | None = None) -> tuple[str, ...]:
    """Return the complete pinned ``pip`` specification tuple for prebaked cloud workers."""
    active_ranking = LATEST_PINS if ranking_pins is None else ranking_pins
    specs = [f"{pkg}=={ver}" for pkg, ver in WORKER_BASE_PINS.items() if pkg != "pirlygenes"]
    specs.append("pyyaml>=6.0")
    specs.extend(f"{pkg}=={ver}" for pkg, ver in active_ranking.items())
    specs.append(f"pirlygenes=={WORKER_BASE_PINS['pirlygenes']}")
    return tuple(specs)


def vaxrank_supports_parquet(vaxrank_version: str | None = None) -> bool:
    """Return True when the target ``vaxrank`` version supports native Parquet epitope datasets (v4.0+)."""
    raw = str(vaxrank_version or LATEST_PINS["vaxrank"]).strip()
    major_tok = raw.split(".", 1)[0]
    try:
        return int(major_tok) >= 4
    except ValueError:
        return False


def rank_unified_epitopes_relpath(vaxrank_version: str | None = None) -> str:
    """Return the canonical ``rank_unified`` epitope dataset relative path for ``vaxrank_version``."""
    return "vaxrank/epitopes.parquet" if vaxrank_supports_parquet(vaxrank_version) else "vaxrank/epitopes.tsv.gz"


class Extracted(Exception):
    """Stop the CPU-only invocation before prediction."""


def identity(values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def ordered_variants(collection):
    return [(v.contig, v.start, v.ref, v.alt) for v in collection] if collection is not None else []


def contract(kwargs, sources):
    versions = {name: version(name) for name in PINS}
    if versions != PINS:
        raise ValueError("Unexpected evidence producer or scoring version")
    return identity({
        "schema": 1, "versions": versions, "sources": sources,
        "variants": ordered_variants(kwargs["variants"]),
        "germline": ordered_variants(kwargs["germline_variants"]),
        "catalog": kwargs["nc_orf_catalog"], "thresholds": kwargs["filter_thresholds"],
    })


def digest(stream):
    stream.seek(0)
    return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def produce(path, key, results):
    with path.open("xb") as stream:
        stream.write((key + "\n").encode())
        with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=1) as compressed:
            pickle.dump(results, compressed, protocol=5)
        if stream.tell() > MAX_EVIDENCE_PAYLOAD_BYTES:
            raise ValueError("Evidence exceeds workspace limit")


class _ScoringGenome:
    """Varcode 14.11 archives the producer's absolute path in Genome.from_dict."""

    @staticmethod
    def from_dict(state):
        Genome = importlib.import_module("varcode.genome").Genome

        # The driver has checked reference identity and the worker has
        # materialized and verified it before opening this payload. Never
        # follow a path from a different worker, even if it still exists.
        fasta = state.get("fasta")
        if fasta is not None:
            if not isinstance(fasta, str) or Path(fasta).name != "ref.fa":
                raise ValueError("Unexpected evidence reference")
            local = Path.cwd() / "ref.fa"
            if not local.is_file() or not local.with_suffix(".fa.fai").is_file():
                raise ValueError("Missing local indexed reference")
            state = {**state, "fasta": str(local)}
        return Genome.from_dict(state)


class _EvidenceReader(pickle.Unpickler):
    """Rebind only the pinned Genome constructor in this verified stream."""

    def find_class(self, module, name):
        if (module, name) == ("varcode.genome", "Genome"):
            return _ScoringGenome
        return super().find_class(module, name)


def consume(path, key, expected):
    # expected must arrive via the CPU job's authenticated result, independently
    # of the versioned object. Hash and load the same private file descriptor.
    with path.open("rb") as stream:
        if not 0 < path.stat().st_size <= MAX_EVIDENCE_PAYLOAD_BYTES or not expected or digest(stream) != expected:
            raise ValueError("Untrusted evidence payload")
        stream.seek(0)
        if stream.readline(66) != (key + "\n").encode():
            raise ValueError("Evidence inputs or versions changed")
        with gzip.GzipFile(fileobj=stream) as compressed:
            return _EvidenceReader(compressed).load()


def cli(args, *, mode, folder, expected, sources, metrics):
    entry_point: Any = importlib.import_module("vaxrank.cli.entry_point")

    if mode not in ("extract", "score"):
        raise ValueError("Invalid evidence role")
    original = entry_point.run_isovar
    path = folder / PAYLOAD
    called = False

    def exchange(**kwargs):
        nonlocal called
        if called:
            raise RuntimeError("Unexpected second Isovar call")
        called = True
        started = time.monotonic()
        key = contract(kwargs, sources)
        if mode == "extract":
            results = original(**kwargs)
            produce(path, key, results)
        else:
            results = consume(path, key, expected)
        if ordered_variants([r.variant for r in results]) != ordered_variants(kwargs["variants"]):
            raise ValueError("Variant identity or order changed during RNA reconstruction")
        metrics.write_text(json.dumps({
            "action": mode, "key": key, "count": len(results), "bytes": path.stat().st_size,
            "elapsed_s": time.monotonic() - started,
            "maxrss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // (1024 if sys.platform == "darwin" else 1),
        }))
        if mode == "extract":
            raise Extracted
        return results

    # The pinned native entry point resolves this symbol once per process.
    # Preserve its variant loading, all negative evidence and report writers.
    entry_point.run_isovar = exchange
    try:
        entry_point.main(args)
        if not called or mode == "extract":
            raise RuntimeError("Vaxrank did not reach the expected Isovar boundary")
    except Extracted:
        if mode != "extract":
            raise
    finally:
        entry_point.run_isovar = original


if __name__ == "__main__":
    mode, folder, expected, sources, metrics, *args = sys.argv[1:]
    cli(args, mode=mode, folder=Path(folder), expected=expected, sources=sources, metrics=Path(metrics))
