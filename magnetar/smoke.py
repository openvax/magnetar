# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Offline reproducible mini-dataset smoke validation harness for ``magnetar``.

Validates streaming ranged prefetch, failure/truncation/version-drift guards,
padded shard boundary reconciliation, modality sharding guards, atomic commit
barriers, and staged fallback end-to-end with zero cloud spend and zero external
bioinformatics dependencies.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import resource
import shutil
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .sharding import (
    GenomicShardSpec,
    ShardCommitBarrier,
    ShardCommitError,
    ShardingParityError,
    ShardVerificationError,
    assert_sharding_parity_allowed,
    build_padded_shards,
    reconcile_shard_vcf_files,
)
from .streaming import (
    KNOWN_BACKENDS,
    BoundedRangedPrefetcher,
    RangeReadResult,
    StreamTruncationError,
    VersionDriftError,
    WorkloadTransferProfile,
    compare_transfer_strategies,
    crc32c_b64,
    fetch_with_staged_fallback,
    resolve_staged_fallback_policy,
)

SMOKE_REPORT_SCHEMA = "magnetar.smoke_validation.v1"

DEFAULT_MINI_CONTIGS: dict[str, int] = {
    "chr1": 40_000,
    "chr2": 20_000,
}


def _peak_rss_bytes() -> int:
    """Return process peak resident set size normalized to bytes (macOS returns bytes, Linux KiB)."""
    ru_maxrss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return ru_maxrss if sys.platform == "darwin" else ru_maxrss * 1024


def _generate_synthetic_paired_fastq_gz(
    dest_dir: Path,
    *,
    seed: int,
    read_pairs: int,
    read_length: int = 100,
) -> tuple[Path, Path]:
    """Generate deterministic paired-end gzipped FASTQ files without external tools."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    bases = "ACGT"
    qual = "I" * read_length
    r1_path = dest_dir / "mini_R1.fq.gz"
    r2_path = dest_dir / "mini_R2.fq.gz"

    r1_lines: list[str] = []
    r2_lines: list[str] = []
    for idx in range(read_pairs):
        s1 = "".join(rng.choices(bases, k=read_length))
        s2 = "".join(rng.choices(bases, k=read_length))
        r1_lines.append(f"@mini_pair_{idx:05d}/1\n{s1}\n+\n{qual}\n")
        r2_lines.append(f"@mini_pair_{idx:05d}/2\n{s2}\n+\n{qual}\n")

    # mtime=0 makes the gzip bytes 100% bit-for-bit reproducible across runs.
    with r1_path.open("wb") as raw1, gzip.GzipFile(filename="mini_R1.fq", mode="wb", fileobj=raw1, mtime=0) as gz1:
        gz1.write("".join(r1_lines).encode("ascii"))
    with r2_path.open("wb") as raw2, gzip.GzipFile(filename="mini_R2.fq", mode="wb", fileobj=raw2, mtime=0) as gz2:
        gz2.write("".join(r2_lines).encode("ascii"))
    return r1_path, r2_path


def _build_synthetic_truth_and_shard_vcfs(
    work_dir: Path,
    shards: Sequence[GenomicShardSpec],
    *,
    seed: int,
) -> tuple[Path, dict[str, Path], int]:
    """Create unsharded truth VCF + per-shard padded VCFs including boundary-spanning indels."""
    rng = random.Random(seed + 101)
    header = [
        "##fileformat=VCFv4.2",
        "##source=magnetar.smoke",
        "##contig=<ID=chr1,length=40000>",
        "##contig=<ID=chr2,length=20000>",
        '##INFO=<ID=KIND,Number=1,Type=String,Description="Synthetic smoke variant class">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]

    # Collect every internal shard cut point so we explicitly stress every boundary.
    boundary_cuts: list[tuple[str, int]] = []
    seen_cuts: set[tuple[str, int]] = set()
    for shard in shards:
        for chrom, start, end in shard.core_regions:
            contig_len = DEFAULT_MINI_CONTIGS[chrom]
            for cut in (start, end):
                if 0 < cut < contig_len and (chrom, cut) not in seen_cuts:
                    seen_cuts.add((chrom, cut))
                    boundary_cuts.append((chrom, cut))
    boundary_cuts.sort()

    # Canonical truth records: (chrom, pos_1based, ref, alt, qual, kind)
    truth_variants: list[tuple[str, int, str, str, float, str]] = []
    bases = ("A", "C", "G", "T")
    for chrom, length in DEFAULT_MINI_CONTIGS.items():
        for offset in range(1500, length - 1000, 3500):
            ref = rng.choice(bases)
            alt = rng.choice([b for b in bases if b != ref])
            truth_variants.append((chrom, offset, ref, alt, 80.0, "interior_snv"))
        # Interior deletion & insertion
        truth_variants.append((chrom, 2250, "ACGTACG", "A", 92.5, "interior_del"))
        truth_variants.append((chrom, 5250, "G", "GTTACC", 91.0, "interior_ins"))

    # Add dense boundary-straddling variants right across every shard cut!
    for chrom, cut in boundary_cuts:
        # 1. Exact last base of left shard (1-based pos == cut, 0-based == cut - 1)
        truth_variants.append((chrom, cut, "C", "T", 95.0, "boundary_left_edge_snv"))
        # 2. Exact first base of right shard (1-based pos == cut + 1, 0-based == cut)
        truth_variants.append((chrom, cut + 1, "G", "A", 96.0, "boundary_right_edge_snv"))
        # 3. Deletion anchored left of boundary spanning across cut into right shard
        truth_variants.append((chrom, max(1, cut - 4), "ACGTACGTAC", "A", 99.0, "boundary_spanning_del"))
        # 4. Insertion anchored at right-shard edge (1-based cut + 1)
        truth_variants.append((chrom, cut + 1, "T", "TGACTTG", 98.0, "boundary_right_ins"))

    # Sort truth canonically and deduplicate if any interior hit a boundary coordinate.
    dedup_truth: dict[tuple[str, int, str, str], tuple[str, int, str, str, float, str]] = {}
    for v in truth_variants:
        dedup_truth[(v[0], v[1], v[2], v[3])] = v
    contig_rank = {c: i for i, c in enumerate(DEFAULT_MINI_CONTIGS)}
    ordered_truth = sorted(dedup_truth.values(), key=lambda v: (contig_rank[v[0]], v[1], v[2], v[3]))

    truth_vcf = work_dir / "truth.unsharded.vcf"
    truth_lines = [
        *header,
        *(f"{c}\t{p}\t.\t{r}\t{a}\t{q:g}\tPASS\tKIND={k}" for c, p, r, a, q, k in ordered_truth),
    ]
    truth_vcf.write_text("\n".join(truth_lines) + "\n", encoding="utf-8")

    # Emit per-shard VCFs: each shard calls every variant inside its PADDED region,
    # including unnormalized shifted boundary representations to exercise canonical reconciliation.
    shard_vcf_dir = work_dir / "shard_vcfs"
    shard_vcf_dir.mkdir(parents=True, exist_ok=True)
    shard_paths: dict[str, Path] = {}
    for shard in shards:
        lines = list(header)
        for c, p, r, a, q, k in ordered_truth:
            if shard.covers_padded_position(c, p):
                # When a variant is called in a padded overlap zone and is a boundary_right_ins,
                # emit a non-minimal padded prefix/suffix representation to prove normalization
                # routes it to its exact canonical anchor owner!
                if k == "boundary_right_ins" and p > 1 and not shard.owns_position(c, p):
                    lines.append(f"{c}\t{p - 1}\t.\tA{r}C\tA{a}C\t{q:g}\tPASS\tKIND={k}")
                else:
                    lines.append(f"{c}\t{p}\t.\t{r}\t{a}\t{q:g}\tPASS\tKIND={k}")
        spath = shard_vcf_dir / f"{shard.shard_id}.vcf"
        spath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shard_paths[shard.shard_id] = spath

    return truth_vcf, shard_paths, len(ordered_truth)


@dataclass(frozen=True)
class SmokeValidationReport:
    """Structured benchmark and parity summary emitted by :func:`run_smoke_validation`."""

    ok: bool
    seed: int
    num_shards: int
    padding_bp: int
    wall_clock_s: float
    bytes_streamed: int
    bytes_staged_fallback: int
    total_bytes_transferred: int
    peak_rss_bytes: int
    peak_prefetch_buffer_bytes: int
    streaming_prefetch_ok: bool
    streaming_failure_guards_ok: bool
    boundary_parity_ok: bool
    modality_guard_ok: bool
    commit_barrier_ok: bool
    staged_fallback_ok: bool
    unsharded_variant_count: int
    reconciled_variant_count: int
    boundary_duplicates_removed: int
    parity_sha256: str
    transfer_comparison: dict[str, Any] = field(default_factory=dict)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    schema: str = SMOKE_REPORT_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render_markdown(self) -> str:
        verdict = "PASS" if self.ok else "FAIL"
        lines = [
            f"# magnetar Offline Smoke Validation [{verdict}]",
            "",
            f"- **Wall clock**: `{self.wall_clock_s:.4f}s` (zero cloud spend)",
            f"- **Bytes streamed**: `{self.bytes_streamed:,}` | **Staged fallback**: `{self.bytes_staged_fallback:,}` | **Total transferred**: `{self.total_bytes_transferred:,}`",
            f"- **Peak RSS**: `{self.peak_rss_bytes / (1024 * 1024):.2f} MiB` | **Peak prefetch buffer**: `{self.peak_prefetch_buffer_bytes:,}` bytes",
            f"- **Streaming prefetch**: `{'OK' if self.streaming_prefetch_ok else 'FAIL'}` (failure guards: `{'OK' if self.streaming_failure_guards_ok else 'FAIL'}`)",
            f"- **Boundary reconciliation parity**: `{'OK' if self.boundary_parity_ok else 'FAIL'}` ({self.reconciled_variant_count}/{self.unsharded_variant_count} variants, {self.boundary_duplicates_removed} boundary duplicates removed, sha256=`{self.parity_sha256[:16]}...`)",
            f"- **Modality sharding guard**: `{'OK' if self.modality_guard_ok else 'FAIL'}` (refuses unverified SV / splicing / phasing sharding)",
            f"- **Shard commit barrier**: `{'OK' if self.commit_barrier_ok else 'FAIL'}`",
            f"- **Staged fallback parity**: `{'OK' if self.staged_fallback_ok else 'FAIL'}`",
        ]
        return "\n".join(lines)


def run_smoke_validation(
    work_dir: str | Path | None = None,
    *,
    seed: int = 42,
    num_shards: int = 4,
    padding_bp: int = 250,
    read_pairs: int = 200,
    chunk_size: int = 4096,
    output_json: str | Path | None = None,
) -> SmokeValidationReport:
    """Run the offline mini-dataset smoke harness validating streaming, sharding, barriers, and fallback."""
    started = time.monotonic()
    cleanup_dir = work_dir is None
    base_dir = Path(work_dir).expanduser().resolve() if work_dir is not None else Path(tempfile.mkdtemp(prefix="magnetar_smoke_"))
    base_dir.mkdir(parents=True, exist_ok=True)

    checks: dict[str, dict[str, Any]] = {}
    try:
        # 1. Generate reproducible paired FASTQ mini-dataset
        r1_path, r2_path = _generate_synthetic_paired_fastq_gz(base_dir / "inputs", seed=seed, read_pairs=read_pairs)
        payload_bytes = r1_path.read_bytes() + r2_path.read_bytes()
        expected_sha = hashlib.sha256(payload_bytes).hexdigest()
        expected_crc = crc32c_b64(payload_bytes)
        pinned_version = f"gen-{seed}-v1"

        # 2. Version-pinned BoundedRangedPrefetcher (with injected transient error -> retry recovery)
        retry_injected = {"done": False}

        def _range_reader_with_retry(offset: int, length: int) -> RangeReadResult:
            if offset > 0 and not retry_injected["done"]:
                retry_injected["done"] = True
                raise ConnectionError("injected transient chunk reset")
            return RangeReadResult(payload_bytes[offset : offset + length], version=pinned_version)

        streamed_out = base_dir / "streamed" / "paired_concat.fq.gz"
        prefetcher = BoundedRangedPrefetcher(
            _range_reader_with_retry,
            len(payload_bytes),
            version=pinned_version,
            uri="gs://offline-smoke/mini_paired.fq.gz",
            chunk_size=chunk_size,
            max_in_flight=2,
            expected_sha256=expected_sha,
            expected_crc32c=expected_crc,
            max_retries=3,
            base_backoff_s=0.0,
            sleep_fn=lambda _: None,
        )
        p_stats = prefetcher.stream_to_file(streamed_out)
        streaming_prefetch_ok = (
            p_stats.verified
            and p_stats.committed
            and p_stats.bytes_streamed == len(payload_bytes)
            and p_stats.peak_in_flight_chunks <= 2
            and p_stats.peak_buffered_bytes <= 2 * chunk_size
            and p_stats.retries >= 1
            and streamed_out.read_bytes() == payload_bytes
        )
        checks["streaming_prefetch"] = {
            "ok": streaming_prefetch_ok,
            "bytes_streamed": p_stats.bytes_streamed,
            "retries": p_stats.retries,
            "peak_in_flight_chunks": p_stats.peak_in_flight_chunks,
            "peak_buffered_bytes": p_stats.peak_buffered_bytes,
            "sha256": p_stats.sha256,
            "crc32c_b64": p_stats.crc32c_b64,
        }

        # 2b. Verify fail-closed truncation & version-drift guards never commit partial files
        trunc_dest = base_dir / "streamed" / "never_commit_trunc.fq.gz"
        trunc_blocked = False
        try:
            BoundedRangedPrefetcher(
                lambda off, ln: payload_bytes[off : off + max(0, ln - 7)],
                len(payload_bytes),
                version=pinned_version,
                chunk_size=chunk_size,
                max_in_flight=2,
            ).stream_to_file(trunc_dest)
        except StreamTruncationError:
            trunc_blocked = not trunc_dest.exists()

        drift_dest = base_dir / "streamed" / "never_commit_drift.fq.gz"
        drift_blocked = False
        try:
            BoundedRangedPrefetcher(
                lambda off, ln: RangeReadResult(
                    payload_bytes[off : off + ln],
                    version=pinned_version if off == 0 else "gen-drifted-v2",
                ),
                len(payload_bytes),
                version=pinned_version,
                chunk_size=chunk_size,
                max_in_flight=2,
            ).stream_to_file(drift_dest)
        except VersionDriftError:
            drift_blocked = not drift_dest.exists()

        streaming_failure_guards_ok = trunc_blocked and drift_blocked
        checks["streaming_failure_guards"] = {
            "ok": streaming_failure_guards_ok,
            "truncation_blocked": trunc_blocked,
            "version_drift_blocked": drift_blocked,
        }

        # 3. Staged fallback equivalence across every backend
        fallback_dest = base_dir / "fallback" / "staged_paired.fq.gz"
        fb_res = fetch_with_staged_fallback(
            fallback_dest,
            read_range=lambda off, ln: (_ for _ in ()).throw(ConnectionError("simulated range outage")),
            staged_materialize=lambda p: p.write_bytes(payload_bytes),
            total_size=len(payload_bytes),
            version=pinned_version,
            expected_sha256=expected_sha,
            expected_crc32c=expected_crc,
            backend="gcp",
            tool="minimap2",
            chunk_size=chunk_size,
            max_in_flight=2,
            max_retries=0,
            base_backoff_s=0.0,
            sleep_fn=lambda _: None,
        )
        backend_fallbacks_ok = all(
            resolve_staged_fallback_policy(bk, "minimap2", stream_enabled=False).selected_mode == "staged_materialization"
            and resolve_staged_fallback_policy(bk, "deepsomatic", stream_enabled=True).selected_mode == "staged_materialization"
            for bk in sorted(KNOWN_BACKENDS)
        )
        staged_fallback_ok = (
            fb_res.verified
            and fb_res.fallback_triggered
            and fb_res.sha256 == expected_sha
            and fallback_dest.read_bytes() == payload_bytes
            and backend_fallbacks_ok
        )
        checks["staged_fallback"] = {
            "ok": staged_fallback_ok,
            "mode_used": fb_res.mode_used,
            "bytes_transferred": fb_res.bytes_transferred,
            "duplicate_transfer_bytes": fb_res.duplicate_transfer_bytes,
            "all_backends_covered": backend_fallbacks_ok,
        }

        # 4. Padded genomic sharding + boundary-indel reconciliation parity check
        shards = build_padded_shards(
            DEFAULT_MINI_CONTIGS,
            num_shards=num_shards,
            padding_bp=padding_bp,
            tool_kind="snv_indel",
        )
        truth_vcf, shard_vcfs, truth_count = _build_synthetic_truth_and_shard_vcfs(base_dir, shards, seed=seed)
        reconciled_vcf = base_dir / "reconciled.somatic.vcf"
        rec_res = reconcile_shard_vcf_files(
            shards,
            shard_vcfs,
            reconciled_vcf,
            contig_order=tuple(DEFAULT_MINI_CONTIGS),
        )
        truth_body = [line for line in truth_vcf.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")]
        reconciled_body = [
            line for line in reconciled_vcf.read_text(encoding="utf-8").splitlines() if line and not line.startswith("#")
        ]
        truth_sha = hashlib.sha256(("\n".join(truth_body) + "\n").encode("utf-8")).hexdigest()
        boundary_parity_ok = (
            rec_res.kept_records == truth_count
            and reconciled_body == truth_body
            and rec_res.records_sha256 == truth_sha
            and rec_res.boundary_padding_dropped > 0
        )
        checks["boundary_reconciliation"] = {
            "ok": boundary_parity_ok,
            "unsharded_count": truth_count,
            "reconciled_count": rec_res.kept_records,
            "boundary_padding_dropped": rec_res.boundary_padding_dropped,
            "duplicate_records_dropped": rec_res.duplicate_records_dropped,
            "records_sha256": rec_res.records_sha256,
            "truth_sha256": truth_sha,
        }

        # 5. Modality guard refuses unverified SV, splicing, and cross-partition phasing sharding
        refused_modalities: list[str] = []
        for unsafe_kind in ("sv", "splicing", "phasing"):
            try:
                assert_sharding_parity_allowed(unsafe_kind)
            except ShardingParityError:
                refused_modalities.append(unsafe_kind)
        modality_guard_ok = refused_modalities == ["sv", "splicing", "phasing"]
        checks["modality_guard"] = {
            "ok": modality_guard_ok,
            "refused_without_proof": refused_modalities,
        }

        # 6. Atomic ShardCommitBarrier blocks incomplete & corrupt shards, commits only when 100% verify
        barrier_root = base_dir / "barrier"
        publish_dir = barrier_root / "published"
        cache_dir = barrier_root / "cache"
        barrier = ShardCommitBarrier(
            shards,
            staging_dir=barrier_root / "staging",
            publish_dir=publish_dir,
            cache_dir=cache_dir,
            run_id=f"smoke-{seed}",
        )
        for shard in shards[:-1]:
            sp = shard_vcfs[shard.shard_id]
            barrier.stage_shard(
                shard.shard_id,
                sp,
                expected_size=sp.stat().st_size,
                expected_sha256=hashlib.sha256(sp.read_bytes()).hexdigest(),
                version=pinned_version,
            )

        partial_blocked = False
        try:
            barrier.commit()
        except ShardCommitError:
            partial_blocked = (not publish_dir.exists()) and (not cache_dir.exists())

        last_shard = shards[-1]
        last_path = shard_vcfs[last_shard.shard_id]
        corrupt_blocked = False
        try:
            barrier.stage_shard(
                last_shard.shard_id,
                last_path,
                expected_sha256="0" * 64,
                version=pinned_version,
            )
        except ShardVerificationError:
            corrupt_blocked = (
                last_shard.shard_id in barrier.quarantined_shards()
                and not publish_dir.exists()
                and not cache_dir.exists()
            )

        # Stage valid final shard and commit atomically
        barrier.stage_shard(
            last_shard.shard_id,
            last_path,
            expected_size=last_path.stat().st_size,
            expected_sha256=hashlib.sha256(last_path.read_bytes()).hexdigest(),
            version=pinned_version,
        )
        commit_res = barrier.commit()
        commit_barrier_ok = (
            partial_blocked
            and corrupt_blocked
            and commit_res.committed
            and Path(commit_res.manifest_path).is_file()
            and commit_res.cache_entry_dir is not None
            and Path(commit_res.cache_entry_dir).is_dir()
            and len(commit_res.shards) == len(shards)
        )
        checks["commit_barrier"] = {
            "ok": commit_barrier_ok,
            "partial_commit_blocked": partial_blocked,
            "corrupt_shard_quarantined": corrupt_blocked,
            "committed_shards": len(commit_res.shards),
        }

        # 7. Quantitative transfer & worker strategy comparison
        comparison = compare_transfer_strategies(
            WorkloadTransferProfile(
                input_bytes=max(len(payload_bytes), 50 << 30),
                intermediate_bytes=max(len(payload_bytes), 60 << 30),
                num_shards=num_shards,
                cpu_prep_seconds=600.0,
                gpu_compute_seconds=900.0,
                worker_startup_seconds=60.0,
                prefetch_buffer_bytes=2 * chunk_size,
            )
        )

        wall_s = round(time.monotonic() - started, 6)
        all_ok = (
            streaming_prefetch_ok
            and streaming_failure_guards_ok
            and boundary_parity_ok
            and modality_guard_ok
            and commit_barrier_ok
            and staged_fallback_ok
        )
        report = SmokeValidationReport(
            ok=all_ok,
            seed=seed,
            num_shards=len(shards),
            padding_bp=padding_bp,
            wall_clock_s=wall_s,
            bytes_streamed=p_stats.bytes_streamed,
            bytes_staged_fallback=fb_res.bytes_transferred,
            total_bytes_transferred=p_stats.bytes_streamed + fb_res.bytes_transferred,
            peak_rss_bytes=_peak_rss_bytes(),
            peak_prefetch_buffer_bytes=p_stats.peak_buffered_bytes,
            streaming_prefetch_ok=streaming_prefetch_ok,
            streaming_failure_guards_ok=streaming_failure_guards_ok,
            boundary_parity_ok=boundary_parity_ok,
            modality_guard_ok=modality_guard_ok,
            commit_barrier_ok=commit_barrier_ok,
            staged_fallback_ok=staged_fallback_ok,
            unsharded_variant_count=truth_count,
            reconciled_variant_count=rec_res.kept_records,
            boundary_duplicates_removed=rec_res.boundary_padding_dropped,
            parity_sha256=rec_res.records_sha256,
            transfer_comparison=comparison.to_dict(),
            checks=checks,
        )

        if output_json is not None:
            out_p = Path(output_json).expanduser().resolve()
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_out = out_p.with_name(f".{out_p.name}.part.{os.getpid()}")
            tmp_out.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
            os.replace(tmp_out, out_p)

        return report
    finally:
        if cleanup_dir:
            shutil.rmtree(base_dir, ignore_errors=True)
