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

"""Comprehensive tests for safe version-pinned streaming, padded genomic sharding,
boundary reconciliation, modality guards, commit barriers, staged fallback,
heterogeneous worker transfer comparisons, and the offline smoke harness (issue #44)."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from magnetar import (
    BGZF_EOF_BLOCK,
    COMMIT_BARRIER_SCHEMA,
    KNOWN_BACKENDS,
    SMOKE_REPORT_SCHEMA,
    TRANSFER_COMPARISON_SCHEMA,
    BoundedRangedPrefetcher,
    CommitBarrier,
    Crc32cHasher,
    GenomicShardSpec,
    RangeReadResult,
    ShardCommitBarrier,
    ShardCommitError,
    ShardingParityError,
    ShardingParityProof,
    ShardVcfRecord,
    ShardVerificationError,
    StreamCancelledError,
    StreamIntegrityError,
    StreamTruncationError,
    VersionDriftError,
    WorkloadTransferProfile,
    assert_sharding_parity_allowed,
    build_padded_shards,
    compare_transfer_strategies,
    crc32c_b64,
    fetch_with_staged_fallback,
    plan_concurrent_reset_and_index,
    reconcile_shard_vcf_files,
    reconcile_shard_vcf_records,
    resolve_staged_fallback_policy,
    run_smoke_validation,
    validate_random_access_input,
)
from magnetar.cli import main as cli_main


def test_crc32c_pure_python_matches_gcs_standard_vector():
    # RFC 3720 / iSCSI / GCS standard Castagnoli test vector: b"123456789" -> 0xe3069283 -> "4waSgw=="
    pure = Crc32cHasher(b"123456789", force_pure_python=True)
    assert pure.hexdigest() == "e3069283"
    assert pure.b64digest() == "4waSgw=="
    assert crc32c_b64(b"123456789") == "4waSgw=="

    # Incremental updates match single-shot hashing
    inc = Crc32cHasher(force_pure_python=True)
    inc.update(b"1234")
    inc.update(b"56789")
    assert inc.b64digest() == "4waSgw=="

    # Also verify cross-consistency with default (potentially native google_crc32c) hasher
    payload = b"COLO829-ranged-prefetch-integrity-payload" * 512
    assert Crc32cHasher(payload, force_pure_python=True).b64digest() == crc32c_b64(payload)


def test_ranged_prefetch_slow_consumer_bounded_backpressure(tmp_path):
    chunk_size = 1024
    num_chunks = 14
    payload = bytes((i * 31) % 256 for i in range(chunk_size * num_chunks))
    expected_sha = hashlib.sha256(payload).hexdigest()
    expected_crc = crc32c_b64(payload)

    lock = threading.Lock()
    fetched_indices: list[int] = []
    consumed_index = -1
    max_lead_observed = 0

    def read_range(offset: int, length: int) -> RangeReadResult:
        nonlocal max_lead_observed
        idx = offset // chunk_size
        with lock:
            fetched_indices.append(idx)
            lead = idx - consumed_index
            max_lead_observed = max(max_lead_observed, lead)
        return RangeReadResult(payload[offset : offset + length], version="gen-101")

    prefetcher = BoundedRangedPrefetcher(
        read_range,
        len(payload),
        version="gen-101",
        uri="gs://bucket/slow.bam",
        chunk_size=chunk_size,
        max_in_flight=2,
        expected_sha256=expected_sha,
        expected_crc32c=expected_crc,
    )

    out = bytearray()
    for idx, chunk in enumerate(prefetcher.iter_chunks()):
        # Deliberately slow consumer: background prefetcher must NEVER run past max_in_flight!
        time.sleep(0.015)
        out.extend(chunk)
        with lock:
            consumed_index = idx

    assert bytes(out) == payload
    assert prefetcher.stats.verified is True
    assert prefetcher.stats.peak_in_flight_chunks <= 2
    assert prefetcher.stats.peak_buffered_bytes <= 2 * chunk_size
    # At most 2 chunks ahead of the last completed chunk at any instant
    assert max_lead_observed <= 2
    assert len(fetched_indices) == num_chunks


def test_ranged_prefetch_truncation_and_checksum_fail_closed(tmp_path):
    payload = b"ACTG" * 4096
    good_sha = hashlib.sha256(payload).hexdigest()
    good_crc = crc32c_b64(payload)

    # 1. Truncated range fails closed and never creates destination file
    trunc_file = tmp_path / "trunc.bin"
    committed = []
    trunc_pf = BoundedRangedPrefetcher(
        lambda off, ln: payload[off : off + (ln - 5 if off > 0 else ln)],
        len(payload),
        version="v1",
        chunk_size=4096,
        max_in_flight=2,
    )
    with pytest.raises(StreamTruncationError, match="Range length mismatch"):
        trunc_pf.stream_to_file(trunc_file)
    assert not trunc_file.exists()
    assert trunc_pf.stats.verified is False
    assert trunc_pf.stats.committed is False

    # 2. Oversized range fails closed
    over_pf = BoundedRangedPrefetcher(
        lambda off, ln: payload[off : off + ln] + b"X",
        len(payload),
        version="v1",
        chunk_size=4096,
        max_in_flight=2,
    )
    with pytest.raises(StreamTruncationError):
        over_pf.stream_to(io.BytesIO(), on_commit=lambda s: committed.append(s))
    assert not committed

    # 3. Whole-object SHA-256 mismatch fails closed before commit
    bad_sha_file = tmp_path / "bad_sha.bin"
    bad_sha_pf = BoundedRangedPrefetcher(
        lambda off, ln: payload[off : off + ln],
        len(payload),
        version="v1",
        chunk_size=4096,
        expected_sha256="0" * 64,
    )
    with pytest.raises(StreamIntegrityError, match="SHA-256 mismatch"):
        bad_sha_pf.stream_to_file(bad_sha_file)
    assert not bad_sha_file.exists()
    assert bad_sha_pf.stats.committed is False

    # 4. Whole-object CRC32C mismatch fails closed before commit
    bad_crc_file = tmp_path / "bad_crc.bin"
    bad_crc_pf = BoundedRangedPrefetcher(
        lambda off, ln: payload[off : off + ln],
        len(payload),
        version="v1",
        chunk_size=4096,
        expected_sha256=good_sha,
        expected_crc32c="AAAAAA==",
    )
    with pytest.raises(StreamIntegrityError, match="CRC32C mismatch"):
        bad_crc_pf.stream_to_file(bad_crc_file)
    assert not bad_crc_file.exists()
    assert good_crc != "AAAAAA=="


def test_ranged_prefetch_retry_recovery_and_version_drift_rejection(tmp_path):
    payload = b"0123456789abcdef" * 1024  # 16 KiB
    expected_sha = hashlib.sha256(payload).hexdigest()
    expected_crc = crc32c_b64(payload)

    # 1. Missing version rejected when require_version=True
    with pytest.raises(ValueError, match="version/generation"):
        BoundedRangedPrefetcher(lambda o, n: payload[o : o + n], len(payload), version=None)

    # 2. Transient errors trigger exponential backoff retry and succeed cleanly
    attempts: dict[int, int] = {}
    sleeps: list[float] = []

    def flaky_reader(offset: int, length: int) -> RangeReadResult:
        attempts[offset] = attempts.get(offset, 0) + 1
        if offset == 4096 and attempts[offset] <= 2:
            raise TimeoutError(f"transient timeout attempt {attempts[offset]}")
        return RangeReadResult(payload[offset : offset + length], version="gen-55")

    out_path = tmp_path / "recovered.bin"
    pf = BoundedRangedPrefetcher(
        flaky_reader,
        len(payload),
        version="gen-55",
        chunk_size=4096,
        max_in_flight=2,
        expected_sha256=expected_sha,
        expected_crc32c=expected_crc,
        max_retries=3,
        base_backoff_s=0.1,
        sleep_fn=sleeps.append,
    )
    stats = pf.stream_to_file(out_path)
    assert stats.verified is True and stats.committed is True
    assert stats.retries == 2
    assert sleeps == [0.1, 0.2]
    assert out_path.read_bytes() == payload

    # 3. Generation/version drift mid-stream aborts immediately with ZERO retries and no commit
    drift_calls = 0
    drift_sleeps: list[float] = []

    def drifting_reader(offset: int, length: int) -> tuple[bytes, str]:
        nonlocal drift_calls
        drift_calls += 1
        ver = "gen-55" if offset == 0 else "gen-56-overwritten"
        return payload[offset : offset + length], ver

    drift_out = tmp_path / "drifted.bin"
    drift_pf = BoundedRangedPrefetcher(
        drifting_reader,
        len(payload),
        version="gen-55",
        chunk_size=4096,
        max_in_flight=2,
        max_retries=3,
        base_backoff_s=0.1,
        sleep_fn=drift_sleeps.append,
    )
    with pytest.raises(VersionDriftError, match="version drift"):
        drift_pf.stream_to_file(drift_out)
    assert not drift_out.exists()
    assert drift_pf.stats.retries == 0
    assert drift_sleeps == []


def test_ranged_prefetch_broken_pipe_and_cancellation_cleanup():
    payload = b"B" * (4096 * 20)
    committed = []

    # 1. Broken pipe on consumer sink cancels remaining chunks and never commits
    chunks_read = 0

    def counting_reader(offset: int, length: int) -> bytes:
        nonlocal chunks_read
        chunks_read += 1
        return payload[offset : offset + length]

    class BreakingSink(io.RawIOBase):
        def __init__(self) -> None:
            self.writes = 0

        def write(self, b: bytes) -> int:  # type: ignore[override]
            self.writes += 1
            if self.writes >= 2:
                raise BrokenPipeError("downstream consumer exited")
            return len(b)

    bp_pf = BoundedRangedPrefetcher(
        counting_reader,
        len(payload),
        version="v1",
        chunk_size=4096,
        max_in_flight=2,
    )
    sink = BreakingSink()
    with pytest.raises(BrokenPipeError):
        bp_pf.stream_to(sink, on_commit=lambda s: committed.append(s))  # type: ignore[arg-type]
    assert not committed
    assert bp_pf.stats.committed is False
    assert bp_pf.stats.verified is False
    assert bp_pf.stats.aborted_reason == "broken_pipe"
    assert sink.closed is True
    assert chunks_read < 20

    # 2. Mid-stream external cancellation wakes blocked wait cleanly and never commits
    gate = threading.Event()

    def slow_reader(offset: int, length: int) -> bytes:
        if offset > 0:
            gate.wait(timeout=2.0)
        return payload[offset : offset + length]

    cancel_pf = BoundedRangedPrefetcher(
        slow_reader,
        len(payload),
        version="v1",
        chunk_size=4096,
        max_in_flight=2,
    )

    def _trigger_cancel() -> None:
        time.sleep(0.08)
        cancel_pf.cancel("user_cancelled")
        gate.set()

    stopper = threading.Thread(target=_trigger_cancel, daemon=True)
    stopper.start()
    with pytest.raises(StreamCancelledError):
        list(cancel_pf.iter_chunks())
    stopper.join(timeout=2.0)
    assert cancel_pf.cancelled is True
    assert cancel_pf.stats.verified is False
    assert cancel_pf.stats.committed is False

    # 2b. Real OS subprocess broken pipe (child exits early without draining stdin)
    big_payload = b"Z" * (65536 * 8)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.buffer.read(16); sys.exit(0)"],
        stdin=subprocess.PIPE,
    )
    assert proc.stdin is not None
    os_bp_pf = BoundedRangedPrefetcher(
        lambda off, ln: big_payload[off : off + ln],
        len(big_payload),
        version="v1",
        chunk_size=65536,
        max_in_flight=2,
    )
    os_committed = []
    try:
        with pytest.raises((BrokenPipeError, OSError)):
            os_bp_pf.stream_to(proc.stdin, on_commit=lambda s: os_committed.append(s))
    finally:
        proc.wait(timeout=10)
    assert not os_committed
    assert os_bp_pf.stats.committed is False

    # 3. Concurrent reset + indexing safety plan
    safe_plan = plan_concurrent_reset_and_index("minimap2", has_pinned_version=True, has_checksum=True)
    assert safe_plan.concurrent_reset_safe is True
    assert safe_plan.concurrent_index_safe is True
    assert safe_plan.commit_barrier_required is True

    unsafe_no_ver = plan_concurrent_reset_and_index("minimap2", has_pinned_version=False, has_checksum=True)
    assert unsafe_no_ver.concurrent_reset_safe is False

    unsafe_random = plan_concurrent_reset_and_index("deepsomatic", has_pinned_version=True, has_checksum=True)
    assert unsafe_random.concurrent_reset_safe is False
    assert unsafe_random.concurrent_index_safe is False


def test_padded_shards_and_boundary_indel_reconciliation_exact_parity(tmp_path):
    contigs = {"chr1": 30_000, "chr2": 15_000}
    shards = build_padded_shards(contigs, num_shards=4, padding_bp=500, tool_kind="snv_indel")
    assert len(shards) == 4
    # Serialization round-trip preserves exact contract
    for s in shards:
        assert GenomicShardSpec.from_dict(s.to_dict()) == s
        assert s.padded_bases >= s.core_bases
        s.write_core_bed(tmp_path / f"{s.shard_id}.core.bed")
        s.write_padded_bed(tmp_path / f"{s.shard_id}.padded.bed")

    # Find all internal cut coordinates across shards
    cuts: list[tuple[str, int]] = []
    for s in shards:
        for chrom, start, end in s.core_regions:
            if 0 < start < contigs[chrom] and (chrom, start) not in cuts:
                cuts.append((chrom, start))
    assert len(cuts) >= 2

    # Unsharded truth variants including boundary-edge SNVs and cross-boundary indels
    truth_records: list[ShardVcfRecord] = [
        ShardVcfRecord("chr1", 500, "A", "G", qual=70.0),
        ShardVcfRecord("chr2", 1200, "C", "T", qual=80.0),
    ]
    for chrom, cut in cuts:
        truth_records.extend(
            [
                # Exact last 1-based base of left shard (0-based cut - 1)
                ShardVcfRecord(chrom, cut, "C", "A", qual=90.0),
                # Exact first 1-based base of right shard (0-based cut)
                ShardVcfRecord(chrom, cut + 1, "G", "T", qual=91.0),
                # Deletion anchored 3bp left of boundary spanning across cut into right shard
                ShardVcfRecord(chrom, cut - 3, "ACGTACGT", "A", qual=95.0),
                # Insertion anchored right at cut + 1
                ShardVcfRecord(chrom, cut + 1, "T", "TGGCCAA", qual=92.0),
            ]
        )

    # Compute unsharded ground truth baseline via 1-shard reconciliation
    single_shard = build_padded_shards(contigs, num_shards=1, padding_bp=0, tool_kind="snv_indel")
    unsharded = reconcile_shard_vcf_records(
        single_shard,
        {single_shard[0].shard_id: truth_records},
        contig_order=("chr1", "chr2"),
    )

    # Simulate padded callers across 4 shards AND 7 shards:
    # every shard emits EVERY truth variant falling inside its PADDED region, PLUS
    # an unnormalized shifted copy of boundary insertions when called from the neighbor's padding!
    for shard_count in (2, 4, 7):
        s_list = build_padded_shards(contigs, num_shards=shard_count, padding_bp=500, tool_kind="deepsomatic")
        per_shard_inputs: dict[str, list[ShardVcfRecord | str]] = {}
        for sh in s_list:
            emitted: list[ShardVcfRecord | str] = []
            for rec in truth_records:
                if sh.covers_padded_position(rec.chrom, rec.pos):
                    if len(rec.alt) > len(rec.ref) and not sh.owns_position(rec.chrom, rec.pos):
                        # Non-minimal shifted allele (extra prefix C and suffix A) emitted in neighbor's pad
                        emitted.append(
                            f"{rec.chrom}\t{rec.pos - 1}\t.\tC{rec.ref}A\tC{rec.alt}A\t{rec.qual:g}\tPASS\t."
                        )
                    else:
                        emitted.append(rec)
            per_shard_inputs[sh.shard_id] = emitted

        reconciled = reconcile_shard_vcf_records(
            s_list,
            per_shard_inputs,
            contig_order=("chr1", "chr2"),
        )
        assert reconciled.kept_records == unsharded.kept_records
        assert reconciled.records_sha256 == unsharded.records_sha256
        assert reconciled.canonical_alleles_sha256 == unsharded.canonical_alleles_sha256
        assert reconciled.duplicate_records_dropped == 0
        # 2 shards maps whole chr1 / chr2 separately (no intra-contig cuts); >=4 shards splits contigs with padding overlap
        if shard_count >= 4:
            assert reconciled.boundary_padding_dropped > 0
        assert [(r.chrom, r.pos, r.ref, r.alt) for r in reconciled.records] == [
            (r.chrom, r.pos, r.ref, r.alt) for r in unsharded.records
        ]

    # File-level reconciliation round-trip
    vcf_dir = tmp_path / "vcfs"
    vcf_dir.mkdir()
    shard_vcf_paths: dict[str, Path] = {}
    for sh in shards:
        lines = ["##fileformat=VCFv4.2", "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO"]
        for rec in truth_records:
            if sh.covers_padded_position(rec.chrom, rec.pos):
                lines.append(rec.raw_line)
        vp = vcf_dir / f"{sh.shard_id}.vcf"
        vp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        shard_vcf_paths[sh.shard_id] = vp

    out_vcf = tmp_path / "merged.reconciled.vcf"
    file_res = reconcile_shard_vcf_files(shards, shard_vcf_paths, out_vcf, contig_order=("chr1", "chr2"))
    assert file_res.records_sha256 == unsharded.records_sha256
    assert out_vcf.is_file()

    # Missing shard fails closed when require_all_shards=True
    with pytest.raises(ValueError, match="Missing shard_records"):
        reconcile_shard_vcf_records(shards, {shards[0].shard_id: []}, require_all_shards=True)

    # Variant outside all shard cores fails closed when strict_ownership=True
    with pytest.raises(ValueError, match="outside all shard core intervals"):
        reconcile_shard_vcf_records(
            shards,
            {s.shard_id: ([ShardVcfRecord("chr99", 10, "A", "T")] if i == 0 else []) for i, s in enumerate(shards)},
            strict_ownership=True,
        )

    # Cross-boundary unnormalized shift: raw POS=cut (left shard), canonical normalized POS=cut+1 (right shard)
    two_piece = build_padded_shards({"chr1": 20_000}, num_shards=2, padding_bp=200, tool_kind="snv_indel")
    cut = two_piece[1].core_regions[0][1]  # 10_000 -> left owns 1..10000, right owns 10001..20000
    # Unnormalized CAT -> CAGT at POS=10000 normalizes to A -> AG at POS=10001 (owned by right shard!)
    shifted_line = f"chr1\t{cut}\t.\tCAT\tCAGT\t99\tPASS\t."
    shifted_res = reconcile_shard_vcf_records(
        two_piece,
        {
            two_piece[0].shard_id: [shifted_line],
            two_piece[1].shard_id: [shifted_line],
        },
        contig_order=("chr1",),
    )
    assert shifted_res.kept_records == 1
    assert shifted_res.boundary_padding_dropped == 1
    assert shifted_res.records[0].pos == cut + 1
    assert (shifted_res.records[0].ref, shifted_res.records[0].alt) == ("A", "AG")
    assert shifted_res.records[0].shard_id == two_piece[1].shard_id


def test_modality_safety_guard_refuses_unverified_sv_splicing_and_phasing_sharding():
    # Allowed for SNV/indel callers
    dec = assert_sharding_parity_allowed("deepsomatic", padding_bp=500, require_padding_for_indels=True)
    assert dec["allowed"] is True and dec["modality"] == "snv_indel"

    with pytest.raises(ShardingParityError, match="padding_bp > 0"):
        assert_sharding_parity_allowed("deepsomatic", padding_bp=0, require_padding_for_indels=True)

    # Refused without parity proof for SVs, spliced RNA, cross-partition phasing, and unknown tools
    for unsafe in ("sv", "manta", "severus", "splicing", "star", "arriba", "phasing", "hiphase", "longphase", "unknown_caller"):
        with pytest.raises(ShardingParityError):
            assert_sharding_parity_allowed(unsafe)
        with pytest.raises(ShardingParityError):
            build_padded_shards({"chr1": 10_000}, num_shards=2, tool_kind=unsafe)

    # Unverified proof or non-zero discrepancy or wrong modality still refused
    bad_proofs = [
        ShardingParityProof("sv", "sv-stitcher.v1", "COLO829", exact_parity_verified=False),
        ShardingParityProof("sv", "sv-stitcher.v1", "COLO829", exact_parity_verified=True, max_boundary_discrepancy=1),
        ShardingParityProof("sv", "sv-stitcher.v1", "COLO829", exact_parity_verified=True),  # wrong modality when checked for phasing
    ]
    with pytest.raises(ShardingParityError):
        assert_sharding_parity_allowed("sv", parity_proof=bad_proofs[0])
    with pytest.raises(ShardingParityError):
        assert_sharding_parity_allowed("sv", parity_proof=bad_proofs[1])
    with pytest.raises(ShardingParityError, match="modality mismatch"):
        assert_sharding_parity_allowed("phasing", parity_proof=bad_proofs[2])

    # Verified matching parity proof unlocks sharding explicitly
    valid_sv_proof = ShardingParityProof(
        tool_kind="sv",
        stitcher_contract="magnetar.sv_mate_stitcher.v1",
        reference_benchmark="COLO829-valle-inclan",
        exact_parity_verified=True,
        max_boundary_discrepancy=0,
    )
    sv_shards = build_padded_shards({"chr1": 20_000}, num_shards=2, padding_bp=1000, tool_kind="severus", parity_proof=valid_sv_proof)
    assert len(sv_shards) == 2


def test_random_access_validation_and_shard_commit_barrier(tmp_path):
    # 1. Random-access input validation rejects FIFO, missing index, bad BAI magic, missing BGZF EOF
    fifo_p = tmp_path / "live.bam"
    os.mkfifo(fifo_p)
    with pytest.raises(ShardVerificationError, match="FIFO/pipe"):
        validate_random_access_input(fifo_p)

    unclosed_bam = tmp_path / "unclosed.bam"
    unclosed_bam.write_bytes(b"NOT_CLOSED_BGZF_PAYLOAD")
    with pytest.raises(ShardVerificationError, match="BGZF EOF"):
        validate_random_access_input(unclosed_bam, required_indexes=(), require_bgzf_eof=True)

    closed_bam = tmp_path / "closed.bam"
    closed_bam.write_bytes(b"HEADER_DATA" + BGZF_EOF_BLOCK)
    with pytest.raises(ShardVerificationError, match="missing a required index"):
        validate_random_access_input(closed_bam, required_indexes=(".bai",), require_bgzf_eof=True)

    bad_bai = tmp_path / "closed.bam.bai"
    bad_bai.write_bytes(b"JUNK")
    with pytest.raises(ShardVerificationError, match="Invalid BAI magic"):
        validate_random_access_input(closed_bam, required_indexes=(".bai",), require_bgzf_eof=True)

    bad_bai.write_bytes(b"BAI\x01\x00\x00\x00\x00")
    info = validate_random_access_input(closed_bam, required_indexes=(".bai",), require_bgzf_eof=True)
    assert info["closed_eof"] is True and info["index_path"] == str(bad_bai)

    # 2. ShardCommitBarrier keeps incomplete & corrupt shards out of publish_dir & cache_dir
    shards = build_padded_shards({"chr1": 10_000}, num_shards=3, padding_bp=100)
    assert CommitBarrier is ShardCommitBarrier

    src_dir = tmp_path / "inputs"
    src_dir.mkdir()
    staging = tmp_path / "staging"
    publish = tmp_path / "published"
    cache = tmp_path / "cache"

    barrier = ShardCommitBarrier(
        shards,
        staging_dir=staging,
        publish_dir=publish,
        cache_dir=cache,
        run_id="run-barrier-01",
        require_index=True,
        require_bgzf_eof=True,
    )

    shard_files: dict[str, tuple[Path, Path, str]] = {}
    for sh in shards:
        data_p = src_dir / f"{sh.shard_id}.bam"
        idx_p = src_dir / f"{sh.shard_id}.bam.bai"
        data_p.write_bytes(f"BAM-{sh.shard_id}".encode() + BGZF_EOF_BLOCK)
        idx_p.write_bytes(b"BAI\x01\x00\x00\x00\x00")
        shard_files[sh.shard_id] = (data_p, idx_p, hashlib.sha256(data_p.read_bytes()).hexdigest())

    # Stage only 2 of 3 shards -> commit must refuse and publish/cache remain untouched!
    for sh in shards[:2]:
        dp, ip, sha = shard_files[sh.shard_id]
        barrier.stage_shard(sh.shard_id, dp, expected_size=dp.stat().st_size, expected_sha256=sha, version="v1", index_path=ip)

    assert not publish.exists()
    assert not cache.exists()
    assert barrier.pending_shards() == (shards[2].shard_id,)
    with pytest.raises(ShardCommitError, match="missing verified shard"):
        barrier.commit()
    assert not publish.exists() and not cache.exists()

    # Corrupt 3rd shard checksum -> quarantined, publish/cache still untouched
    dp2, ip2, sha2 = shard_files[shards[2].shard_id]
    with pytest.raises(ShardVerificationError, match="SHA-256 mismatch"):
        barrier.stage_shard(shards[2].shard_id, dp2, expected_sha256="f" * 64, version="v1", index_path=ip2)
    assert shards[2].shard_id in barrier.quarantined_shards()
    assert not publish.exists() and not cache.exists()

    # Stage valid 3rd shard, then tamper with staged shard 0 before commit -> pre-commit check catches it!
    barrier.stage_shard(shards[2].shard_id, dp2, expected_size=dp2.stat().st_size, expected_sha256=sha2, version="v1", index_path=ip2)
    assert barrier.is_ready()
    tampered_staged = staging / shards[0].shard_id / f"{shards[0].shard_id}.bam"
    tampered_staged.write_bytes(b"CORRUPTED_AFTER_STAGING" + BGZF_EOF_BLOCK)
    with pytest.raises(ShardCommitError, match="modified or corrupted"):
        barrier.commit()
    assert not publish.exists() and not cache.exists()

    # Re-stage clean shard 0 and commit atomically -> all 3 shards + manifest published & cached
    dp0, ip0, sha0 = shard_files[shards[0].shard_id]
    barrier.stage_shard(shards[0].shard_id, dp0, expected_size=dp0.stat().st_size, expected_sha256=sha0, version="v1", index_path=ip0)
    res = barrier.commit()
    assert res.schema == COMMIT_BARRIER_SCHEMA
    assert res.committed is True
    assert barrier.is_committed() is True
    assert [r.shard_id for r in res.shards] == [s.shard_id for s in shards]
    manifest = json.loads(Path(res.manifest_path).read_text(encoding="utf-8"))
    assert manifest["committed"] is True and len(manifest["shards"]) == 3
    assert res.cache_entry_dir is not None and (Path(res.cache_entry_dir) / "commit_manifest.json").is_file()

    # 3. Rollback quarantines staged files and leaves a pre-existing publish_dir completely empty
    rb_publish = tmp_path / "rb_publish"
    rb_publish.mkdir()
    rb_barrier = ShardCommitBarrier(
        shards[:2],
        staging_dir=tmp_path / "rb_staging",
        publish_dir=rb_publish,
        run_id="run-rollback-01",
    )
    rb_barrier.stage_shard(shards[0].shard_id, dp0, version="v1")
    moved = rb_barrier.rollback("upstream stage cancelled")
    assert moved == (shards[0].shard_id,)
    assert shards[0].shard_id in rb_barrier.quarantined_shards()
    assert list(rb_publish.iterdir()) == []


def test_staged_fallback_all_backends_and_transfer_strategy_comparison(tmp_path):
    # 1. Every backend has a guaranteed staged materialization fallback
    for backend in (*sorted(KNOWN_BACKENDS), "custom_hpc"):
        dec_disabled = resolve_staged_fallback_policy(backend, "minimap2", stream_enabled=False)
        assert dec_disabled.selected_mode == "staged_materialization" and dec_disabled.fallback_used is True

        dec_no_ver = resolve_staged_fallback_policy(backend, "minimap2", stream_enabled=True, has_pinned_version=False)
        assert dec_no_ver.selected_mode == "staged_materialization" and dec_no_ver.fallback_used is True

        dec_rand = resolve_staged_fallback_policy(backend, "deepsomatic", stream_enabled=True)
        assert dec_rand.selected_mode == "staged_materialization" and dec_rand.fallback_used is True

        dec_stream = resolve_staged_fallback_policy(backend, "minimap2", stream_enabled=True)
        assert dec_stream.selected_mode == "ranged_prefetch" and dec_stream.fallback_used is False
        assert dec_stream.policy.fallback_mode == "staged_materialization"

    # 2. Bit-exact equivalence between ranged prefetch and staged fallback
    payload = b"FASTQ_EQUIVALENCE_PAYLOAD\n" * 1000
    sha = hashlib.sha256(payload).hexdigest()
    crc = crc32c_b64(payload)

    stream_dest = tmp_path / "via_stream.fq"
    r_stream = fetch_with_staged_fallback(
        stream_dest,
        read_range=lambda off, ln: RangeReadResult(payload[off : off + ln], version="v9"),
        staged_materialize=lambda p: p.write_bytes(payload),
        total_size=len(payload),
        version="v9",
        expected_sha256=sha,
        expected_crc32c=crc,
        backend="gcp",
        tool="minimap2",
        chunk_size=4096,
    )
    assert r_stream.mode_used == "ranged_prefetch"
    assert r_stream.fallback_triggered is False
    assert r_stream.verified is True

    fb_dest = tmp_path / "via_fallback.fq"
    r_fb = fetch_with_staged_fallback(
        fb_dest,
        read_range=lambda off, ln: (_ for _ in ()).throw(ConnectionError("range endpoint unavailable")),
        staged_materialize=lambda p: p.write_bytes(payload),
        total_size=len(payload),
        version="v9",
        expected_sha256=sha,
        expected_crc32c=crc,
        backend="slurm",
        tool="minimap2",
        chunk_size=4096,
        max_retries=0,
        sleep_fn=lambda _: None,
    )
    assert r_fb.mode_used == "staged_materialization"
    assert r_fb.fallback_triggered is True
    assert r_fb.verified is True
    assert r_fb.sha256 == r_stream.sha256 == sha
    assert fb_dest.read_bytes() == stream_dest.read_bytes() == payload

    # Staged fallback STILL fails closed if staged file is corrupt!
    bad_fb = tmp_path / "bad_fb.fq"
    with pytest.raises(StreamIntegrityError, match="Staged fallback SHA-256 mismatch"):
        fetch_with_staged_fallback(
            bad_fb,
            read_range=None,
            staged_materialize=lambda p: p.write_bytes(b"X" * len(payload)),
            total_size=len(payload),
            version="v9",
            expected_sha256=sha,
            backend="local",
            tool="deepsomatic",
        )
    assert not bad_fb.exists()

    # 3. Quantitative strategy comparison accounts for startup, duplicate bytes, spill, GPU occupancy & GPU transfer wait
    report = compare_transfer_strategies(
        WorkloadTransferProfile(
            input_bytes=113 << 30,
            intermediate_bytes=130 << 30,
            num_shards=6,
            cpu_prep_seconds=900.0,
            gpu_compute_seconds=1200.0,
            worker_startup_seconds=60.0,
            prefetch_buffer_bytes=32 << 20,
        )
    )
    assert report.schema == TRANSFER_COMPARISON_SCHEMA
    by_name = report.by_name()
    assert set(by_name) == {
        "staged_materialization",
        "ranged_prefetch_stream",
        "cpu_prep_feeding_gpu_separate",
        "overlapped_separate_workers",
        "bounded_same_host_reuse",
    }
    assert report.streaming_vs_staged_wall_saved_s > 0
    assert report.streaming_vs_staged_disk_saved_bytes == (113 << 30)
    assert by_name["ranged_prefetch_stream"].wall_clock_s < by_name["staged_materialization"].wall_clock_s
    assert by_name["cpu_prep_feeding_gpu_separate"].duplicate_transfer_bytes == (130 << 30)
    assert by_name["cpu_prep_feeding_gpu_separate"].gpu_transfer_wait_s > 0
    assert by_name["bounded_same_host_reuse"].duplicate_transfer_bytes == 0
    assert by_name["overlapped_separate_workers"].wall_clock_s < by_name["cpu_prep_feeding_gpu_separate"].wall_clock_s
    assert 0.0 < by_name["overlapped_separate_workers"].gpu_occupancy <= 1.0
    md = report.render_markdown()
    assert "GPU Transfer Wait" in md and "overlapped_separate_workers" in md


def test_offline_smoke_harness_api_and_cli(tmp_path, capsys):
    json_out = tmp_path / "smoke_summary.json"
    rep1 = run_smoke_validation(seed=42, num_shards=4, padding_bp=250, read_pairs=120, output_json=json_out)
    rep2 = run_smoke_validation(seed=42, num_shards=4, padding_bp=250, read_pairs=120)

    assert rep1.schema == SMOKE_REPORT_SCHEMA
    assert rep1.ok is True
    assert rep1.streaming_prefetch_ok is True
    assert rep1.streaming_failure_guards_ok is True
    assert rep1.boundary_parity_ok is True
    assert rep1.modality_guard_ok is True
    assert rep1.commit_barrier_ok is True
    assert rep1.staged_fallback_ok is True
    assert rep1.bytes_streamed > 0
    assert rep1.peak_rss_bytes > 0
    assert rep1.boundary_duplicates_removed > 0
    assert rep1.reconciled_variant_count == rep1.unsharded_variant_count > 0
    # Deterministic reproducibility across runs with same seed
    assert rep1.parity_sha256 == rep2.parity_sha256
    assert rep1.bytes_streamed == rep2.bytes_streamed
    assert json_out.is_file()
    saved = json.loads(json_out.read_text(encoding="utf-8"))
    assert saved["ok"] is True and saved["parity_sha256"] == rep1.parity_sha256
    assert "magnetar Offline Smoke Validation [PASS]" in rep1.render_markdown()

    # CLI subcommand `magnetar smoke-test --json`
    cli_json_out = tmp_path / "cli_smoke.json"
    rc = cli_main(["smoke-test", "--num-shards", "4", "--padding-bp", "250", "--read-pairs", "80", "--output", str(cli_json_out), "--json"])
    assert rc == 0
    cli_payload = json.loads(capsys.readouterr().out)
    assert cli_payload["schema"] == SMOKE_REPORT_SCHEMA
    assert cli_payload["ok"] is True
    assert cli_payload["boundary_parity_ok"] is True
    assert cli_payload["commit_barrier_ok"] is True
    assert cli_json_out.is_file()
