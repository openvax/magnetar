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

"""Genomics I/O hierarchy primitives, native htslib compilation, and zero-extra-pass inline QC.

Implements the engineering primitives from the unified genomics I/O specification (#97, #99, #95):

1. **Read-only shared memory mapping (:class:`MemoryMappedIndex`):**
   Uses ``MAP_SHARED`` ``mmap`` + ``madvise`` (``MADV_WILLNEED`` / ``MADV_RANDOM``)
   for static read-only indexes (``.fa``, ``.fai``, ``.mmi``, ``VXKMER01``, IMGT/HLA)
   so multi-worker processes share one physical page-cache copy.
2. **Sequential huge-file page-cache avoidance (:func:`advise_sequential_dontneed`):**
   Issues ``posix_fadvise(POSIX_FADV_DONTNEED)`` on Linux for large sequential BAM/FASTQ
   streams so Linux page-cache charging does not cause cgroup OOM spikes.
3. **Double-buffered chunked staging (:class:`DoubleBufferedChunkStager`):**
   Overlaps CPU chunk ``k+1`` staging (GCS read + reset) with GPU/consumer execution on
   chunk ``k`` while keeping at most 2 chunks resident on Local NVMe at any time.
4. **Native C99 + ``htslib`` compilation (:func:`detect_htslib_compile_flags`,
   :func:`build_native_htslib_binary`):**
   Compiles direct binary BGZF tools (``sa_stream_fix``, ``bam_reset_fastq``,
   ``bam_profile_scan``) against ``libhts`` on macOS Homebrew, Linux apt/conda, or
   prebaked GCE environments.
5. **Zero-extra-pass inline alignment QC (:class:`InlineAlignmentQC`,
   :func:`merge_inline_qc_reports`, :func:`infer_karyotype_from_sex_counts`):**
   Aggregates per-partition streaming QC JSON emitted during alignment/reset with
   karyotype verification and GDC oncoviral/decoy summaries.
"""

from __future__ import annotations

import json
import mmap
import os
import queue
import shlex
import shutil
import subprocess
import threading
import time
import types
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

INLINE_QC_SCHEMA = "magnetar.inline_qc.v1"

ONCOVIRAL_CONTIG_LABELS: tuple[str, ...] = ("EBV", "HPV", "HBV", "HCV", "MCPyV", "KSHV", "CMV")


def advise_sequential_dontneed(fd: int, offset: int = 0, length: int = 0) -> bool:
    """Advise the OS kernel that sequential stream bytes in ``fd`` can leave page cache.

    Calls ``os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)`` on Linux;
    safely returns ``False`` on platforms without ``posix_fadvise`` (e.g. macOS).
    """
    fadvise = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if not callable(fadvise) or flag is None:
        return False
    try:
        fadvise(fd, offset, length, flag)
        return True
    except OSError:
        return False


def advise_path_dontneed(path: str | Path) -> bool:
    """Best-effort ``POSIX_FADV_DONTNEED`` hint for a completed sequential file on disk."""
    p = Path(path)
    if not p.is_file():
        return False
    try:
        fd = os.open(str(p), os.O_RDONLY)
    except OSError:
        return False
    try:
        return advise_sequential_dontneed(fd, 0, 0)
    finally:
        os.close(fd)


class MemoryMappedIndex:
    """Read-only ``MAP_SHARED`` memory-mapped static index with POSIX ``madvise`` hints.

    Intended strictly for read-only shared reference indexes (``.fa``, ``.fai``, ``.mmi``,
    ``VXKMER01``, IMGT/HLA) where multiple workers benefit from sharing one physical page-cache
    copy. Never use for 50–200 GiB sequential one-pass BAM/FASTQ streams.
    """

    def __init__(self, path: str | Path, *, access_pattern: str = "random") -> None:
        if access_pattern not in ("random", "willneed", "sequential"):
            raise ValueError(f"Unsupported access_pattern {access_pattern!r}; expected random, willneed, or sequential")
        self.path = Path(path)
        self.access_pattern = access_pattern
        self._fh: Any | None = None
        self._mm: mmap.mmap | None = None
        self.size_bytes: int = 0

    def open(self) -> mmap.mmap:
        if self._mm is not None:
            return self._mm
        if not self.path.is_file():
            raise FileNotFoundError(f"Read-only index file not found: {self.path}")
        size = self.path.stat().st_size
        if size <= 0:
            raise ValueError(f"Cannot memory-map empty index file: {self.path}")
        self.size_bytes = size
        fh = self.path.open("rb")
        try:
            mm = mmap.mmap(fh.fileno(), 0, flags=mmap.MAP_SHARED, prot=mmap.PROT_READ)
        except BaseException:
            fh.close()
            raise
        madvise = getattr(mm, "madvise", None)
        if callable(madvise):
            hint_attr = {
                "random": "MADV_RANDOM",
                "willneed": "MADV_WILLNEED",
                "sequential": "MADV_SEQUENTIAL",
            }[self.access_pattern]
            hint = getattr(mmap, hint_attr, None)
            if hint is not None:
                try:
                    madvise(hint)
                except OSError:
                    pass
        self._fh = fh
        self._mm = mm
        return mm

    def close(self) -> None:
        if self._mm is not None:
            self._mm.close()
            self._mm = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> mmap.mmap:
        return self.open()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: types.TracebackType | None,
    ) -> None:
        self.close()


@dataclass(frozen=True)
class ChunkOverlapStats:
    """Measured overlap metrics for a :class:`DoubleBufferedChunkStager` execution."""

    chunks_processed: int
    total_producer_s: float
    total_consumer_s: float
    wall_s: float
    overlap_speedup: float
    peak_staged_chunks: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DoubleBufferedChunkStager:
    """Overlap CPU staging of chunk ``k+1`` with GPU/consumer execution on chunk ``k``.

    Maintains at most ``max_buffered`` (default 2) staged chunks on Local NVMe at once and
    invokes ``cleanup_chunk`` immediately after each chunk is consumed so scratch disk
    footprint stays bounded.
    """

    def __init__(self, *, max_buffered: int = 2) -> None:
        if max_buffered < 1:
            raise ValueError("max_buffered must be >= 1")
        self.max_buffered = max_buffered

    def run(
        self,
        items: Sequence[Any],
        *,
        stage_chunk: Callable[[int, Any], Any],
        consume_chunk: Callable[[int, Any], Any],
        cleanup_chunk: Callable[[int, Any], None] | None = None,
    ) -> tuple[list[Any], ChunkOverlapStats]:
        """Execute ``stage_chunk`` and ``consume_chunk`` in a double-buffered producer/consumer pipeline."""
        if not items:
            return [], ChunkOverlapStats(0, 0.0, 0.0, 0.0, 1.0, 0)
        q: queue.Queue[tuple[int, Any] | None] = queue.Queue(maxsize=self.max_buffered + 1)
        slots = threading.Semaphore(self.max_buffered)
        producer_exc: list[Exception] = []
        stop = threading.Event()
        producer_time = [0.0]
        consumer_time = [0.0]
        live_staged = [0]
        peak_staged = [0]
        lock = threading.Lock()

        def _produce() -> None:
            try:
                for idx, item in enumerate(items):
                    acquired = False
                    while not stop.is_set():
                        if slots.acquire(timeout=0.05):
                            acquired = True
                            break
                    if not acquired or stop.is_set():
                        if acquired:
                            slots.release()
                        break
                    t0 = time.monotonic()
                    try:
                        staged = stage_chunk(idx, item)
                    except Exception:
                        slots.release()
                        raise
                    producer_time[0] += time.monotonic() - t0
                    if stop.is_set():
                        if cleanup_chunk is not None:
                            cleanup_chunk(idx, staged)
                        slots.release()
                        break
                    with lock:
                        live_staged[0] += 1
                        peak_staged[0] = max(peak_staged[0], live_staged[0])
                    q.put((idx, staged))
            except Exception as exc:  # noqa: BLE001
                producer_exc.append(exc)
            finally:
                q.put(None)

        t_wall0 = time.monotonic()
        prod_thread = threading.Thread(target=_produce, daemon=True)
        prod_thread.start()
        results: list[Any] = []
        try:
            while True:
                entry = q.get()
                if entry is None:
                    break
                idx, staged = entry
                try:
                    t0 = time.monotonic()
                    res = consume_chunk(idx, staged)
                    consumer_time[0] += time.monotonic() - t0
                    results.append(res)
                finally:
                    if isinstance(staged, (str, Path)):
                        advise_path_dontneed(staged)
                    if cleanup_chunk is not None:
                        cleanup_chunk(idx, staged)
                    with lock:
                        live_staged[0] = max(0, live_staged[0] - 1)
                    slots.release()
        except BaseException:
            stop.set()
            while True:
                try:
                    leftover = q.get_nowait()
                except queue.Empty:
                    break
                if leftover is None:
                    break
                l_idx, l_staged = leftover
                if cleanup_chunk is not None:
                    cleanup_chunk(l_idx, l_staged)
                with lock:
                    live_staged[0] = max(0, live_staged[0] - 1)
                slots.release()
            raise
        finally:
            prod_thread.join()

        if producer_exc:
            raise producer_exc[0]

        wall_s = max(time.monotonic() - t_wall0, 1e-9)
        serial_s = producer_time[0] + consumer_time[0]
        stats = ChunkOverlapStats(
            chunks_processed=len(results),
            total_producer_s=round(producer_time[0], 6),
            total_consumer_s=round(consumer_time[0], 6),
            wall_s=round(wall_s, 6),
            overlap_speedup=round(serial_s / wall_s, 3),
            peak_staged_chunks=peak_staged[0],
        )
        return results, stats


# ---------------------------------------------------------------------------
# Native C99 + htslib toolchain detection & builder
# ---------------------------------------------------------------------------


def detect_htslib_compile_flags(extra_prefixes: Sequence[str | Path] = ()) -> tuple[list[str], list[str]] | None:
    """Locate C compiler include/link flags for ``htslib`` (``pkg-config``, conda/prebake, Homebrew, system).

    Returns ``(cflags, ldflags)`` when ``htslib/sam.h`` and ``libhts`` are present, else ``None``.
    """
    # 1. Explicit prefixes (e.g. /opt/magnetar-tools/tools, CONDA_PREFIX)
    candidate_prefixes: list[Path] = [Path(p) for p in extra_prefixes if p]
    for env_var in ("MAGNETAR_TOOLS_DIR", "CONDA_PREFIX"):
        val = os.environ.get(env_var)
        if val:
            p = Path(val)
            candidate_prefixes.append(p / "tools" if (p / "tools" / "include").is_dir() else p)
    samtools_path = shutil.which("samtools")
    if samtools_path:
        candidate_prefixes.append(Path(samtools_path).resolve().parent.parent)
    candidate_prefixes.extend([Path("/opt/magnetar-tools/tools"), Path("/opt/homebrew"), Path("/usr/local"), Path("/usr")])

    seen: set[Path] = set()
    for prefix in candidate_prefixes:
        if prefix in seen:
            continue
        seen.add(prefix)
        inc_dir = prefix / "include"
        lib_dir = prefix / "lib"
        if (inc_dir / "htslib" / "sam.h").is_file() and any(
            (lib_dir / name).exists() for name in ("libhts.so", "libhts.dylib", "libhts.a")
        ):
            cflags = [f"-I{inc_dir}"]
            ldflags = [f"-L{lib_dir}", f"-Wl,-rpath,{lib_dir}", "-lhts"]
            return cflags, ldflags

    # 2. pkg-config fallback (covers Homebrew Cellar kegs & Debian/Ubuntu multiarch)
    if shutil.which("pkg-config"):
        try:
            cf = subprocess.check_output(["pkg-config", "--cflags", "htslib"], text=True, stderr=subprocess.DEVNULL).strip()
            lf = subprocess.check_output(["pkg-config", "--libs", "htslib"], text=True, stderr=subprocess.DEVNULL).strip()
            if lf:
                cflags = shlex.split(cf)
                ldflags = shlex.split(lf)
                for tok in list(ldflags):
                    if tok.startswith("-L") and len(tok) > 2:
                        ldflags.append(f"-Wl,-rpath,{tok[2:]}")
                return cflags, ldflags
        except (OSError, subprocess.SubprocessError):
            pass
    return None


def build_native_htslib_binary(
    source_c: str | Path,
    output_bin: str | Path,
    *,
    define_use_htslib: bool = True,
    allow_pure_c_fallback: bool = False,
    extra_prefixes: Sequence[str | Path] = (),
) -> tuple[Path, str]:
    """Compile a C99 native genomics tool, linking ``libhts`` when available.

    Returns ``(binary_path, mode)`` where ``mode`` is ``"htslib"`` or ``"sam-text"``.
    """
    src = Path(source_c).resolve()
    out = Path(output_bin).resolve()
    if not src.is_file():
        raise FileNotFoundError(f"C source not found: {src}")
    compiler = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("No C compiler (gcc/cc/clang) found in PATH")

    out.parent.mkdir(parents=True, exist_ok=True)
    flags = detect_htslib_compile_flags(extra_prefixes=extra_prefixes)
    if flags is not None:
        cflags, ldflags = flags
        cmd = [compiler, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror"]
        if define_use_htslib:
            cmd.append("-DUSE_HTSLIB")
        cmd.extend(cflags)
        cmd.extend([str(src), "-o", str(out)])
        cmd.extend(ldflags)
        cmd.append("-lm")
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and out.is_file():
            out.chmod(0o755)
            return out, "htslib"
        if not allow_pure_c_fallback:
            raise RuntimeError(f"Failed compiling {src.name} with htslib: {proc.stderr.strip()}")

    if not allow_pure_c_fallback:
        raise RuntimeError(f"htslib headers/library required to compile {src.name} but not found")

    cmd = [compiler, "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(out), "-lm"]
    subprocess.run(cmd, check=True)
    out.chmod(0o755)
    return out, "sam-text"


# ---------------------------------------------------------------------------
# Zero-extra-pass Inline Alignment QC model & merger (#95 §1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InlineAlignmentQC:
    """Zero-extra-pass alignment/read QC summary emitted inline during align or reset."""

    tool: str
    io_mode: str
    records: int
    primary_reads: int
    mapped_reads: int = 0
    unmapped_reads: int = 0
    secondary_reads: int = 0
    supplementary_reads: int = 0
    duplicate_reads: int = 0
    total_bases: int = 0
    gc_bases: int = 0
    gc_fraction: float = 0.0
    mean_read_length: float = 0.0
    read_length_n50: int = 0
    mean_base_qual: float = 0.0
    mod_metadata_reads: int = 0
    mod_any_reads: int = 0
    mod_any_rate: float = 0.0
    mod_5mc_reads: int = 0
    mod_5mc_rate: float = 0.0
    chrx_reads: int = 0
    chry_reads: int = 0
    already_unaligned_reads: int = 0
    unmapped_reverse_reads: int = 0
    reset_forward_reads: int = 0
    reset_reverse_reads: int = 0
    viral_decoy_hits: dict[str, int] = field(default_factory=dict)

    @property
    def mapped_rate(self) -> float:
        return round(self.mapped_reads / self.primary_reads, 6) if self.primary_reads else 0.0

    @property
    def duplicate_rate(self) -> float:
        return round(self.duplicate_reads / self.primary_reads, 6) if self.primary_reads else 0.0

    @property
    def supplementary_rate(self) -> float:
        return round(self.supplementary_reads / self.primary_reads, 6) if self.primary_reads else 0.0

    @property
    def inferred_karyotype(self) -> str:
        return infer_karyotype_from_sex_counts(self.chrx_reads, self.chry_reads)

    @property
    def detected_oncoviruses(self) -> dict[str, int]:
        return summarize_viral_decoy_hits(self.viral_decoy_hits)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": INLINE_QC_SCHEMA,
            "tool": self.tool,
            "io_mode": self.io_mode,
            "records": self.records,
            "primary_reads": self.primary_reads,
            "mapped_reads": self.mapped_reads,
            "unmapped_reads": self.unmapped_reads,
            "mapped_rate": self.mapped_rate,
            "secondary_reads": self.secondary_reads,
            "supplementary_reads": self.supplementary_reads,
            "supplementary_rate": self.supplementary_rate,
            "duplicate_reads": self.duplicate_reads,
            "duplicate_rate": self.duplicate_rate,
            "total_bases": self.total_bases,
            "gc_bases": self.gc_bases,
            "gc_fraction": round(self.gc_fraction, 6),
            "mean_read_length": round(self.mean_read_length, 2),
            "read_length_n50": self.read_length_n50,
            "mean_base_qual": round(self.mean_base_qual, 3),
            "mod_metadata_reads": self.mod_metadata_reads,
            "mod_any_reads": self.mod_any_reads,
            "mod_any_rate": round(self.mod_any_rate, 6),
            "mod_5mc_reads": self.mod_5mc_reads,
            "mod_5mc_rate": round(self.mod_5mc_rate, 6),
            "chrX_reads": self.chrx_reads,
            "chrY_reads": self.chry_reads,
            "inferred_karyotype": self.inferred_karyotype,
            "already_unaligned_reads": self.already_unaligned_reads,
            "unmapped_reverse_reads": self.unmapped_reverse_reads,
            "reset_forward_reads": self.reset_forward_reads,
            "reset_reverse_reads": self.reset_reverse_reads,
            "viral_decoy_hits": dict(self.viral_decoy_hits),
            "detected_oncoviruses": self.detected_oncoviruses,
        }


def infer_karyotype_from_sex_counts(
    chrx_reads: int,
    chry_reads: int,
    *,
    min_sex_reads: int = 100,
    xy_ratio_threshold: float = 0.05,
) -> str:
    """Infer chromosomal sex (``XX`` / ``XY`` / ``undetermined``) from chrX/chrY read ratio."""
    total = chrx_reads + chry_reads
    if total < min_sex_reads or chrx_reads <= 0:
        return "undetermined"
    y_to_x = chry_reads / float(chrx_reads)
    return "XY" if y_to_x >= xy_ratio_threshold else "XX"


def summarize_viral_decoy_hits(
    viral_decoy_hits: Mapping[str, int],
    *,
    min_reads: int = 5,
) -> dict[str, int]:
    """Filter raw contig hit counts to clinically relevant oncoviral signals >= ``min_reads``."""
    return {
        name: int(cnt)
        for name, cnt in sorted(viral_decoy_hits.items())
        if name in ONCOVIRAL_CONTIG_LABELS and int(cnt) >= min_reads
    }


def parse_inline_qc_json(source: str | Path | Mapping[str, Any]) -> InlineAlignmentQC:
    """Load an :class:`InlineAlignmentQC` from a JSON file path or dict."""
    doc = json.loads(Path(source).read_text(encoding="utf-8")) if isinstance(source, (str, Path)) else dict(source)
    return InlineAlignmentQC(
        tool=str(doc.get("tool") or "unknown"),
        io_mode=str(doc.get("io_mode") or "unknown"),
        records=int(doc.get("records") or 0),
        primary_reads=int(doc.get("primary_reads") or doc.get("emitted_reads") or 0),
        mapped_reads=int(doc.get("mapped_reads") or 0),
        unmapped_reads=int(doc.get("unmapped_reads") or 0),
        secondary_reads=int(doc.get("secondary_reads") or doc.get("skipped_secondary") or 0),
        supplementary_reads=int(doc.get("supplementary_reads") or doc.get("skipped_supplementary") or 0),
        duplicate_reads=int(doc.get("duplicate_reads") or 0),
        total_bases=int(doc.get("total_bases") or 0),
        gc_bases=int(doc.get("gc_bases") or 0),
        gc_fraction=float(doc.get("gc_fraction") or 0.0),
        mean_read_length=float(doc.get("mean_read_length") or 0.0),
        read_length_n50=int(doc.get("read_length_n50") or 0),
        mean_base_qual=float(doc.get("mean_base_qual") or 0.0),
        mod_metadata_reads=int(doc.get("mod_metadata_reads") or 0),
        mod_any_reads=int(doc.get("mod_any_reads") or 0),
        mod_any_rate=float(doc.get("mod_any_rate") or 0.0),
        mod_5mc_reads=int(doc.get("mod_5mc_reads") or 0),
        mod_5mc_rate=float(doc.get("mod_5mc_rate") or 0.0),
        chrx_reads=int(doc.get("chrX_reads") or 0),
        chry_reads=int(doc.get("chrY_reads") or 0),
        already_unaligned_reads=int(doc.get("already_unaligned_reads") or 0),
        unmapped_reverse_reads=int(doc.get("unmapped_reverse_reads") or 0),
        reset_forward_reads=int(doc.get("reset_forward_reads") or 0),
        reset_reverse_reads=int(doc.get("reset_reverse_reads") or 0),
        viral_decoy_hits={str(k): int(v) for k, v in (doc.get("viral_decoy_hits") or {}).items()},
    )


def merge_inline_qc_reports(reports: Iterable[InlineAlignmentQC]) -> InlineAlignmentQC:
    """Merge per-partition :class:`InlineAlignmentQC` records into one whole-sample summary."""
    items = list(reports)
    if not items:
        return InlineAlignmentQC(tool="merged", io_mode="unknown", records=0, primary_reads=0)
    if len(items) == 1:
        return items[0]
    records = sum(r.records for r in items)
    primary = sum(r.primary_reads for r in items)
    mapped = sum(r.mapped_reads for r in items)
    unmapped = sum(r.unmapped_reads for r in items)
    secondary = sum(r.secondary_reads for r in items)
    supplementary = sum(r.supplementary_reads for r in items)
    dups = sum(r.duplicate_reads for r in items)
    total_bases = sum(r.total_bases for r in items)
    gc_bases = sum(r.gc_bases for r in items)
    mod_meta_reads = sum(r.mod_metadata_reads for r in items)
    mod_any_reads = sum(r.mod_any_reads for r in items)
    mod_reads = sum(r.mod_5mc_reads for r in items)
    chrx = sum(r.chrx_reads for r in items)
    chry = sum(r.chry_reads for r in items)
    already_unaligned = sum(r.already_unaligned_reads for r in items)
    unmapped_rev = sum(r.unmapped_reverse_reads for r in items)
    reset_fwd = sum(r.reset_forward_reads for r in items)
    reset_rev = sum(r.reset_reverse_reads for r in items)
    # Weighted mean base quality & weighted median-approx N50 across partitions
    q_weight = sum(r.mean_base_qual * r.total_bases for r in items)
    mean_q = q_weight / total_bases if total_bases > 0 else 0.0
    n50_weight = sum(r.read_length_n50 * r.total_bases for r in items)
    approx_n50 = round(n50_weight / total_bases) if total_bases > 0 else 0
    viral: dict[str, int] = {}
    for r in items:
        for k, v in r.viral_decoy_hits.items():
            viral[k] = viral.get(k, 0) + v
    return InlineAlignmentQC(
        tool=items[0].tool,
        io_mode=items[0].io_mode,
        records=records,
        primary_reads=primary,
        mapped_reads=mapped,
        unmapped_reads=unmapped,
        secondary_reads=secondary,
        supplementary_reads=supplementary,
        duplicate_reads=dups,
        total_bases=total_bases,
        gc_bases=gc_bases,
        gc_fraction=(gc_bases / total_bases) if total_bases > 0 else 0.0,
        mean_read_length=(total_bases / primary) if primary > 0 else 0.0,
        read_length_n50=approx_n50,
        mean_base_qual=mean_q,
        mod_metadata_reads=mod_meta_reads,
        mod_any_reads=mod_any_reads,
        mod_any_rate=(mod_any_reads / primary) if primary > 0 else 0.0,
        mod_5mc_reads=mod_reads,
        mod_5mc_rate=(mod_reads / primary) if primary > 0 else 0.0,
        chrx_reads=chrx,
        chry_reads=chry,
        already_unaligned_reads=already_unaligned,
        unmapped_reverse_reads=unmapped_rev,
        reset_forward_reads=reset_fwd,
        reset_reverse_reads=reset_rev,
        viral_decoy_hits=viral,
    )
