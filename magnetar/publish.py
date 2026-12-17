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

"""Streaming final-artifact publisher and live hardware/log watchdog for ``magnetar``.

Design goals:
- **Zero bucket bloat**: never upload scratch BAM/CRAM/FASTQ/TFRecord/index rat's
  nests (e.g. raw Cell Ranger or alignment intermediates); continuously stream only
  curated final deliverables, QC/sleuth summaries, Isovar/Topiary/Vaxrank outputs,
  and regularly snapshotted logs & telemetry to ``gs://``, ``s3://``, ``r2://``, or
  a local destination directory.
- **Overlapped output streaming**: runs incrementally as stages complete (and on a
  background cadence) so partial results and live logs appear in the output bucket
  immediately without stalling downstream compute.
- **Early bail-out watchdog**: continuously monitors RAM, scratch disk, ``/dev/shm``,
  and GPU utilization/VRAM/temperature via ``nvidia-smi``, logging structured JSONL
  telemetry and firing a clean bail-out trigger before kernel OOM or disk exhaustion.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .io import resolve_s3_endpoint_url

TELEMETRY_SCHEMA = "magnetar.hardware_telemetry.v1"

# Scratch directories and heavy binary intermediates that MUST NEVER pollute output buckets.
DEFAULT_DENY_DIRS: frozenset[str] = frozenset(
    {
        "_work",
        "work",
        "tmp",
        "temp",
        "scratch",
        "staging",
        "cache",
        "__pycache__",
        "sc_rna_counter_cs",
        "sc_vdj_assembler_cs",
        "make_examples",
        "tfrecords",
        "call_variants",
        "ref_cache",
    }
)

DEFAULT_DENY_SUFFIXES: tuple[str, ...] = (
    ".bam",
    ".bam.bai",
    ".bai",
    ".cram",
    ".cram.crai",
    ".crai",
    ".sam",
    ".fastq",
    ".fastq.gz",
    ".fq",
    ".fq.gz",
    ".ubam",
    ".mmi",
    ".idx",
    ".bwt",
    ".pac",
    ".sa",
    ".amb",
    ".ann",
    ".0123",
    ".bwt.2bit.64",
    ".tfrecord",
    ".tfrecord.gz",
    ".part",
    ".tmp",
)

# Curated final deliverables, reports, tables, logs, and telemetry.
DEFAULT_ALLOW_SUFFIXES: tuple[str, ...] = (
    ".vcf",
    ".vcf.gz",
    ".vcf.gz.tbi",
    ".vcf.gz.csi",
    ".tsv",
    ".tsv.gz",
    ".csv",
    ".csv.gz",
    ".json",
    ".json.gz",
    ".jsonl",
    ".yaml",
    ".yml",
    ".md",
    ".txt",
    ".log",
    ".html",
    ".pdf",
    ".fasta",
    ".fa",
    ".bed",
    ".bed.gz",
    ".quant",
    ".sf",
    ".xlsx",
)


@dataclass(frozen=True)
class ArtifactPolicy:
    """Allow/deny filter preventing scratch BAM/FASTQ/CellRanger bloat in cloud buckets."""

    allow_suffixes: tuple[str, ...] = DEFAULT_ALLOW_SUFFIXES
    deny_suffixes: tuple[str, ...] = DEFAULT_DENY_SUFFIXES
    deny_dirs: frozenset[str] = DEFAULT_DENY_DIRS
    include_rna_bam: bool = False
    max_file_mb: float = 512.0

    def is_publishable(self, rel_path: Path, *, size_bytes: int | None = None) -> bool:
        """Return True if ``rel_path`` is a curated final artifact eligible for upload."""
        parts_lower = [p.lower() for p in rel_path.parts]
        if any(part in self.deny_dirs or part.startswith(".") for part in parts_lower[:-1]):
            return False
        name_l = rel_path.name.lower()
        if name_l.startswith("."):
            return False
        if self.include_rna_bam and (name_l.endswith((".bam", ".bam.bai")) and "rna" in "/".join(parts_lower)):
            return True
        for bad in self.deny_suffixes:
            if name_l.endswith(bad):
                return False
        if size_bytes is not None and self.max_file_mb > 0 and size_bytes > int(self.max_file_mb * 1024 * 1024):
            return False
        return any(name_l.endswith(ok) for ok in self.allow_suffixes)


def is_publishable_artifact(
    rel_path: str | Path,
    *,
    size_bytes: int | None = None,
    include_rna_bam: bool = False,
) -> bool:
    """Convenience wrapper using :class:`ArtifactPolicy` defaults."""
    policy = ArtifactPolicy(include_rna_bam=include_rna_bam)
    return policy.is_publishable(Path(rel_path), size_bytes=size_bytes)


def build_upload_argv(
    local_path: str | Path,
    dest_uri: str,
    *,
    endpoint_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Build an argv list uploading a single local file to GCS, S3, or Cloudflare R2."""
    src = str(local_path)
    raw = dest_uri.strip()
    low = raw.lower()
    if low.startswith("gs://"):
        if shutil.which("gcloud"):
            return ["gcloud", "storage", "cp", "--quiet", src, raw]
        return ["gsutil", "-q", "cp", src, raw]
    if low.startswith("r2://"):
        ep = endpoint_url or resolve_s3_endpoint_url(raw, env=env)
        if not ep:
            raise ValueError(
                f"Cloudflare R2 destination {dest_uri!r} requires MAGNETAR_R2_ENDPOINT_URL, "
                "R2_ENDPOINT_URL, AWS_ENDPOINT_URL, or CLOUDFLARE_ACCOUNT_ID."
            )
        return ["aws", "--endpoint-url", ep, "s3", "cp", "--only-show-errors", src, "s3://" + raw[5:]]
    if low.startswith("s3://"):
        ep = endpoint_url or resolve_s3_endpoint_url(raw, env=env)
        if ep:
            return ["aws", "--endpoint-url", ep, "s3", "cp", "--only-show-errors", src, raw]
        return ["aws", "s3", "cp", "--only-show-errors", src, raw]
    raise ValueError(f"Unsupported remote destination URI: {dest_uri!r}")


@dataclass(frozen=True)
class PublishReceipt:
    """Summary of one incremental publish cycle."""

    uploaded_files: tuple[str, ...]
    skipped_unchanged: int
    skipped_excluded: int
    failed_files: tuple[str, ...]
    bytes_uploaded: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ArtifactPublisher:
    """Incremental background publisher streaming final artifacts + logs with zero bloat."""

    def __init__(
        self,
        local_root: str | Path,
        destination: str | Path,
        *,
        policy: ArtifactPolicy | None = None,
        interval_s: float = 30.0,
        endpoint_url: str | None = None,
        uploader: Callable[[Path, str], None] | None = None,
    ) -> None:
        self.local_root = Path(local_root).expanduser().resolve()
        self.destination = str(destination).rstrip("/")
        self.policy = policy or ArtifactPolicy()
        self.interval_s = max(1.0, float(interval_s))
        self.endpoint_url = endpoint_url
        self._uploader = uploader
        self._is_remote = self.destination.lower().startswith(("gs://", "s3://", "r2://"))
        self._state: dict[str, tuple[int, int]] = {}  # rel_posix -> (size, mtime_ns)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.total_uploaded_bytes = 0
        self.total_uploaded_count = 0

    def _upload_one(self, local_file: Path, rel_posix: str) -> None:
        target = f"{self.destination}/{rel_posix}"
        if self._uploader is not None:
            self._uploader(local_file, target)
            return
        if not self._is_remote:
            dst = Path(self.destination) / rel_posix
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.part.{os.getpid()}")
            shutil.copy2(local_file, tmp)
            os.replace(tmp, dst)
            return
        cmd = build_upload_argv(local_file, target, endpoint_url=self.endpoint_url)
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"Upload failed ({proc.returncode}) for {rel_posix}: {(proc.stderr or proc.stdout).strip()[:300]}")

    def sync_now(self) -> PublishReceipt:
        """Scan ``local_root`` and upload any newly created or updated publishable artifacts."""
        uploaded: list[str] = []
        failed: list[str] = []
        skipped_unchanged = 0
        skipped_excluded = 0
        bytes_uploaded = 0

        if not self.local_root.exists():
            return PublishReceipt((), 0, 0, (), 0)

        with self._lock:
            candidates = sorted(self.local_root.rglob("*"))
            for path in candidates:
                if not path.is_file():
                    continue
                try:
                    rel = path.relative_to(self.local_root)
                    st = path.stat()
                except OSError:
                    continue
                if not self.policy.is_publishable(rel, size_bytes=st.st_size):
                    skipped_excluded += 1
                    continue
                rel_posix = rel.as_posix()
                sig = (st.st_size, st.st_mtime_ns)
                if self._state.get(rel_posix) == sig:
                    skipped_unchanged += 1
                    continue
                try:
                    self._upload_one(path, rel_posix)
                except (OSError, RuntimeError, ValueError):
                    failed.append(rel_posix)
                    continue
                self._state[rel_posix] = sig
                uploaded.append(rel_posix)
                bytes_uploaded += st.st_size
                self.total_uploaded_bytes += st.st_size
                self.total_uploaded_count += 1

        return PublishReceipt(
            uploaded_files=tuple(uploaded),
            skipped_unchanged=skipped_unchanged,
            skipped_excluded=skipped_excluded,
            failed_files=tuple(failed),
            bytes_uploaded=bytes_uploaded,
        )

    def start(self) -> None:
        """Start periodic background streaming sync."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(self.interval_s):
                self.sync_now()

        self._thread = threading.Thread(target=_loop, name="magnetar-artifact-publisher", daemon=True)
        self._thread.start()

    def stop_and_flush(self) -> PublishReceipt:
        """Stop background thread and perform a final synchronous flush."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=15.0)
        return self.sync_now()


@dataclass(frozen=True)
class GpuMetric:
    """Point-in-time GPU telemetry from ``nvidia-smi``."""

    index: int
    util_pct: float
    vram_used_mb: float
    vram_total_mb: float
    temp_c: float


@dataclass(frozen=True)
class HardwareSnapshot:
    """Point-in-time CPU, RAM, scratch disk, ``/dev/shm``, and GPU telemetry."""

    schema: str = TELEMETRY_SCHEMA
    timestamp_utc: str = ""
    stage: str = ""
    load_1m: float = 0.0
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    ram_used_pct: float = 0.0
    disk_total_gb: float = 0.0
    disk_free_gb: float = 0.0
    shm_free_gb: float | None = None
    gpus: tuple[GpuMetric, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "gpus": [asdict(g) for g in self.gpus],
        }


def parse_nvidia_smi_csv(output: str) -> tuple[GpuMetric, ...]:
    """Parse ``nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader,nounits``."""
    metrics: list[GpuMetric] = []
    for raw in output.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            metrics.append(
                GpuMetric(
                    index=int(parts[0]),
                    util_pct=float(parts[1]),
                    vram_used_mb=float(parts[2]),
                    vram_total_mb=float(parts[3]),
                    temp_c=float(parts[4]),
                )
            )
        except ValueError:
            continue
    return tuple(metrics)


def _read_linux_meminfo_gb() -> tuple[float, float]:
    meminfo = Path("/proc/meminfo")
    if not meminfo.is_file():
        return 0.0, 0.0
    total_kb = 0.0
    avail_kb = 0.0
    try:
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                total_kb = float(line.split()[1])
            elif line.startswith("MemAvailable:"):
                avail_kb = float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return 0.0, 0.0
    return total_kb / (1024.0 * 1024.0), avail_kb / (1024.0 * 1024.0)


def sample_hardware(
    scratch_dir: str | Path,
    *,
    stage: str = "",
    query_gpus: bool = True,
) -> HardwareSnapshot:
    """Collect a zero-dependency point-in-time hardware telemetry snapshot."""
    ts = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        load_1m = float(os.getloadavg()[0])
    except OSError:
        load_1m = 0.0

    ram_total, ram_avail = _read_linux_meminfo_gb()
    ram_pct = round(((ram_total - ram_avail) / ram_total) * 100.0, 1) if ram_total > 0 else 0.0

    disk_total = 0.0
    disk_free = 0.0
    try:
        usage = shutil.disk_usage(str(scratch_dir))
        disk_total = usage.total / (1024.0**3)
        disk_free = usage.free / (1024.0**3)
    except OSError:
        pass

    shm_free: float | None = None
    shm_path = Path("/dev/shm")
    if shm_path.is_dir():
        try:
            shm_free = round(shutil.disk_usage(str(shm_path)).free / (1024.0**3), 2)
        except OSError:
            shm_free = None

    gpus: tuple[GpuMetric, ...] = ()
    if query_gpus and shutil.which("nvidia-smi"):
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0:
            gpus = parse_nvidia_smi_csv(proc.stdout)

    return HardwareSnapshot(
        timestamp_utc=ts,
        stage=stage,
        load_1m=round(load_1m, 2),
        ram_total_gb=round(ram_total, 2),
        ram_available_gb=round(ram_avail, 2),
        ram_used_pct=ram_pct,
        disk_total_gb=round(disk_total, 2),
        disk_free_gb=round(disk_free, 2),
        shm_free_gb=shm_free,
        gpus=gpus,
    )


class ResourceWatchdog:
    """Continuous hardware telemetry & early bail-out watchdog."""

    def __init__(
        self,
        scratch_dir: str | Path,
        metrics_jsonl: str | Path,
        *,
        interval_s: float = 15.0,
        min_free_disk_gb: float = 30.0,
        min_free_ram_gb: float = 8.0,
        max_gpu_temp_c: float = 92.0,
        sampler: Callable[[str | Path, str], HardwareSnapshot] | None = None,
        on_violation: Callable[[str, HardwareSnapshot], None] | None = None,
    ) -> None:
        self.scratch_dir = Path(scratch_dir)
        self.metrics_jsonl = Path(metrics_jsonl)
        self.interval_s = max(0.5, float(interval_s))
        self.min_free_disk_gb = float(min_free_disk_gb)
        self.min_free_ram_gb = float(min_free_ram_gb)
        self.max_gpu_temp_c = float(max_gpu_temp_c)
        self._sampler = sampler
        self._on_violation = on_violation
        self._stage = "init"
        self._low_ram_streak = 0
        self.bailout_event = threading.Event()
        self.violations: list[str] = []
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def set_stage(self, stage: str) -> None:
        self._stage = stage

    def evaluate(self, snap: HardwareSnapshot) -> str | None:
        """Return a violation message if hardware health crosses bail-out thresholds."""
        if snap.disk_total_gb > 0 and snap.disk_free_gb < self.min_free_disk_gb:
            return (
                f"LOW_DISK: free scratch disk {snap.disk_free_gb:.1f} GB < "
                f"threshold {self.min_free_disk_gb:.1f} GB during stage {snap.stage!r}"
            )
        if snap.ram_total_gb > 0 and snap.ram_available_gb < self.min_free_ram_gb:
            self._low_ram_streak += 1
            if self._low_ram_streak >= 2:
                return (
                    f"LOW_RAM: available RAM {snap.ram_available_gb:.1f} GB < "
                    f"threshold {self.min_free_ram_gb:.1f} GB for {self._low_ram_streak} samples during {snap.stage!r}"
                )
        else:
            self._low_ram_streak = 0
        for gpu in snap.gpus:
            if gpu.temp_c > self.max_gpu_temp_c:
                return f"GPU_OVERHEAT: GPU {gpu.index} at {gpu.temp_c:.0f}C > {self.max_gpu_temp_c:.0f}C"
        return None

    def sample_once(self) -> HardwareSnapshot:
        snap = (
            self._sampler(self.scratch_dir, self._stage)
            if self._sampler is not None
            else sample_hardware(self.scratch_dir, stage=self._stage)
        )
        self.metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(self.metrics_jsonl, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(snap.to_dict()) + "\n")
        violation = self.evaluate(snap)
        if violation:
            self.violations.append(violation)
            self.bailout_event.set()
            if self._on_violation is not None:
                self._on_violation(violation, snap)
        return snap

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            self.sample_once()
            while not self._stop_event.wait(self.interval_s):
                self.sample_once()

        self._thread = threading.Thread(target=_loop, name="magnetar-resource-watchdog", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=10.0)


def check_stage_output_nonempty(
    paths: Sequence[str | Path],
    *,
    stage_name: str,
    min_bytes: int = 1,
) -> None:
    """Fail fast if a stage claims success but wrote missing or empty outputs."""
    for p in paths:
        path = Path(p)
        if not path.is_file():
            raise RuntimeError(f"Bail-out after {stage_name!r}: expected output missing: {path}")
        size = path.stat().st_size
        if size < min_bytes:
            raise RuntimeError(
                f"Bail-out after {stage_name!r}: output {path.name} is too small ({size} bytes < {min_bytes})."
            )


__all__ = [
    "DEFAULT_ALLOW_SUFFIXES",
    "DEFAULT_DENY_DIRS",
    "DEFAULT_DENY_SUFFIXES",
    "TELEMETRY_SCHEMA",
    "ArtifactPolicy",
    "ArtifactPublisher",
    "GpuMetric",
    "HardwareSnapshot",
    "PublishReceipt",
    "ResourceWatchdog",
    "build_upload_argv",
    "check_stage_output_nonempty",
    "is_publishable_artifact",
    "parse_nvidia_smi_csv",
    "sample_hardware",
]
