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

"""Streaming cloud download helpers, version-pinned ranged prefetch, and staged fallbacks.

Allows single-pass aligners and quantifiers (``minibwa``, ``bwa-mem2``,
``minimap2``, ``chopper``, ``piscem``, ``kallisto``, ``salmon``, ``oarfish``)
to start aligning/quantifying from ``s3://``, ``gs://``, and ``https://`` URIs
on byte 1 without waiting for full local download or consuming 100s of GB of
scratch FASTQ disk space. Tools requiring multi-pass or random-access reads
(``star`` 2-pass, ``hifiasm``, ``parabricks`` GPU, ``isoseq``) cleanly fall
back to local staging with an explicit explanation logged in the manifest.

Also provides:
- :class:`BoundedRangedPrefetcher`: version-pinned ranged prefetch with
  bounded in-flight memory (backpressure for slow consumers), exponential
  retries on transient errors, strict generation consistency, truncation &
  broken-pipe detection, clean cancellation, and whole-object SHA-256/CRC32C
  verification before commit.
- :class:`StagedFallbackPolicy` & :func:`fetch_with_staged_fallback`: explicit
  staged-materialization fallback for every execution backend.
- :func:`plan_concurrent_reset_and_index`: explicit safety contract for
  starting reset and BAM indexing concurrently without exposing unverified
  outputs to random-access tools.
- :func:`compare_transfer_strategies`: quantitative comparison across staged
  materialization, ranged prefetch streaming, CPU preprocessing feeding GPU
  calls, overlapped separate workers, and bounded same-host reuse.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import math
import os
import shlex
import shutil
import struct
import subprocess
import tempfile
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, BinaryIO

from .io import resolve_s3_endpoint_url

TRANSFER_COMPARISON_SCHEMA = "magnetar.transfer_comparison.v1"
STAGED_FALLBACK_SCHEMA = "magnetar.staged_fallback.v1"

STREAMABLE_TOOLS: frozenset[str] = frozenset(
    {
        "minibwa",
        "bwa-mem2",
        "minimap2",
        "chopper",
        "piscem",
        "kallisto",
        "salmon",
        "oarfish",
    }
)

# Multi-pass tools that stream Pass 1 via POSIX FIFO while tee-caching to local disk for Pass 2
TEE_STREAMABLE_TOOLS: frozenset[str] = frozenset({"star"})

RANDOM_ACCESS_TOOL_REASONS: dict[str, str] = {
    "star-fusion": "STAR-Fusion runs multi-pass chimeric extraction requiring local files.",
    "hifiasm": "hifiasm runs multi-pass all-vs-all error correction over the full read set.",
    "parabricks": "Clara Parabricks GPU fq2bam/rna_fq2bam/minimap2 expects local NVMe files for maximum GPU saturation.",
    "isoseq": "PacBio isoseq demux/correct performs multi-pass clustering over local BAM files.",
    "deepsomatic": "DeepSomatic requires closed, BAI-indexed BAMs or validated genomic shards.",
    "deepvariant": "DeepVariant requires closed, BAI-indexed BAMs or validated genomic shards.",
    "mutect2": "Mutect2 requires closed, BAI-indexed BAMs for interval-based active-region assembly.",
    "manta": "Manta requires closed, indexed BAMs for discordant/split-read SV discovery.",
    "severus": "Severus requires closed, indexed haplotagged BAMs for long-read SV discovery.",
    "hiphase": "HiPhase requires closed, indexed BAMs and VCFs for cross-variant phasing.",
}


class StreamingError(RuntimeError):
    """Base error for verified ranged streaming failures."""


class StreamTruncationError(StreamingError):
    """Raised when a range or full stream returns fewer or more bytes than expected."""


class StreamIntegrityError(StreamingError):
    """Raised when whole-object SHA-256 or CRC32C verification fails before commit."""


class VersionDriftError(StreamingError):
    """Raised when an object's observed generation/version drifts mid-stream."""


class StreamCancelledError(StreamingError):
    """Raised when a ranged prefetch stream is cancelled mid-transfer."""


# ---------------------------------------------------------------------------
# Pure-Python Castagnoli CRC-32C (GCS wire format) with optional C speedup
# ---------------------------------------------------------------------------


def _build_crc32c_table() -> tuple[int, ...]:
    poly = 0x82F63B78
    table: list[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
        table.append(crc)
    return tuple(table)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def _try_load_google_crc32c() -> Any | None:
    try:
        return importlib.import_module("google_crc32c")
    except ImportError:
        return None


_GOOGLE_CRC32C = _try_load_google_crc32c()


class Crc32cHasher:
    """Incremental Castagnoli CRC-32C hasher compatible with GCS ``crc32c_hash``."""

    def __init__(self, initial: bytes = b"", *, force_pure_python: bool = False) -> None:
        self._native: Any | None = (
            _GOOGLE_CRC32C.Checksum() if (_GOOGLE_CRC32C is not None and not force_pure_python) else None
        )
        self._crc: int = 0xFFFFFFFF
        if initial:
            self.update(initial)

    def update(self, data: bytes | bytearray | memoryview) -> None:
        if self._native is not None:
            self._native.update(bytes(data))
            return
        crc = self._crc
        table = _CRC32C_TABLE
        for b in data:
            crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
        self._crc = crc

    def digest(self) -> bytes:
        if self._native is not None:
            return bytes(self._native.digest())
        return struct.pack(">I", self._crc ^ 0xFFFFFFFF)

    def hexdigest(self) -> str:
        return self.digest().hex()

    def b64digest(self) -> str:
        return base64.b64encode(self.digest()).decode("ascii")


def crc32c_b64(data: bytes) -> str:
    """Return the GCS-compatible base64-encoded Castagnoli CRC-32C digest of ``data``."""
    return Crc32cHasher(data).b64digest()


# ---------------------------------------------------------------------------
# Existing POSIX FIFO streaming helpers
# ---------------------------------------------------------------------------


def can_stream_uri(uri: str | None) -> bool:
    """Return True when ``uri`` is a remote object/HTTP URI suitable for streaming."""
    if not uri:
        return False
    low = str(uri).strip().lower()
    return low.startswith(("s3://", "r2://", "gs://", "https://", "http://"))


def build_stream_shell_cmd(
    uri: str,
    *,
    endpoint_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """Build a POSIX shell command streaming ``uri`` raw bytes to stdout."""
    raw = uri.strip()
    low = raw.lower()
    if low.startswith("r2://"):
        ep = endpoint_url or resolve_s3_endpoint_url(raw, env=env)
        s3_uri = "s3://" + raw[5:]
        if not ep:
            raise ValueError(
                f"Cloudflare R2 URI {uri!r} requires MAGNETAR_R2_ENDPOINT_URL, R2_ENDPOINT_URL, "
                "AWS_ENDPOINT_URL, or CLOUDFLARE_ACCOUNT_ID (or use a public https://*.r2.dev/... URL)."
            )
        return f"aws --endpoint-url {shlex.quote(ep)} s3 cp {shlex.quote(s3_uri)} -"
    if low.startswith("s3://"):
        ep = endpoint_url or resolve_s3_endpoint_url(raw, env=env)
        if ep:
            return f"aws --endpoint-url {shlex.quote(ep)} s3 cp {shlex.quote(raw)} -"
        return f"aws s3 cp {shlex.quote(raw)} -"
    q = shlex.quote(raw)
    if low.startswith("gs://"):
        return f"if command -v gcloud >/dev/null 2>&1; then gcloud storage cat {q}; else gsutil cat {q}; fi"
    if low.startswith(("http://", "https://")):
        return f"curl -fsSL {q}"
    raise ValueError(f"URI {uri!r} is not a remote streamable scheme (s3://, r2://, gs://, http(s)://).")


def build_stream_argv(
    uri: str,
    *,
    endpoint_url: str | None = None,
    env: Mapping[str, str] | None = None,
) -> list[str]:
    """Build an argv list streaming ``uri`` raw bytes to stdout (no shell required)."""
    raw = uri.strip()
    low = raw.lower()
    if low.startswith("r2://"):
        ep = endpoint_url or resolve_s3_endpoint_url(raw, env=env)
        if not ep:
            raise ValueError(
                f"Cloudflare R2 URI {uri!r} requires MAGNETAR_R2_ENDPOINT_URL, R2_ENDPOINT_URL, "
                "AWS_ENDPOINT_URL, or CLOUDFLARE_ACCOUNT_ID (or use a public https://*.r2.dev/... URL)."
            )
        return ["aws", "--endpoint-url", ep, "s3", "cp", "s3://" + raw[5:], "-"]
    if low.startswith("s3://"):
        ep = endpoint_url or resolve_s3_endpoint_url(raw, env=env)
        if ep:
            return ["aws", "--endpoint-url", ep, "s3", "cp", raw, "-"]
        return ["aws", "s3", "cp", raw, "-"]
    if low.startswith("gs://"):
        if shutil.which("gcloud"):
            return ["gcloud", "storage", "cat", raw]
        return ["gsutil", "cat", raw]
    if low.startswith(("http://", "https://")):
        return ["curl", "-fsSL", raw]
    raise ValueError(f"URI {uri!r} is not a remote streamable scheme (s3://, r2://, gs://, http(s)://).")


@dataclass(frozen=True)
class StreamingInputPlan:
    """Transparent decision describing whether a stage streams or stages inputs locally."""

    tool: str
    mode: str  # "stream_fifo" | "stream_pass1_tee" | "local_direct" | "staged_download"
    reason: str
    uris: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_streaming_for_stage(
    tool: str,
    uris: Sequence[str | None],
    *,
    stream_enabled: bool = True,
) -> StreamingInputPlan:
    """Determine whether ``tool`` will stream ``uris`` over POSIX FIFOs or stage locally."""
    clean_uris = tuple(str(u).strip() for u in uris if u and str(u).strip())
    remote_uris = [u for u in clean_uris if can_stream_uri(u)]
    if not remote_uris:
        return StreamingInputPlan(
            tool=tool,
            mode="local_direct",
            reason="All inputs are local files (no download required).",
            uris=clean_uris,
        )
    if not stream_enabled:
        return StreamingInputPlan(
            tool=tool,
            mode="staged_download",
            reason="Streaming disabled (--no-stream); staging remote inputs locally before execution.",
            uris=clean_uris,
        )
    if tool in TEE_STREAMABLE_TOOLS:
        return StreamingInputPlan(
            tool=tool,
            mode="stream_pass1_tee",
            reason=(
                f"Streaming Pass 1 of {tool} directly via POSIX FIFO while tee-caching "
                f"{len(remote_uris)} remote URI(s) locally for Pass 2 & downstream RNA tools "
                "(zero download wait, zero second fetch)."
            ),
            uris=clean_uris,
        )
    if tool in RANDOM_ACCESS_TOOL_REASONS:
        return StreamingInputPlan(
            tool=tool,
            mode="staged_download",
            reason=RANDOM_ACCESS_TOOL_REASONS[tool],
            uris=clean_uris,
        )
    if tool in STREAMABLE_TOOLS:
        return StreamingInputPlan(
            tool=tool,
            mode="stream_fifo",
            reason=f"Streaming {len(remote_uris)} remote URI(s) via POSIX FIFO directly into {tool} (zero download wait).",
            uris=clean_uris,
        )
    return StreamingInputPlan(
        tool=tool,
        mode="staged_download",
        reason=f"Tool {tool!r} stages remote inputs locally.",
        uris=clean_uris,
    )


@contextmanager
def open_streamed_fifo(
    uri: str,
    *,
    work_dir: Path | None = None,
    suffix: str = "",
    tee_to: Path | None = None,
    stream_cmd_override: Sequence[str] | None = None,
) -> Generator[Path, None, None]:
    """Context manager streaming a remote URI through a POSIX FIFO with strict exit verification.

    When ``tee_to`` is set, simultaneously caches the streamed bytes to a local file via
    ``tee`` (atomically committed via ``os.replace`` on success) so Pass 2 of STAR or
    subsequent RNA tools read local NVMe with zero second download.
    """
    if not can_stream_uri(uri) and stream_cmd_override is None:
        yield Path(uri)
        return

    base = work_dir or Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    fifo_dir = Path(tempfile.mkdtemp(prefix="magnetar_fifo_", dir=str(base)))
    ext = suffix or (".fq.gz" if uri.lower().split("?", 1)[0].endswith(".gz") else ".fq")
    fifo_path = fifo_dir / f"stream{ext}"
    os.mkfifo(fifo_path)

    cmd = list(stream_cmd_override) if stream_cmd_override is not None else build_stream_argv(uri)
    err_log = fifo_dir / "streamer.stderr.log"
    tee_tmp: Path | None = None
    if tee_to is not None:
        tee_to.parent.mkdir(parents=True, exist_ok=True)
        tee_tmp = tee_to.with_name(f"{tee_to.name}.part.{os.getpid()}")
        writer_cmd = (
            f"set -o pipefail; {shlex.join(cmd)} | tee {shlex.quote(str(tee_tmp))} > {shlex.quote(str(fifo_path))}"
        )
    else:
        writer_cmd = f"{shlex.join(cmd)} > {shlex.quote(str(fifo_path))}"

    with open(err_log, "wb") as err_fh:
        proc = subprocess.Popen(["bash", "-c", writer_cmd], stderr=err_fh)
        consumer_exc: BaseException | None = None
        try:
            yield fifo_path
        except BaseException as exc:
            consumer_exc = exc
            if proc.poll() is None:
                proc.terminate()
            raise
        finally:
            try:
                rc = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            stderr_txt = err_log.read_text(encoding="utf-8", errors="replace").strip() if err_log.is_file() else ""
            shutil.rmtree(fifo_dir, ignore_errors=True)
            if consumer_exc is None and rc == 0:
                if tee_tmp is not None and tee_to is not None and tee_tmp.is_file():
                    os.replace(tee_tmp, tee_to)
            else:
                if tee_tmp is not None:
                    tee_tmp.unlink(missing_ok=True)
                if consumer_exc is None and rc != 0:
                    raise RuntimeError(
                        f"Streaming download failed (exit {rc}) for {uri}: {stderr_txt or shlex.join(cmd)}"
                    )


@contextmanager
def open_streamed_multi_fifo(
    uris: Sequence[str],
    *,
    work_dir: Path | None = None,
    suffix: str = "",
    tee_to: Path | None = None,
    stream_cmds_override: Sequence[Sequence[str]] | None = None,
) -> Generator[Path, None, None]:
    """Stream 1..N multi-lane / multi-SMRT-cell URIs sequentially into a single POSIX FIFO.

    Concatenated gzip streams (`.fq.gz` / `.fastq.gz`) are valid RFC 1952 multi-member gzip
    and read seamlessly by ``minibwa``, ``bwa-mem2``, ``minimap2``, ``STAR``, ``piscem``, etc.
    """
    clean_uris = [str(u).strip() for u in uris if str(u).strip()]
    if not clean_uris:
        raise ValueError("open_streamed_multi_fifo requires at least one URI.")
    if len(clean_uris) == 1 and stream_cmds_override is None and not can_stream_uri(clean_uris[0]):
        yield Path(clean_uris[0])
        return
    if len(clean_uris) == 1 and (stream_cmds_override is None or len(stream_cmds_override) == 1):
        ov = stream_cmds_override[0] if stream_cmds_override else None
        with open_streamed_fifo(clean_uris[0], work_dir=work_dir, suffix=suffix, tee_to=tee_to, stream_cmd_override=ov) as p:
            yield p
        return

    base = work_dir or Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    fifo_dir = Path(tempfile.mkdtemp(prefix="magnetar_mfifo_", dir=str(base)))
    ext = suffix or (".fq.gz" if clean_uris[0].lower().split("?", 1)[0].endswith(".gz") else ".fq")
    fifo_path = fifo_dir / f"stream_multi{ext}"
    os.mkfifo(fifo_path)

    part_cmds: list[str] = []
    if stream_cmds_override is not None:
        part_cmds = [shlex.join(list(c)) for c in stream_cmds_override]
    else:
        for u in clean_uris:
            if can_stream_uri(u):
                part_cmds.append(shlex.join(build_stream_argv(u)))
            else:
                part_cmds.append(f"cat {shlex.quote(u)}")
    joined_sources = "{ " + " && ".join(part_cmds) + "; }"

    tee_tmp: Path | None = None
    if tee_to is not None:
        tee_to.parent.mkdir(parents=True, exist_ok=True)
        tee_tmp = tee_to.with_name(f"{tee_to.name}.part.{os.getpid()}")
        writer_cmd = f"set -o pipefail; {joined_sources} | tee {shlex.quote(str(tee_tmp))} > {shlex.quote(str(fifo_path))}"
    else:
        writer_cmd = f"set -o pipefail; {joined_sources} > {shlex.quote(str(fifo_path))}"

    err_log = fifo_dir / "streamer.stderr.log"
    with open(err_log, "wb") as err_fh:
        proc = subprocess.Popen(["bash", "-c", writer_cmd], stderr=err_fh)
        consumer_exc: BaseException | None = None
        try:
            yield fifo_path
        except BaseException as exc:
            consumer_exc = exc
            if proc.poll() is None:
                proc.terminate()
            raise
        finally:
            try:
                rc = proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                rc = proc.wait()
            stderr_txt = err_log.read_text(encoding="utf-8", errors="replace").strip() if err_log.is_file() else ""
            shutil.rmtree(fifo_dir, ignore_errors=True)
            if consumer_exc is None and rc == 0:
                if tee_tmp is not None and tee_to is not None and tee_tmp.is_file():
                    os.replace(tee_tmp, tee_to)
            else:
                if tee_tmp is not None:
                    tee_tmp.unlink(missing_ok=True)
                if consumer_exc is None and rc != 0:
                    raise RuntimeError(
                        f"Multi-URI streaming failed (exit {rc}) across {len(clean_uris)} source(s): {stderr_txt}"
                    )


# ---------------------------------------------------------------------------
# Hardened version-pinned bounded ranged prefetcher
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RangeReadResult:
    """Range read response carrying both raw bytes and optional observed object version."""

    data: bytes
    version: str | None = None


RangeReader = Callable[[int, int], bytes | tuple[bytes, str | None] | RangeReadResult]


@dataclass
class PrefetchStats:
    """Measured telemetry and verification outcome for a :class:`BoundedRangedPrefetcher` run."""

    uri: str
    version: str
    expected_size: int
    bytes_streamed: int = 0
    chunks_total: int = 0
    chunks_fetched: int = 0
    retries: int = 0
    peak_in_flight_chunks: int = 0
    peak_buffered_bytes: int = 0
    sha256: str = ""
    crc32c_b64: str = ""
    elapsed_s: float = 0.0
    verified: bool = False
    committed: bool = False
    aborted_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_optional_sha256(value: str | None) -> str | None:
    if value is None:
        return None
    clean = value.strip().lower().removeprefix("sha256:")
    if len(clean) != 64 or any(c not in "0123456789abcdef" for c in clean):
        raise ValueError(f"Invalid expected_sha256 digest: {value!r}")
    return clean


def _normalize_optional_crc32c(value: str | None) -> str | None:
    if value is None:
        return None
    clean = value.strip()
    raw = base64.b64decode(clean, validate=True)
    if len(raw) != 4:
        raise ValueError(f"Invalid expected_crc32c digest (must decode to 4 bytes): {value!r}")
    return base64.b64encode(raw).decode("ascii")


class BoundedRangedPrefetcher:
    """Version-pinned ranged prefetcher with bounded in-flight memory and fail-closed verification.

    Guarantees:
    - **Bounded backpressure**: at most ``max_in_flight`` chunks (<= ``max_in_flight * chunk_size``
      bytes) are simultaneously in flight or buffered awaiting a slow consumer.
    - **Version pinning**: refuses unpinned transfers when ``require_version=True`` and immediately
      aborts with :class:`VersionDriftError` if any range reports a different generation/version.
    - **Exponential retry**: transient read errors are retried up to ``max_retries`` with
      exponential backoff before any chunk byte is released to the consumer.
    - **Fail-closed integrity**: truncations raise :class:`StreamTruncationError`; whole-object
      byte count, SHA-256, and/or CRC32C are verified before committing outputs.
    - **Clean cancellation & broken-pipe cleanup**: cancels all pending futures and shuts down
      workers cleanly without committing partial files.
    """

    def __init__(
        self,
        read_range: RangeReader,
        total_size: int,
        *,
        version: str | None,
        uri: str = "",
        chunk_size: int = 8 << 20,
        max_in_flight: int = 4,
        max_workers: int | None = None,
        expected_sha256: str | None = None,
        expected_crc32c: str | None = None,
        require_version: bool = True,
        max_retries: int = 3,
        base_backoff_s: float = 0.25,
        retryable_exceptions: tuple[type[BaseException], ...] = (ConnectionError, TimeoutError, OSError),
        sleep_fn: Callable[[float], None] = time.sleep,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if type(total_size) is not int or total_size < 0:
            raise ValueError(f"total_size must be a non-negative integer; got {total_size!r}")
        if type(chunk_size) is not int or chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1; got {chunk_size!r}")
        if type(max_in_flight) is not int or max_in_flight < 1:
            raise ValueError(f"max_in_flight must be >= 1; got {max_in_flight!r}")
        if max_workers is not None and (type(max_workers) is not int or max_workers < 1):
            raise ValueError(f"max_workers must be >= 1; got {max_workers!r}")
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError(f"max_retries must be >= 0; got {max_retries!r}")
        if base_backoff_s < 0 or not math.isfinite(base_backoff_s):
            raise ValueError(f"base_backoff_s must be finite and >= 0; got {base_backoff_s!r}")
        if require_version and (version is None or not str(version).strip()):
            raise ValueError("Version-pinned ranged prefetch requires a non-empty object version/generation")

        self.read_range = read_range
        self.total_size = total_size
        self.version = str(version).strip() if version is not None else ""
        self.uri = uri
        self.chunk_size = chunk_size
        self.max_in_flight = max_in_flight
        self.max_workers = min(max_workers if max_workers is not None else max_in_flight, max_in_flight)
        self.expected_sha256 = _normalize_optional_sha256(expected_sha256)
        self.expected_crc32c = _normalize_optional_crc32c(expected_crc32c)
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.retryable_exceptions = retryable_exceptions
        self.sleep_fn = sleep_fn
        self._cancel_event = cancel_event or threading.Event()
        self._lock = threading.Lock()

        chunks_total = (total_size + chunk_size - 1) // chunk_size if total_size > 0 else 0
        self.stats = PrefetchStats(
            uri=self.uri,
            version=self.version,
            expected_size=self.total_size,
            chunks_total=chunks_total,
        )

    def cancel(self, reason: str = "cancelled") -> None:
        """Signal immediate cancellation of all in-flight and queued range reads."""
        with self._lock:
            if self.stats.aborted_reason is None:
                self.stats.aborted_reason = reason
        self._cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def _unpack_range_response(self, raw: bytes | tuple[bytes, str | None] | RangeReadResult) -> tuple[bytes, str | None]:
        if isinstance(raw, RangeReadResult):
            return raw.data, raw.version
        if isinstance(raw, tuple) and len(raw) == 2:
            data, observed_ver = raw
            return data, observed_ver
        if isinstance(raw, (bytes, bytearray, memoryview)):
            return bytes(raw), None
        raise TypeError(f"Unsupported range read return type: {type(raw).__name__}")

    def _fetch_one_range(self, offset: int, length: int) -> bytes:
        non_retryable = (
            VersionDriftError,
            StreamTruncationError,
            StreamIntegrityError,
            StreamCancelledError,
            BrokenPipeError,
            ValueError,
            TypeError,
        )
        attempt = 0
        while True:
            if self._cancel_event.is_set():
                raise StreamCancelledError(f"Stream cancelled before reading range [{offset}, {offset + length})")
            try:
                raw = self.read_range(offset, length)
                data, observed_version = self._unpack_range_response(raw)
                if observed_version is not None and self.version and str(observed_version).strip() != self.version:
                    raise VersionDriftError(
                        f"Object version drift on {self.uri or 'stream'} at offset {offset}: "
                        f"pinned {self.version!r}, observed {observed_version!r}"
                    )
                if len(data) != length:
                    raise StreamTruncationError(
                        f"Range length mismatch on {self.uri or 'stream'} at offset {offset}: "
                        f"expected {length} bytes, received {len(data)} bytes"
                    )
                with self._lock:
                    self.stats.chunks_fetched += 1
                return data
            except non_retryable:
                raise
            except self.retryable_exceptions:
                if attempt >= self.max_retries or self._cancel_event.is_set():
                    raise
                delay = self.base_backoff_s * (2**attempt)
                attempt += 1
                with self._lock:
                    self.stats.retries += 1
                if delay > 0:
                    self.sleep_fn(delay)

    def iter_chunks(self) -> Generator[bytes, None, None]:
        """Yield verified in-order byte chunks with strictly bounded prefetch window.

        Whole-object byte count, SHA-256, and CRC32C verification execute right
        after the final chunk is consumed; any mismatch raises
        :class:`StreamIntegrityError` or :class:`StreamTruncationError` before
        the generator finishes cleanly.
        """
        started = time.monotonic()
        sha_hasher = hashlib.sha256()
        crc_hasher = Crc32cHasher()

        if self.total_size == 0:
            self._finalize_verification(sha_hasher, crc_hasher, started)
            return

        offsets = iter(range(0, self.total_size, self.chunk_size))
        pending: deque[tuple[Future[bytes], int]] = deque()
        in_flight_chunks = 0
        buffered_bytes = 0
        completed_all = False

        def _submit_one(pool: ThreadPoolExecutor) -> bool:
            nonlocal in_flight_chunks, buffered_bytes
            if self._cancel_event.is_set():
                return False
            offset = next(offsets, None)
            if offset is None:
                return False
            length = min(self.chunk_size, self.total_size - offset)
            in_flight_chunks += 1
            buffered_bytes += length
            with self._lock:
                self.stats.peak_in_flight_chunks = max(self.stats.peak_in_flight_chunks, in_flight_chunks)
                self.stats.peak_buffered_bytes = max(self.stats.peak_buffered_bytes, buffered_bytes)
            pending.append((pool.submit(self._fetch_one_range, offset, length), length))
            return True

        pool = ThreadPoolExecutor(max_workers=self.max_workers)
        try:
            for _ in range(self.max_in_flight):
                if not _submit_one(pool):
                    break

            while pending:
                future, expected_len = pending.popleft()
                chunk: bytes | None = None
                while chunk is None:
                    if self._cancel_event.is_set():
                        future.cancel()
                        raise StreamCancelledError(
                            f"Stream {self.uri or 'ranged'} cancelled: {self.stats.aborted_reason or 'cancelled'}"
                        )
                    try:
                        chunk = future.result(timeout=0.05)
                    except FutureTimeoutError:
                        continue

                if len(chunk) != expected_len:
                    raise StreamTruncationError(
                        f"Chunk length mismatch: expected {expected_len}, received {len(chunk)}"
                    )
                sha_hasher.update(chunk)
                crc_hasher.update(chunk)
                self.stats.bytes_streamed += len(chunk)

                # Yield BEFORE releasing the slot and submitting the next range so a slow
                # consumer strictly bounds total in-flight + consumer-held chunks <= max_in_flight.
                yield chunk
                del chunk
                in_flight_chunks -= 1
                buffered_bytes -= expected_len
                _submit_one(pool)

            self._finalize_verification(sha_hasher, crc_hasher, started)
            completed_all = True
        except BaseException as exc:
            self._cancel_event.set()
            with self._lock:
                if self.stats.aborted_reason is None:
                    self.stats.aborted_reason = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            if not completed_all:
                self._cancel_event.set()
                with self._lock:
                    if self.stats.aborted_reason is None:
                        self.stats.aborted_reason = "consumer_closed_early"
            for fut, _ in pending:
                fut.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            self.stats.elapsed_s = round(time.monotonic() - started, 6)

    def _finalize_verification(
        self,
        sha_hasher: Any,
        crc_hasher: Crc32cHasher,
        started: float,
    ) -> None:
        self.stats.elapsed_s = round(time.monotonic() - started, 6)
        if self.stats.bytes_streamed != self.total_size:
            raise StreamTruncationError(
                f"Whole-stream truncation on {self.uri or 'stream'}: "
                f"expected {self.total_size} bytes, streamed {self.stats.bytes_streamed} bytes"
            )
        actual_sha = sha_hasher.hexdigest()
        actual_crc = crc_hasher.b64digest()
        self.stats.sha256 = actual_sha
        self.stats.crc32c_b64 = actual_crc

        if self.expected_sha256 is not None and actual_sha != self.expected_sha256:
            raise StreamIntegrityError(
                f"Whole-stream SHA-256 mismatch on {self.uri or 'stream'}: "
                f"expected {self.expected_sha256}, got {actual_sha}"
            )
        if self.expected_crc32c is not None and actual_crc != self.expected_crc32c:
            raise StreamIntegrityError(
                f"Whole-stream CRC32C mismatch on {self.uri or 'stream'}: "
                f"expected {self.expected_crc32c}, got {actual_crc}"
            )
        self.stats.verified = True

    def stream_to(
        self,
        sink: BinaryIO,
        *,
        close_sink: bool = True,
        on_commit: Callable[[PrefetchStats], None] | None = None,
    ) -> PrefetchStats:
        """Stream all verified chunks into ``sink`` and invoke ``on_commit`` ONLY after full verification."""
        chunks = self.iter_chunks()
        try:
            for chunk in chunks:
                try:
                    written = sink.write(chunk)
                except BrokenPipeError:
                    self.cancel("broken_pipe")
                    raise
                if written != len(chunk):
                    self.cancel("short_write")
                    raise StreamTruncationError(f"Short write to sink: wrote {written} of {len(chunk)} bytes")
            if hasattr(sink, "flush"):
                try:
                    sink.flush()
                except BrokenPipeError:
                    self.cancel("broken_pipe")
                    raise
        except BaseException:
            chunks.close()
            raise
        finally:
            chunks.close()
            if close_sink:
                try:
                    sink.close()
                except BrokenPipeError:
                    if self.stats.aborted_reason is None:
                        self.cancel("broken_pipe")

        if not self.stats.verified:
            raise StreamIntegrityError("Stream finished without completing integrity verification")
        if on_commit is not None:
            on_commit(self.stats)
        self.stats.committed = True
        return self.stats

    def stream_to_file(self, dest_path: str | Path) -> PrefetchStats:
        """Stream into an isolated temp file and atomically replace ``dest_path`` ONLY after full verification."""
        target = Path(dest_path).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f".{target.name}.part.{os.getpid()}.{uuid.uuid4().hex[:8]}")
        try:
            with tmp_path.open("wb") as fh:
                self.stream_to(fh, close_sink=False)
            os.replace(tmp_path, target)
            self.stats.committed = True
            return self.stats
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            self.stats.committed = False
            raise


# ---------------------------------------------------------------------------
# Concurrent reset & indexing safety contract
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConcurrentResetIndexPlan:
    """Safety evaluation for overlapping download, read reset, alignment, and BAM indexing."""

    tool: str
    concurrent_reset_safe: bool
    concurrent_index_safe: bool
    commit_barrier_required: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def plan_concurrent_reset_and_index(
    tool: str,
    *,
    has_pinned_version: bool,
    has_checksum: bool,
    writes_sorted_bam: bool = True,
    isolated_staging: bool = True,
) -> ConcurrentResetIndexPlan:
    """Determine when concurrent read reset and inline BAM indexing are safe before commit.

    Concurrent reset + align from a bounded sequential stream is safe only when
    the input object has a pinned version and verifiable checksum and outputs
    stay isolated until whole-stream verification and aligner exit both succeed.
    Random-access tools never receive an open pipe or uncommitted BAM.
    """
    if tool in RANDOM_ACCESS_TOOL_REASONS or tool not in (STREAMABLE_TOOLS | TEE_STREAMABLE_TOOLS):
        return ConcurrentResetIndexPlan(
            tool=tool,
            concurrent_reset_safe=False,
            concurrent_index_safe=False,
            commit_barrier_required=True,
            reason=f"Tool {tool!r} requires closed, indexed inputs or complete local staging.",
        )
    if not (has_pinned_version and has_checksum and isolated_staging):
        missing = [
            name
            for name, ok in (
                ("pinned_version", has_pinned_version),
                ("checksum", has_checksum),
                ("isolated_staging", isolated_staging),
            )
            if not ok
        ]
        return ConcurrentResetIndexPlan(
            tool=tool,
            concurrent_reset_safe=False,
            concurrent_index_safe=False,
            commit_barrier_required=True,
            reason=f"Concurrent streaming disabled because safety prerequisites are missing: {', '.join(missing)}.",
        )
    return ConcurrentResetIndexPlan(
        tool=tool,
        concurrent_reset_safe=True,
        concurrent_index_safe=bool(writes_sorted_bam),
        commit_barrier_required=True,
        reason=(
            f"Safe to overlap bounded ranged prefetch -> reset -> {tool}"
            + (" -> coordinate sort with inline --write-index" if writes_sorted_bam else "")
            + " inside isolated staging; commit barrier blocks publication until input digest & exit 0 verify."
        ),
    )


# ---------------------------------------------------------------------------
# Staged fallback policy & execution for every backend
# ---------------------------------------------------------------------------


KNOWN_BACKENDS: frozenset[str] = frozenset({"local", "colab", "slurm", "modal", "gcp", "aws"})


@dataclass(frozen=True)
class StagedFallbackPolicy:
    """Explicit fallback contract from ranged streaming to staged local materialization."""

    backend: str
    primary_mode: str
    fallback_mode: str = "staged_materialization"
    fallback_triggers: tuple[str, ...] = (
        "random_access_required",
        "missing_pinned_version",
        "missing_checksum",
        "stream_error",
        "broken_pipe",
        "no_stream_flag",
    )
    staging_root_env: str = "RUNPLZ_SCRATCH"
    verify_before_commit: bool = True
    schema: str = STAGED_FALLBACK_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StagedFallbackDecision:
    """Concrete transfer mode decision with guaranteed staged fallback for every backend."""

    backend: str
    tool: str
    selected_mode: str
    fallback_used: bool
    reason: str
    policy: StagedFallbackPolicy

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["policy"] = self.policy.to_dict()
        return data


@dataclass(frozen=True)
class TransferExecutionResult:
    """Verified outcome of executing a transfer under :class:`StagedFallbackPolicy`."""

    dest_path: str
    mode_used: str
    fallback_triggered: bool
    fallback_reason: str | None
    bytes_transferred: int
    duplicate_transfer_bytes: int
    elapsed_s: float
    sha256: str
    verified: bool
    prefetch_stats: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_staged_fallback_policy(
    backend: str,
    tool: str,
    *,
    stream_enabled: bool = True,
    has_pinned_version: bool = True,
    has_checksum: bool = True,
) -> StagedFallbackDecision:
    """Resolve streaming vs staged fallback mode for any backend while guaranteeing a staged fallback."""
    clean_backend = str(backend or "local").strip().lower() or "local"
    staging_env_by_backend = {
        "local": "MAGNETAR_STAGING_DIR",
        "colab": "MAGNETAR_STAGING_DIR",
        "slurm": "RUNPLZ_SCRATCH",
        "modal": "MAGNETAR_MODAL_SCRATCH",
        "gcp": "RUNPLZ_SCRATCH",
        "aws": "RUNPLZ_SCRATCH",
    }
    staging_env = staging_env_by_backend.get(clean_backend, "RUNPLZ_SCRATCH")

    if tool in TEE_STREAMABLE_TOOLS:
        primary = "stream_pass1_tee"
    elif tool in STREAMABLE_TOOLS:
        primary = "ranged_prefetch"
    else:
        primary = "staged_materialization"

    policy = StagedFallbackPolicy(
        backend=clean_backend,
        primary_mode=primary,
        fallback_mode="staged_materialization",
        staging_root_env=staging_env,
        verify_before_commit=True,
    )

    if primary == "staged_materialization":
        return StagedFallbackDecision(
            backend=clean_backend,
            tool=tool,
            selected_mode=policy.fallback_mode,
            fallback_used=True,
            reason=RANDOM_ACCESS_TOOL_REASONS.get(
                tool, f"Tool {tool!r} requires complete staged local files on backend {clean_backend!r}."
            ),
            policy=policy,
        )
    if not stream_enabled:
        return StagedFallbackDecision(
            backend=clean_backend,
            tool=tool,
            selected_mode=policy.fallback_mode,
            fallback_used=True,
            reason=f"Streaming explicitly disabled on backend {clean_backend!r}; using staged materialization fallback.",
            policy=policy,
        )
    if not has_pinned_version:
        return StagedFallbackDecision(
            backend=clean_backend,
            tool=tool,
            selected_mode=policy.fallback_mode,
            fallback_used=True,
            reason="Missing pinned object generation/version; falling back to verified staged materialization.",
            policy=policy,
        )
    if not has_checksum:
        return StagedFallbackDecision(
            backend=clean_backend,
            tool=tool,
            selected_mode=policy.fallback_mode,
            fallback_used=True,
            reason="Missing whole-object checksum; falling back to verified staged materialization.",
            policy=policy,
        )
    return StagedFallbackDecision(
        backend=clean_backend,
        tool=tool,
        selected_mode=primary,
        fallback_used=False,
        reason=f"Using version-pinned {primary} on backend {clean_backend!r} with staged fallback ready.",
        policy=policy,
    )


def fetch_with_staged_fallback(
    dest_path: str | Path,
    *,
    read_range: RangeReader | None,
    staged_materialize: Callable[[Path], Any],
    total_size: int,
    version: str | None,
    expected_sha256: str | None = None,
    expected_crc32c: str | None = None,
    backend: str = "local",
    tool: str = "minimap2",
    uri: str = "",
    stream_enabled: bool = True,
    chunk_size: int = 8 << 20,
    max_in_flight: int = 4,
    max_retries: int = 3,
    base_backoff_s: float = 0.05,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> TransferExecutionResult:
    """Attempt version-pinned ranged prefetch, cleanly falling back to verified staged materialization.

    Both the primary streaming path and the staged fallback verify exact file
    size and whole-object SHA-256 / CRC32C before atomically committing
    ``dest_path``.
    """
    target = Path(dest_path).expanduser().resolve()
    norm_sha = _normalize_optional_sha256(expected_sha256)
    norm_crc = _normalize_optional_crc32c(expected_crc32c)
    decision = resolve_staged_fallback_policy(
        backend,
        tool,
        stream_enabled=stream_enabled and read_range is not None,
        has_pinned_version=bool(version and str(version).strip()),
        has_checksum=bool(norm_sha or norm_crc),
    )

    started = time.monotonic()
    duplicate_bytes = 0
    fallback_reason: str | None = None
    prefetch_stats_dict: dict[str, Any] | None = None

    if not decision.fallback_used and read_range is not None:
        prefetcher = BoundedRangedPrefetcher(
            read_range,
            total_size,
            version=version,
            uri=uri,
            chunk_size=chunk_size,
            max_in_flight=max_in_flight,
            expected_sha256=norm_sha,
            expected_crc32c=norm_crc,
            max_retries=max_retries,
            base_backoff_s=base_backoff_s,
            sleep_fn=sleep_fn,
        )
        try:
            stats = prefetcher.stream_to_file(target)
            return TransferExecutionResult(
                dest_path=str(target),
                mode_used=decision.selected_mode,
                fallback_triggered=False,
                fallback_reason=None,
                bytes_transferred=stats.bytes_streamed,
                duplicate_transfer_bytes=0,
                elapsed_s=round(time.monotonic() - started, 6),
                sha256=stats.sha256,
                verified=stats.verified,
                prefetch_stats=stats.to_dict(),
            )
        except (StreamingError, BrokenPipeError, ConnectionError, TimeoutError, OSError) as exc:
            # Record bytes already pulled before fallback as duplicate transfer overhead.
            duplicate_bytes = prefetcher.stats.bytes_streamed
            prefetch_stats_dict = prefetcher.stats.to_dict()
            fallback_reason = f"streaming failed ({type(exc).__name__}: {exc}); fell back to staged materialization"
    else:
        fallback_reason = decision.reason

    # Verified staged materialization fallback (isolated temp -> verify -> atomic os.replace).
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.staged.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        staged_materialize(tmp_path)
        if not tmp_path.is_file():
            raise StreamTruncationError(f"Staged fallback did not create expected file: {tmp_path}")
        actual_size = tmp_path.stat().st_size
        if actual_size != total_size:
            raise StreamTruncationError(
                f"Staged fallback size mismatch: expected {total_size}, got {actual_size}"
            )
        sha_h = hashlib.sha256()
        crc_h = Crc32cHasher()
        with tmp_path.open("rb") as fh:
            while True:
                buf = fh.read(1 << 20)
                if not buf:
                    break
                sha_h.update(buf)
                crc_h.update(buf)
        actual_sha = sha_h.hexdigest()
        actual_crc = crc_h.b64digest()
        if norm_sha is not None and actual_sha != norm_sha:
            raise StreamIntegrityError(
                f"Staged fallback SHA-256 mismatch: expected {norm_sha}, got {actual_sha}"
            )
        if norm_crc is not None and actual_crc != norm_crc:
            raise StreamIntegrityError(
                f"Staged fallback CRC32C mismatch: expected {norm_crc}, got {actual_crc}"
            )
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    return TransferExecutionResult(
        dest_path=str(target),
        mode_used="staged_materialization",
        fallback_triggered=True,
        fallback_reason=fallback_reason,
        bytes_transferred=actual_size + duplicate_bytes,
        duplicate_transfer_bytes=duplicate_bytes,
        elapsed_s=round(time.monotonic() - started, 6),
        sha256=actual_sha,
        verified=True,
        prefetch_stats=prefetch_stats_dict,
    )


# ---------------------------------------------------------------------------
# Quantitative transfer & heterogeneous-worker comparison
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkloadTransferProfile:
    """Parameters describing a pipeline stage's I/O, CPU preprocessing, and GPU calling workload."""

    input_bytes: int
    intermediate_bytes: int = 0
    num_shards: int = 1
    shard_padding_fraction: float = 0.02
    network_bandwidth_mbps: float = 4000.0
    disk_bandwidth_mbps: float = 16000.0
    cpu_prep_seconds: float = 120.0
    gpu_compute_seconds: float = 600.0
    worker_startup_seconds: float = 60.0
    prefetch_buffer_bytes: int = 32 << 20
    spill_bytes: int = 0
    gpu_hourly_usd: float = 8.0
    cpu_hourly_usd: float = 1.5
    same_host_reuse_overhead_s: float = 5.0

    def __post_init__(self) -> None:
        if type(self.input_bytes) is not int or self.input_bytes < 0:
            raise ValueError("input_bytes must be a non-negative integer")
        if type(self.intermediate_bytes) is not int or self.intermediate_bytes < 0:
            raise ValueError("intermediate_bytes must be a non-negative integer")
        if type(self.num_shards) is not int or self.num_shards < 1:
            raise ValueError("num_shards must be >= 1")
        if self.network_bandwidth_mbps <= 0 or self.disk_bandwidth_mbps <= 0:
            raise ValueError("network_bandwidth_mbps and disk_bandwidth_mbps must be positive")
        if not (0.0 <= self.shard_padding_fraction <= 1.0):
            raise ValueError("shard_padding_fraction must be in [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StrategyMetrics:
    """Quantified timing, transfer, memory, occupancy, and cost metrics for one strategy."""

    strategy: str
    wall_clock_s: float
    startup_s: float
    transfer_s: float
    gpu_compute_s: float
    gpu_transfer_wait_s: float
    gpu_occupancy: float
    bytes_transferred: int
    duplicate_transfer_bytes: int
    spill_bytes: int
    peak_memory_bytes: int
    estimated_cost_usd: float
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TransferComparisonReport:
    """Structured quantitative benchmark comparing streaming, staged, and worker topologies."""

    profile: WorkloadTransferProfile
    strategies: tuple[StrategyMetrics, ...]
    recommended_strategy: str
    streaming_vs_staged_wall_saved_s: float
    streaming_vs_staged_disk_saved_bytes: int
    schema: str = TRANSFER_COMPARISON_SCHEMA

    def by_name(self) -> dict[str, StrategyMetrics]:
        return {s.strategy: s for s in self.strategies}

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "profile": self.profile.to_dict(),
            "recommended_strategy": self.recommended_strategy,
            "streaming_vs_staged_wall_saved_s": self.streaming_vs_staged_wall_saved_s,
            "streaming_vs_staged_disk_saved_bytes": self.streaming_vs_staged_disk_saved_bytes,
            "strategies": [s.to_dict() for s in self.strategies],
        }

    def render_markdown(self) -> str:
        lines = [
            "## Transfer & Heterogeneous-Worker Strategy Comparison",
            "",
            "| Strategy | Wall (s) | Startup (s) | Transfer (s) | GPU Transfer Wait (s) | GPU Occupancy | Duplicate Bytes | Spill Bytes | Est. USD |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for s in self.strategies:
            lines.append(
                f"| `{s.strategy}` | {s.wall_clock_s:.1f} | {s.startup_s:.1f} | {s.transfer_s:.1f} | "
                f"{s.gpu_transfer_wait_s:.1f} | {s.gpu_occupancy * 100:.1f}% | "
                f"{s.duplicate_transfer_bytes:,} | {s.spill_bytes:,} | ${s.estimated_cost_usd:.3f} |"
            )
        lines.extend(
            [
                "",
                f"- Recommended strategy: `{self.recommended_strategy}`",
                f"- Ranged prefetch vs staged wall saved: `{self.streaming_vs_staged_wall_saved_s:.2f}s`",
                f"- Ranged prefetch vs staged scratch spill saved: `{self.streaming_vs_staged_disk_saved_bytes:,}` bytes",
            ]
        )
        return "\n".join(lines)


def compare_transfer_strategies(profile: WorkloadTransferProfile) -> TransferComparisonReport:
    """Quantify streaming vs staged materialization and heterogeneous CPU/GPU worker topologies.

    Accounts explicitly for worker startup, duplicate transfers across workers or
    padded shards, local scratch spill, peak memory, GPU occupancy, and GPU time
    spent waiting on data transfers.
    """
    net_bps = (profile.network_bandwidth_mbps * 1_000_000.0) / 8.0
    disk_bps = (profile.disk_bandwidth_mbps * 1_000_000.0) / 8.0
    inter_bytes = profile.intermediate_bytes if profile.intermediate_bytes > 0 else profile.input_bytes

    input_dl_s = profile.input_bytes / net_bps if profile.input_bytes else 0.0
    inter_upload_s = inter_bytes / net_bps if inter_bytes else 0.0
    inter_dl_s = inter_bytes / net_bps if inter_bytes else 0.0
    local_disk_read_s = inter_bytes / disk_bps if inter_bytes else 0.0
    cpu_s = profile.cpu_prep_seconds
    gpu_s = profile.gpu_compute_seconds
    startup = profile.worker_startup_seconds
    shards = profile.num_shards
    pad_dup = int(inter_bytes * profile.shard_padding_fraction * max(0, shards - 1)) if shards > 1 else 0

    def _occ(compute_s: float, active_s: float) -> float:
        if compute_s <= 0 or active_s <= 0:
            return 0.0
        return round(min(1.0, compute_s / active_s), 4)

    def _usd(cpu_hours_s: float, gpu_hours_s: float) -> float:
        return round((cpu_hours_s / 3600.0) * profile.cpu_hourly_usd + (gpu_hours_s / 3600.0) * profile.gpu_hourly_usd, 4)

    # 1. Full staged materialization on a single worker before sequential CPU prep + GPU.
    staged_wall = startup + input_dl_s + cpu_s + local_disk_read_s + gpu_s
    staged_gpu_wait = input_dl_s + cpu_s + local_disk_read_s if gpu_s > 0 else 0.0
    staged_gpu_active = (staged_wall - startup) if gpu_s > 0 else 0.0
    staged = StrategyMetrics(
        strategy="staged_materialization",
        wall_clock_s=round(staged_wall, 3),
        startup_s=round(startup, 3),
        transfer_s=round(input_dl_s, 3),
        gpu_compute_s=round(gpu_s, 3),
        gpu_transfer_wait_s=round(staged_gpu_wait, 3),
        gpu_occupancy=_occ(gpu_s, staged_gpu_active),
        bytes_transferred=profile.input_bytes,
        duplicate_transfer_bytes=0,
        spill_bytes=profile.input_bytes + inter_bytes + profile.spill_bytes,
        peak_memory_bytes=max(profile.prefetch_buffer_bytes, 64 << 20),
        estimated_cost_usd=_usd(0.0 if gpu_s > 0 else staged_wall, staged_wall if gpu_s > 0 else 0.0),
        notes="Materializes full input locally before starting reset/alignment; highest scratch spill and GPU idle wait.",
    )

    # 2. Version-pinned bounded ranged prefetch overlapping download with CPU prep.
    stream_prep_s = max(input_dl_s, cpu_s)
    stream_wall = startup + stream_prep_s + local_disk_read_s + gpu_s
    stream_gpu_wait = stream_prep_s + local_disk_read_s if gpu_s > 0 else 0.0
    stream_gpu_active = (stream_wall - startup) if gpu_s > 0 else 0.0
    ranged = StrategyMetrics(
        strategy="ranged_prefetch_stream",
        wall_clock_s=round(stream_wall, 3),
        startup_s=round(startup, 3),
        transfer_s=round(input_dl_s, 3),
        gpu_compute_s=round(gpu_s, 3),
        gpu_transfer_wait_s=round(stream_gpu_wait, 3),
        gpu_occupancy=_occ(gpu_s, stream_gpu_active),
        bytes_transferred=profile.input_bytes,
        duplicate_transfer_bytes=0,
        spill_bytes=inter_bytes + profile.spill_bytes,
        peak_memory_bytes=profile.prefetch_buffer_bytes,
        estimated_cost_usd=_usd(0.0 if gpu_s > 0 else stream_wall, stream_wall if gpu_s > 0 else 0.0),
        notes="Overlaps bounded ranged prefetch with sequential consumer; eliminates raw input scratch spill.",
    )

    # 3. Separate CPU preprocessing worker -> object-store handoff -> separate GPU worker.
    cpu_stage_s = startup + max(input_dl_s, cpu_s) + inter_upload_s
    gpu_stage_s = startup + inter_dl_s + gpu_s
    sep_wall = cpu_stage_s + gpu_stage_s
    sep_gpu_wait = inter_dl_s if gpu_s > 0 else 0.0
    sep_gpu_active = (inter_dl_s + gpu_s) if gpu_s > 0 else 0.0
    separate = StrategyMetrics(
        strategy="cpu_prep_feeding_gpu_separate",
        wall_clock_s=round(sep_wall, 3),
        startup_s=round(2.0 * startup, 3),
        transfer_s=round(input_dl_s + inter_upload_s + inter_dl_s, 3),
        gpu_compute_s=round(gpu_s, 3),
        gpu_transfer_wait_s=round(sep_gpu_wait, 3),
        gpu_occupancy=_occ(gpu_s, sep_gpu_active),
        bytes_transferred=profile.input_bytes + 2 * inter_bytes,
        duplicate_transfer_bytes=inter_bytes,
        spill_bytes=inter_bytes + profile.spill_bytes,
        peak_memory_bytes=profile.prefetch_buffer_bytes,
        estimated_cost_usd=_usd(cpu_stage_s, gpu_stage_s if gpu_s > 0 else 0.0),
        notes="Keeps expensive GPU off during CPU prep, but pays second startup and intermediate upload/download.",
    )

    # 4. Overlapped prewarmed separate workers + BAI-sharded GPU fan-out.
    per_shard_bytes = (inter_bytes + pad_dup) / shards
    per_shard_dl_s = per_shard_bytes / net_bps if per_shard_bytes else 0.0
    per_shard_gpu_s = gpu_s / shards
    # Prewarming hides GPU VM startup behind CPU intermediate upload.
    exposed_gpu_startup = max(0.0, startup - inter_upload_s)
    ov_wall = cpu_stage_s + exposed_gpu_startup + per_shard_dl_s + per_shard_gpu_s
    ov_gpu_wait = per_shard_dl_s if gpu_s > 0 else 0.0
    ov_gpu_active_each = (per_shard_dl_s + per_shard_gpu_s) if gpu_s > 0 else 0.0
    overlapped = StrategyMetrics(
        strategy="overlapped_separate_workers",
        wall_clock_s=round(ov_wall, 3),
        startup_s=round(startup + exposed_gpu_startup, 3),
        transfer_s=round(input_dl_s + inter_upload_s + per_shard_dl_s, 3),
        gpu_compute_s=round(gpu_s, 3),
        gpu_transfer_wait_s=round(ov_gpu_wait * shards, 3),
        gpu_occupancy=_occ(per_shard_gpu_s, ov_gpu_active_each),
        bytes_transferred=profile.input_bytes + 2 * inter_bytes + pad_dup,
        duplicate_transfer_bytes=inter_bytes + pad_dup,
        spill_bytes=int(per_shard_bytes) + profile.spill_bytes,
        peak_memory_bytes=profile.prefetch_buffer_bytes,
        estimated_cost_usd=_usd(cpu_stage_s, (exposed_gpu_startup + ov_gpu_active_each) * shards if gpu_s > 0 else 0.0),
        notes="Prewarms sharded GPU workers during CPU upload and slices BAMs via BAI; lowest wall clock at scale.",
    )

    # 5. Bounded same-host reuse: CPU prep and GPU calling share one warm NVMe host (zero network handoff).
    reuse_wall = startup + max(input_dl_s, cpu_s) + profile.same_host_reuse_overhead_s + local_disk_read_s + gpu_s
    reuse_gpu_wait = (max(input_dl_s, cpu_s) + profile.same_host_reuse_overhead_s + local_disk_read_s) if gpu_s > 0 else 0.0
    reuse_gpu_active = (reuse_wall - startup) if gpu_s > 0 else 0.0
    same_host = StrategyMetrics(
        strategy="bounded_same_host_reuse",
        wall_clock_s=round(reuse_wall, 3),
        startup_s=round(startup, 3),
        transfer_s=round(input_dl_s, 3),
        gpu_compute_s=round(gpu_s, 3),
        gpu_transfer_wait_s=round(reuse_gpu_wait, 3),
        gpu_occupancy=_occ(gpu_s, reuse_gpu_active),
        bytes_transferred=profile.input_bytes,
        duplicate_transfer_bytes=0,
        spill_bytes=inter_bytes + profile.spill_bytes,
        peak_memory_bytes=profile.prefetch_buffer_bytes,
        estimated_cost_usd=_usd(0.0 if gpu_s > 0 else reuse_wall, reuse_wall if gpu_s > 0 else 0.0),
        notes="Eliminates duplicate intermediate transfers and second VM startup; best when CPU prep is short relative to GPU compute.",
    )

    strategies = (staged, ranged, separate, overlapped, same_host)
    # Pick lowest wall clock among strategies (breaking ties by cost then duplicate bytes).
    recommended = min(
        strategies,
        key=lambda s: (s.wall_clock_s, s.estimated_cost_usd, s.duplicate_transfer_bytes),
    ).strategy
    wall_saved = round(staged.wall_clock_s - ranged.wall_clock_s, 3)
    disk_saved = staged.spill_bytes - ranged.spill_bytes

    return TransferComparisonReport(
        profile=profile,
        strategies=strategies,
        recommended_strategy=recommended,
        streaming_vs_staged_wall_saved_s=wall_saved,
        streaming_vs_staged_disk_saved_bytes=disk_saved,
    )
