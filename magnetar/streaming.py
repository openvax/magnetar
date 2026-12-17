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

"""Streaming cloud download helpers (POSIX FIFOs / pipes) for ``magnetar``.

Allows single-pass aligners and quantifiers (``minibwa``, ``bwa-mem2``,
``minimap2``, ``chopper``, ``piscem``, ``kallisto``, ``salmon``, ``oarfish``)
to start aligning/quantifying from ``s3://``, ``gs://``, and ``https://`` URIs
on byte 1 without waiting for full local download or consuming 100s of GB of
scratch FASTQ disk space. Tools requiring multi-pass or random-access reads
(``star`` 2-pass, ``hifiasm``, ``parabricks`` GPU, ``isoseq``) cleanly fall
back to local staging with an explicit explanation logged in the manifest.
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import tempfile
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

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

RANDOM_ACCESS_TOOL_REASONS: dict[str, str] = {
    "star": "STAR 2-pass alignment scans FASTQs twice and requires seekable local files.",
    "star-fusion": "STAR-Fusion runs multi-pass chimeric extraction requiring local files.",
    "hifiasm": "hifiasm runs multi-pass all-vs-all error correction over the full read set.",
    "parabricks": "Clara Parabricks GPU fq2bam/minimap2 expects local NVMe files for maximum GPU saturation.",
    "isoseq": "PacBio isoseq demux/correct performs multi-pass clustering over local BAM files.",
}


def can_stream_uri(uri: str | None) -> bool:
    """Return True when ``uri`` is a remote object/HTTP URI suitable for streaming."""
    if not uri:
        return False
    low = str(uri).strip().lower()
    return low.startswith(("s3://", "gs://", "https://", "http://"))


def build_stream_shell_cmd(uri: str) -> str:
    """Build a POSIX shell command streaming ``uri`` raw bytes to stdout."""
    q = shlex.quote(uri)
    low = uri.strip().lower()
    if low.startswith("s3://"):
        return f"aws s3 cp {q} -"
    if low.startswith("gs://"):
        return f"if command -v gcloud >/dev/null 2>&1; then gcloud storage cat {q}; else gsutil cat {q}; fi"
    if low.startswith(("http://", "https://")):
        return f"curl -fsSL {q}"
    raise ValueError(f"URI {uri!r} is not a remote streamable scheme (s3://, gs://, http(s)://).")


def build_stream_argv(uri: str) -> list[str]:
    """Build an argv list streaming ``uri`` raw bytes to stdout (no shell required for S3/HTTP)."""
    low = uri.strip().lower()
    if low.startswith("s3://"):
        return ["aws", "s3", "cp", uri, "-"]
    if low.startswith("gs://"):
        if shutil.which("gcloud"):
            return ["gcloud", "storage", "cat", uri]
        return ["gsutil", "cat", uri]
    if low.startswith(("http://", "https://")):
        return ["curl", "-fsSL", uri]
    raise ValueError(f"URI {uri!r} is not a remote streamable scheme (s3://, gs://, http(s)://).")


@dataclass(frozen=True)
class StreamingInputPlan:
    """Transparent decision describing whether a stage streams or stages inputs locally."""

    tool: str
    mode: str  # "stream_fifo" | "local_direct" | "staged_download"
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
    stream_cmd_override: Sequence[str] | None = None,
) -> Generator[Path, None, None]:
    """Context manager streaming a remote URI through a POSIX FIFO with strict exit verification.

    If the upstream cloud stream exits non-zero (e.g. network reset or 403),
    raises ``RuntimeError`` on exit so truncated reads never silently pass as valid BAMs.
    """
    if not can_stream_uri(uri) and stream_cmd_override is None:
        yield Path(uri)
        return

    base = work_dir or Path(tempfile.gettempdir())
    base.mkdir(parents=True, exist_ok=True)
    fifo_dir = Path(tempfile.mkdtemp(prefix="magnetar_fifo_", dir=str(base)))
    ext = suffix or (".fq.gz" if uri.lower().endswith(".gz") else ".fq")
    fifo_path = fifo_dir / f"stream{ext}"
    os.mkfifo(fifo_path)

    cmd = list(stream_cmd_override) if stream_cmd_override is not None else build_stream_argv(uri)
    err_log = fifo_dir / "streamer.stderr.log"
    # Spawn a detached writer using bash redirection so opening the FIFO doesn't block parent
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
            if consumer_exc is None and rc != 0:
                raise RuntimeError(
                    f"Streaming download failed (exit {rc}) for {uri}: {stderr_txt or shlex.join(cmd)}"
                )
