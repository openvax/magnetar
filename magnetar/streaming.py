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
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .io import resolve_s3_endpoint_url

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
}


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
