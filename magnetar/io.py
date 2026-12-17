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

"""Unified local & cloud URI parsing (local, S3, GCS, Azure, HTTP/HTTPS, SRA)
and sequencing format detection (BAM, CRAM, FASTQ, VCF, SRA, PDF, tables)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

CLOUD_SCHEMES = frozenset({"s3", "gs", "az", "abfs", "abfss", "http", "https", "ftp"})
SYNCABLE_OUTPUT_SCHEMES = frozenset({"local", "s3", "gs"})
SRA_ACCESSION_RE = re.compile(r"^[SED]RR\d{5,}$")


def expand_sra_accession(uri_or_accession: str) -> str:
    """Expand a bare SRA run accession (e.g. ``SRR8615617``) or ``sra://SRR...``
    to its fast AWS S3 Open Data HTTPS URL."""
    text = str(uri_or_accession or "").strip()
    if text.lower().startswith("sra://"):
        text = text[6:].strip()
    if SRA_ACCESSION_RE.match(text):
        return f"https://sra-pub-run-odp.s3.amazonaws.com/sra/{text}/{text}"
    return text


def detect_file_format(path_or_uri: str) -> str:
    """Classify a sequencing/genomics file format from its path or URI."""
    cleaned = str(path_or_uri or "").strip().split("?", 1)[0].split("#", 1)[0]
    low = cleaned.lower()
    if low.endswith(".bam"):
        return "bam"
    if low.endswith(".cram"):
        return "cram"
    if low.endswith((".fastq.gz", ".fq.gz", ".fastq", ".fq")):
        return "fastq"
    if low.endswith(".sra") or SRA_ACCESSION_RE.match(Path(cleaned).name):
        return "sra"
    if low.endswith((".vcf.gz", ".vcf", ".bcf")):
        return "vcf"
    if low.endswith((".fa", ".fasta", ".fna", ".fa.gz", ".fasta.gz", ".fna.gz")):
        return "fasta"
    if low.endswith((".gtf", ".gtf.gz", ".gff", ".gff3", ".gff3.gz")):
        return "gtf"
    if low.endswith(".pdf"):
        return "pdf"
    if low.endswith((".tsv", ".tsv.gz", ".sf", ".txt", ".tab", ".expression")):
        return "tsv"
    if low.endswith((".csv", ".csv.gz")):
        return "csv"
    if low.endswith(".json"):
        return "json"
    if low.endswith((".yaml", ".yml")):
        return "yaml"
    return "unknown"


@dataclass(frozen=True)
class DataURI:
    """Normalized local or cloud data reference."""

    raw: str
    uri: str
    scheme: str
    bucket: str
    key: str
    filename: str
    file_format: str
    is_remote: bool

    @classmethod
    def parse(cls, value: str) -> DataURI:
        raw = str(value or "").strip()
        if not raw:
            raise ValueError("Data URI or path must be non-empty")
        expanded = expand_sra_accession(raw)
        parsed = urlparse(expanded)
        scheme = (parsed.scheme or "").lower()
        if scheme in CLOUD_SCHEMES:
            bucket = parsed.netloc
            key = parsed.path.lstrip("/")
            filename = Path(parsed.path.rstrip("/")).name
            is_remote = True
        else:
            scheme = "local"
            bucket = ""
            key = str(Path(expanded).expanduser())
            filename = Path(expanded).name
            is_remote = False
        return cls(
            raw=raw,
            uri=expanded,
            scheme=scheme,
            bucket=bucket,
            key=key,
            filename=filename,
            file_format=detect_file_format(expanded),
            is_remote=is_remote,
        )

    @property
    def is_cram(self) -> bool:
        return self.file_format == "cram"

    @property
    def is_alignment(self) -> bool:
        return self.file_format in ("bam", "cram")

    @property
    def index_uri(self) -> str:
        """Default index URI (``.bai`` for BAM, ``.crai`` for CRAM)."""
        if self.file_format == "cram":
            return self.uri + ".crai"
        if self.file_format == "bam":
            return self.uri + ".bai"
        if self.file_format == "vcf" and self.uri.lower().endswith(".gz"):
            return self.uri + ".tbi"
        return ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OutputLocation:
    """Destination for pipeline outputs: local directory, ``s3://``, or ``gs://``."""

    raw: str
    scheme: str
    bucket: str
    prefix: str
    local_staging_dir: str

    @classmethod
    def parse(cls, value: str, *, local_staging_dir: str | Path | None = None) -> OutputLocation:
        raw = str(value or "").strip().rstrip("/")
        if not raw:
            raise ValueError("Output location must be non-empty")
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "").lower()
        if scheme in ("s3", "gs"):
            if not parsed.netloc:
                raise ValueError(f"Cloud output URI {raw!r} is missing a bucket name")
            staging = (
                str(Path(local_staging_dir).expanduser().resolve())
                if local_staging_dir is not None
                else str((Path.cwd() / "magnetar_staging" / Path(parsed.path.strip("/") or parsed.netloc).name).resolve())
            )
            return cls(
                raw=raw,
                scheme=scheme,
                bucket=parsed.netloc,
                prefix=parsed.path.lstrip("/"),
                local_staging_dir=staging,
            )
        if scheme and scheme != "file":
            raise ValueError(
                f"Unsupported output scheme {scheme!r} in {raw!r}; use a local path, s3://..., or gs://..."
            )
        local_path = parsed.path if scheme == "file" else raw
        resolved = str(Path(local_path).expanduser().resolve())
        return cls(
            raw=resolved,
            scheme="local",
            bucket="",
            prefix="",
            local_staging_dir=resolved,
        )

    @property
    def is_cloud(self) -> bool:
        return self.scheme in ("s3", "gs")

    @property
    def cloud_uri(self) -> str | None:
        return self.raw if self.is_cloud else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
