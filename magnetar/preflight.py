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

"""Pattern resolution (brace ranges + local/cloud globs) and preflight sanity checks for ``magnetar``.

Catches expensive failure modes *before* launching cloud/Slurm compute:
- Deterministic brace-range expansion (``L{001..024}``, ``{L001,L002}`` — works offline & on ``https://*.r2.dev``)
- Local & cloud glob expansion (``*``, ``?``, ``[...]``) with ``Undetermined_*`` exclusion & strict R1<->R2 lockstep check
- File presence, non-empty size, gzip/CRAM magic, and BGZF EOF truncation verification
- Pure-Python BAM header inspection (plus optional ``samtools view -H`` for CRAM) checking:
  - uBAM accidentally declared as aligned ``bam:`` (0 ``@SQ`` contigs)
  - Reference build & contig-naming compatibility (GRCh38 vs GRCh37 vs T2T-CHM13, ``chr1`` vs ``1``)
  - Explicit realignment permission gate (``realign: true`` + ``--allow-realign``)
"""

from __future__ import annotations

import contextlib
import fnmatch
import glob
import gzip
import io
import json
import re
import shutil
import struct
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .io import DataURI, resolve_s3_endpoint_url
from .manifest import AssayInput, PatientManifest

PREFLIGHT_REPORT_SCHEMA = "magnetar.preflight_report.v1"

# Standard 28-byte empty BGZF EOF block present at the end of every complete BAM / bgzipped VCF
_BGZF_EOF_BLOCK = bytes.fromhex(
    "1f8b08040000000000ff0600424302001b0003000000000000000000"
)
_GZIP_MAGIC = b"\x1f\x8b"
_CRAM_MAGIC = b"CRAM"

_BRACE_RE = re.compile(r"\{([^{}]+)\}")
_INT_RANGE_RE = re.compile(r"^(\d+)\.\.(\d+)(?:\.\.(\d+))?$")
_GLOB_CHARS = frozenset("*?[")

# Canonical chr1 / chr2 / chr17 lengths distinguishing human genome builds cleanly
_BUILD_CONTIG_SIGNATURES: dict[str, dict[str, int]] = {
    "GRCh38": {"1": 248956422, "2": 242193529, "17": 83257441},
    "GRCh37": {"1": 249250621, "2": 243199373, "17": 81195210},
    "T2T-CHM13": {"1": 248387328, "2": 242696752, "17": 84276897},
}

# Read-pair mate token normalization for strict R1 <-> R2 lockstep checks
_R1_TOKEN_RE = re.compile(r"(^|[._-])R?1([._-]|$)", re.IGNORECASE)
_R2_TOKEN_RE = re.compile(r"(^|[._-])R?2([._-]|$)", re.IGNORECASE)

UriLister = Callable[[str], Sequence[str]]


def has_brace_pattern(uri: str) -> bool:
    """Return True if ``uri`` contains a brace expansion expression like ``L{001..024}`` or ``{a,b}``."""
    match = _BRACE_RE.search(str(uri or ""))
    if not match:
        return False
    inner = match.group(1)
    return ".." in inner or "," in inner


def has_glob_wildcard(uri: str) -> bool:
    """Return True if ``uri`` contains POSIX glob wildcard characters (``*``, ``?``, ``[``)."""
    return any(ch in str(uri or "") for ch in _GLOB_CHARS)


def expand_brace_pattern(pattern: str, *, max_expansion: int = 1000) -> list[str]:
    """Deterministically expand brace ranges (``L{001..024}``) and lists (``{L001,L002}``) offline."""
    text = str(pattern or "").strip()
    if not text:
        return []

    results = [text]
    while True:
        next_results: list[str] = []
        expanded_any = False
        for item in results:
            m = _BRACE_RE.search(item)
            if not m:
                next_results.append(item)
                continue
            inner = m.group(1)
            rm = _INT_RANGE_RE.match(inner)
            if rm:
                start_s, end_s, step_s = rm.group(1), rm.group(2), rm.group(3)
                start_i, end_i = int(start_s), int(end_s)
                step_i = int(step_s) if step_s else 1
                if step_i <= 0:
                    raise ValueError(f"Invalid brace step <= 0 in pattern {pattern!r}")
                width = max(len(start_s), len(end_s)) if (start_s.startswith("0") or end_s.startswith("0")) else 0
                seq = range(start_i, end_i + 1, step_i) if start_i <= end_i else range(start_i, end_i - 1, -step_i)
                tokens = [f"{v:0{width}d}" if width else str(v) for v in seq]
                expanded_any = True
            elif "," in inner:
                tokens = [tok.strip() for tok in inner.split(",")]
                expanded_any = True
            else:
                next_results.append(item)
                continue

            prefix = item[: m.start()]
            suffix = item[m.end() :]
            for tok in tokens:
                next_results.append(f"{prefix}{tok}{suffix}")
                if len(next_results) > max_expansion:
                    raise ValueError(
                        f"Brace expansion of {pattern!r} exceeded safety limit of {max_expansion} URIs."
                    )
        results = next_results
        if not expanded_any:
            break
    return results


def _default_cloud_list(pattern: str) -> list[str]:
    """List matching local or cloud (``gs://``, ``s3://``, ``r2://``) URIs for a glob pattern."""
    parsed = DataURI.parse(pattern)
    if not parsed.is_remote:
        expanded_path = str(Path(pattern).expanduser())
        return sorted(glob.glob(expanded_path))

    if parsed.scheme in ("http", "https", "ftp"):
        raise ValueError(
            f"HTTP/HTTPS URLs cannot be glob-listed ({pattern!r}); use deterministic brace ranges "
            "(e.g. L{001..024}) or an r2:// / gs:// / s3:// mirror."
        )

    if parsed.scheme == "gs":
        if shutil.which("gcloud"):
            cmd = ["gcloud", "storage", "ls", pattern]
        elif shutil.which("gsutil"):
            cmd = ["gsutil", "ls", pattern]
        else:
            raise FileNotFoundError(
                f"Expanding gs:// glob {pattern!r} requires `gcloud` or `gsutil` on PATH."
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"GCS glob listing failed for {pattern!r}: {proc.stderr.strip()}")
        return sorted(line.strip() for line in proc.stdout.splitlines() if line.strip() and not line.strip().endswith("/"))

    if parsed.scheme in ("s3", "r2"):
        if not shutil.which("aws"):
            raise FileNotFoundError(f"Expanding {parsed.scheme}:// glob {pattern!r} requires `aws` CLI on PATH.")
        # Split prefix up to the directory containing the first glob wildcard
        url = urlparse(pattern)
        bucket = url.netloc
        key_pat = url.path.lstrip("/")
        first_wc = min((i for i, ch in enumerate(key_pat) if ch in _GLOB_CHARS), default=len(key_pat))
        prefix = key_pat[:first_wc]
        prefix = prefix.rsplit("/", 1)[0] + "/" if "/" in prefix else ""
        cmd = ["aws"]
        endpoint = resolve_s3_endpoint_url(pattern)
        if endpoint:
            cmd.extend(["--endpoint-url", endpoint])
        elif parsed.scheme == "r2":
            raise ValueError(
                f"Expanding Cloudflare R2 glob {pattern!r} requires MAGNETAR_R2_ENDPOINT_URL or CLOUDFLARE_ACCOUNT_ID."
            )
        cmd.extend(["s3", "ls", f"s3://{bucket}/{prefix}", "--recursive"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"S3/R2 glob listing failed for {pattern!r}: {proc.stderr.strip()}")
        matched: list[str] = []
        for line in proc.stdout.splitlines():
            parts = line.strip().split(None, 3)
            if len(parts) < 4:
                continue
            obj_key = parts[3]
            if fnmatch.fnmatchcase(obj_key, key_pat):
                matched.append(f"{parsed.scheme}://{bucket}/{obj_key}")
        return sorted(matched)

    raise ValueError(f"Glob listing is not supported for URI scheme {parsed.scheme!r} ({pattern!r}).")


def expand_uri_pattern(
    pattern: str,
    *,
    lister: UriLister | None = None,
    include_undetermined: bool = False,
) -> list[str]:
    """Expand brace ranges and optional local/cloud globs into a sorted list of concrete URIs."""
    brace_items = expand_brace_pattern(pattern)
    list_fn = lister or _default_cloud_list
    pattern_mentions_undet = "undetermined" in pattern.lower()

    resolved: list[str] = []
    for item in brace_items:
        if has_glob_wildcard(item):
            matches = list(list_fn(item))
            if not include_undetermined and not pattern_mentions_undet:
                matches = [
                    u for u in matches
                    if not Path(urlparse(u).path if "://" in u else u).name.lower().startswith("undetermined")
                ]
            if not matches:
                raise ValueError(f"Glob pattern matched 0 files: {item!r}")
            resolved.extend(sorted(matches))
        else:
            resolved.append(item)
    return list(dict.fromkeys(resolved))


def _canonical_pair_key(uri: str, mate: int) -> str:
    """Strip the R1/R2 read-mate token from a filename to compare paired reads 1-to-1."""
    name = Path(urlparse(uri).path if "://" in uri else uri).name
    rx = _R1_TOKEN_RE if mate == 1 else _R2_TOKEN_RE
    # Replace the LAST mate marker occurrence in case a sample ID contains '1' or '2'
    matches = list(rx.finditer(name))
    if not matches:
        return name
    m = matches[-1]
    return f"{name[:m.start()]}{m.group(1)}<MATE>{m.group(2)}{name[m.end():]}"


def validate_paired_read_lockstep(
    r1_uris: Sequence[str],
    r2_uris: Sequence[str],
    *,
    assay_id: str,
) -> None:
    """Verify paired R1 and R2 URI lists have identical length and match 1-to-1 per lane/file."""
    if not r2_uris:
        return
    if len(r1_uris) != len(r2_uris):
        raise ValueError(
            f"Assay {assay_id!r} R1/R2 file count mismatch: {len(r1_uris)} R1 files vs {len(r2_uris)} R2 files."
        )
    for idx, (u1, u2) in enumerate(zip(r1_uris, r2_uris, strict=True), start=1):
        k1 = _canonical_pair_key(u1, 1)
        k2 = _canonical_pair_key(u2, 2)
        if k1 != k2:
            raise ValueError(
                f"Assay {assay_id!r} R1/R2 pairing mismatch at index {idx}: {u1!r} does not match {u2!r}."
            )


@dataclass(frozen=True)
class ResolvedManifestResult:
    """Frozen manifest with all brace ranges and wildcards expanded into concrete URIs."""

    manifest: PatientManifest
    expanded_fields: dict[str, int] = field(default_factory=dict)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "patient_id": self.manifest.patient_id,
            "expanded_fields": dict(self.expanded_fields),
            "warnings": list(self.warnings),
            "manifest": self.manifest.to_dict(),
        }


def resolve_manifest_patterns(
    manifest: PatientManifest,
    *,
    lister: UriLister | None = None,
    include_undetermined: bool = False,
) -> ResolvedManifestResult:
    """Expand brace ranges & globs across every assay in ``manifest``, enforce R1<->R2 lockstep,
    and return a frozen concrete :class:`PatientManifest` suitable for run provenance."""
    expanded_counts: dict[str, int] = {}
    warnings: list[str] = []
    new_assays: list[AssayInput] = []

    def _expand_seq(uris: Sequence[str], label: str) -> list[str]:
        out: list[str] = []
        had_pat = False
        for u in uris:
            if has_brace_pattern(u) or has_glob_wildcard(u):
                had_pat = True
                out.extend(expand_uri_pattern(u, lister=lister, include_undetermined=include_undetermined))
            else:
                out.append(u)
        dedup = list(dict.fromkeys(out))
        if had_pat:
            expanded_counts[label] = len(dedup)
        return dedup

    for a in manifest.assays:
        r1 = _expand_seq(a.all_fastq_1, f"{a.assay_id}.r1")
        r2 = _expand_seq(a.all_fastq_2, f"{a.assay_id}.r2")
        bams = _expand_seq(a.all_bams, f"{a.assay_id}.bam")
        ubams = _expand_seq(a.all_ubams, f"{a.assay_id}.ubam")
        validate_paired_read_lockstep(r1, r2, assay_id=a.assay_id)
        new_assays.append(
            AssayInput(
                assay_id=a.assay_id,
                platform=a.platform,
                assay_type=a.assay_type,
                role=a.role,
                specimen_id=a.specimen_id,
                aliquot_id=a.aliquot_id,
                specimen_type=a.specimen_type,
                site=a.site,
                timepoint=a.timepoint,
                collection_order=a.collection_order,
                fraction=a.fraction,
                library_id=a.library_id,
                source_run_id=a.source_run_id,
                matched_normal_id=a.matched_normal_id,
                cancer_type=a.cancer_type,
                tumor_purity=a.tumor_purity,
                fastq_1=r1[0] if r1 else None,
                fastq_2=r2[0] if r2 else None,
                bam=bams[0] if bams else None,
                ubam=ubams[0] if ubams else None,
                additional_fastq_1=tuple(r1[1:]),
                additional_fastq_2=tuple(r2[1:]),
                additional_bams=tuple(bams[1:]),
                additional_ubams=tuple(ubams[1:]),
                realign=a.realign,
                reference_build=a.reference_build,
                sra_url=a.sra_url,
                vdj_dir=a.vdj_dir,
                gex_dir=a.gex_dir,
                tcr_context=a.tcr_context,
                chemistry=a.chemistry,
                target_bed=a.target_bed,
                barcode_whitelist=a.barcode_whitelist,
                mirrors=dict(a.mirrors),
                notes=a.notes,
            )
        )

    frozen = PatientManifest(
        patient_id=manifest.patient_id,
        species=manifest.species,
        genome_build=manifest.genome_build,
        cancer_type=manifest.cancer_type,
        sex=manifest.sex,
        specimen_type=manifest.specimen_type,
        assays=tuple(new_assays),
        storage_mirrors=dict(manifest.storage_mirrors),
        reference_fasta=manifest.reference_fasta,
        transcriptome_fasta=manifest.transcriptome_fasta,
        annotation_gtf=manifest.annotation_gtf,
        star_index=manifest.star_index,
        snp_panel_vcf=manifest.snp_panel_vcf,
        fingerprint_panel_vcf=manifest.fingerprint_panel_vcf,
        simpleaf_index=manifest.simpleaf_index,
        vdj_reference=manifest.vdj_reference,
        truth_somatic_vcf=manifest.truth_somatic_vcf,
        truth_sv_vcf=manifest.truth_sv_vcf,
        truth_regions_bed=manifest.truth_regions_bed,
        existing_vcf=manifest.existing_vcf,
        existing_sv_vcf=manifest.existing_sv_vcf,
        existing_germline_vcf=manifest.existing_germline_vcf,
        existing_fusions=manifest.existing_fusions,
        existing_mhc_alleles=manifest.existing_mhc_alleles,
        existing_mhc_status=manifest.existing_mhc_status,
        existing_gene_expression=manifest.existing_gene_expression,
        existing_clonality_input=manifest.existing_clonality_input,
        existing_cn_segments=manifest.existing_cn_segments,
        existing_purity_evidence=manifest.existing_purity_evidence,
        tumor_purity=manifest.tumor_purity,
        allow_rna_purity_proxy=manifest.allow_rna_purity_proxy,
    )
    return ResolvedManifestResult(manifest=frozen, expanded_fields=expanded_counts, warnings=tuple(warnings))


@dataclass(frozen=True)
class AlignmentHeaderSummary:
    """Parsed SAM/BAM/CRAM header summary used for preflight build & uBAM sanity checks."""

    contigs: dict[str, int] = field(default_factory=dict)
    read_groups: tuple[str, ...] = field(default_factory=tuple)
    programs: tuple[str, ...] = field(default_factory=tuple)
    sort_order: str | None = None

    @property
    def is_unaligned(self) -> bool:
        return len(self.contigs) == 0

    @property
    def has_chr_prefix(self) -> bool | None:
        if not self.contigs:
            return None
        for name in ("chr1", "chr2", "chr17", "1", "2", "17"):
            if name in self.contigs:
                return name.startswith("chr")
        first = next(iter(self.contigs))
        return first.startswith("chr")

    @property
    def inferred_genome_build(self) -> str | None:
        if not self.contigs:
            return None
        norm = {k.removeprefix("chr"): v for k, v in self.contigs.items()}
        for build, sig in _BUILD_CONTIG_SIGNATURES.items():
            matched = [norm.get(chrom) == length for chrom, length in sig.items() if chrom in norm]
            if matched and all(matched):
                return build
        return None


def parse_sam_header_text(header_text: str) -> AlignmentHeaderSummary:
    """Parse ``@HD``, ``@SQ``, ``@RG``, and ``@PG`` lines from SAM header text."""
    contigs: dict[str, int] = {}
    rgs: list[str] = []
    pgs: list[str] = []
    sort_order: str | None = None
    for raw_line in header_text.splitlines():
        line = raw_line.strip()
        if not line.startswith("@"):
            continue
        fields = line.split("\t")
        tag = fields[0]
        kv: dict[str, str] = {}
        for tok in fields[1:]:
            if ":" in tok:
                k, v = tok.split(":", 1)
                kv[k] = v
        if tag == "@HD" and "SO" in kv:
            sort_order = kv["SO"]
        elif tag == "@SQ" and "SN" in kv and "LN" in kv:
            with contextlib.suppress(ValueError):
                contigs[kv["SN"]] = int(kv["LN"])
        elif tag == "@RG" and "ID" in kv:
            rgs.append(kv["ID"])
        elif tag == "@PG" and "ID" in kv:
            pgs.append(kv["ID"])
    return AlignmentHeaderSummary(
        contigs=contigs,
        read_groups=tuple(rgs),
        programs=tuple(pgs),
        sort_order=sort_order,
    )


def read_bam_header_text(path: str | Path) -> str:
    """Read the SAM header text from a local BAM file using pure Python stdlib (zero samtools required)."""
    return _bam_text(Path(path), str(path))


def _bam_text(source: Path | io.BytesIO, path: str) -> str:
    with gzip.open(source, "rb") as gz:
        magic = gz.read(4)
        if magic != b"BAM\x01":
            raise ValueError(f"{path} is not a valid BAM file (missing BAM\\x01 magic; got {magic!r})")
        len_bytes = gz.read(4)
        if len(len_bytes) < 4:
            raise ValueError(f"{path} has a truncated BAM header length field.")
        l_text = struct.unpack("<i", len_bytes)[0]
        if l_text < 0 or l_text > 64 * 1024 * 1024:
            raise ValueError(f"{path} has an invalid BAM header text length: {l_text}")
        raw_text = gz.read(l_text)
        if len(raw_text) < l_text:
            raise ValueError(f"{path} has a truncated BAM header text block.")
        return raw_text.decode("utf-8", errors="replace").rstrip("\x00")


def read_alignment_header(
    uri_or_path: str,
    *,
    reference_fasta: str | None = None,
) -> AlignmentHeaderSummary | None:
    """Inspect SAM/BAM/CRAM header metadata (pure Python for local BAM; ``samtools view -H`` for CRAM/remote)."""
    parsed = DataURI.parse(uri_or_path)
    if not parsed.is_remote and parsed.file_format == "bam":
        return parse_sam_header_text(read_bam_header_text(parsed.key))
    if parsed.uri.startswith("gs://") and parsed.file_format == "bam" and shutil.which("gcloud"):
        # A local samtools build may lack GCS support. Use the same credentials as the size check.
        try:
            result = subprocess.run(
                ["gcloud", "storage", "cat", "-r", "0-4194303", parsed.uri],
                capture_output=True, timeout=20, check=True,
            )
            return parse_sam_header_text(_bam_text(io.BytesIO(result.stdout), "GCS object"))
        except (subprocess.SubprocessError, EOFError, OSError):
            pass  # Very large headers may require the native reader.
    if shutil.which("samtools") and parsed.file_format in ("bam", "cram"):
        cmd = ["samtools", "view", "-H"]
        if parsed.is_cram and reference_fasta:
            cmd.extend(["-T", reference_fasta])
        cmd.append(parsed.uri if parsed.is_remote else parsed.key)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=20)
        except subprocess.TimeoutExpired:
            return None
        if proc.returncode == 0 and proc.stdout.strip():
            return parse_sam_header_text(proc.stdout)
    return None


def check_local_file_integrity(path: Path) -> tuple[str | None, str | None]:
    """Check presence, non-zero size, magic bytes, and BGZF EOF block on a local genomics file.

    Returns ``(error_code, message)`` or ``(None, None)`` when healthy.
    """
    if not path.exists():
        return "MISSING_FILE", f"Input file does not exist: {path}"
    if path.is_dir():
        return None, None
    size = path.stat().st_size
    if size == 0:
        return "EMPTY_FILE", f"Input file is 0 bytes (empty/failed transfer?): {path}"

    low = path.name.lower()
    with path.open("rb") as fh:
        head = fh.read(4)
        if low.endswith(".cram"):
            if head != _CRAM_MAGIC:
                return "CORRUPT_CRAM", f"CRAM file missing 'CRAM' magic header: {path}"
            return None, None
        if low.endswith((".bam", ".ubam")):
            if head[:2] != _GZIP_MAGIC:
                return "CORRUPT_BAM", f"BAM file is not BGZF/gzip compressed: {path}"
            if size >= len(_BGZF_EOF_BLOCK):
                fh.seek(-len(_BGZF_EOF_BLOCK), io.SEEK_END)
                tail = fh.read(len(_BGZF_EOF_BLOCK))
                if tail != _BGZF_EOF_BLOCK:
                    return (
                        "TRUNCATED_BGZF",
                        f"BAM file is missing the standard 28-byte BGZF EOF marker (likely truncated transfer): {path}",
                    )
            return None, None
        if low.endswith((".fq.gz", ".fastq.gz", ".vcf.gz")) and head[:2] != _GZIP_MAGIC:
            return "CORRUPT_GZIP", f"Gzipped file missing gzip magic bytes (0x1f 0x8b): {path}"
    return None, None


def _read_fai_contigs(ref_fasta: str | None) -> dict[str, int] | None:
    if not ref_fasta:
        return None
    parsed = DataURI.parse(ref_fasta)
    if parsed.is_remote:
        return None
    fai = Path(parsed.key + ".fai")
    if not fai.is_file():
        return None
    out: dict[str, int] = {}
    for line in fai.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            with contextlib.suppress(ValueError):
                out[parts[0]] = int(parts[1])
    return out or None


@dataclass(frozen=True)
class PreflightFinding:
    """One actionable preflight diagnostic (``info``, ``warning``, or ``error``)."""

    severity: str
    code: str
    assay_id: str | None
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PreflightReport:
    """Structured preflight sanity report emitted before submitting cloud/HPC jobs."""

    patient_id: str
    genome_build: str
    resolved_manifest: PatientManifest
    findings: tuple[PreflightFinding, ...] = field(default_factory=tuple)
    expanded_fields: dict[str, int] = field(default_factory=dict)
    checked_files: int = 0
    remote_files_checked: int = 0
    headers_checked: int = 0
    skipped_checks: int = 0

    @property
    def errors(self) -> tuple[PreflightFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "error")

    @property
    def warnings(self) -> tuple[PreflightFinding, ...]:
        return tuple(f for f in self.findings if f.severity == "warning")

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": PREFLIGHT_REPORT_SCHEMA,
            "patient_id": self.patient_id,
            "genome_build": self.genome_build,
            "ok": self.ok,
            "checked_files": self.checked_files,
            "remote_files_checked": self.remote_files_checked,
            "headers_checked": self.headers_checked,
            "skipped_checks": self.skipped_checks,
            "expanded_fields": dict(self.expanded_fields),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "findings": [f.to_dict() for f in self.findings],
        }

    def render_markdown(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        lines = [
            f"# Magnetar Preflight Report: `{self.patient_id}` ({status})",
            "",
            f"- Target reference build: `{self.genome_build}`",
            f"- Local file checks: `{self.checked_files}`",
            f"- Remote objects verified: `{self.remote_files_checked}`",
            f"- Headers read: `{self.headers_checked}`",
            f"- Skipped checks: `{self.skipped_checks}`",
            f"- Errors: `{len(self.errors)}` | Warnings: `{len(self.warnings)}`",
        ]
        if self.expanded_fields:
            lines.append(
                "- Pattern expansions: "
                + ", ".join(f"`{k}` -> {v} files" for k, v in sorted(self.expanded_fields.items()))
            )
        lines.append("")
        for f in self.findings:
            scope = f"[{f.assay_id}] " if f.assay_id else ""
            lines.append(f"- **{f.severity.upper()}** `{f.code}` {scope}{f.message}")
        return "\n".join(lines) + "\n"


def _remote_size(uri: str) -> int | None:
    # Isolate optional providers and impose a deadline even on credential discovery.
    import sys

    if uri.startswith("gs://") and shutil.which("gcloud"):
        cmd = ["gcloud", "storage", "objects", "describe", uri, "--format=json(size)"]
    else:
        probe = ("import json,sys; from runplz import storage; "
                 "print(json.dumps({'size':storage.ref(sys.stdin.read()).stat().size}))")
        cmd = [sys.executable, "-c", probe]
    result = subprocess.run(cmd, input=uri, capture_output=True, text=True, timeout=20, check=True)
    size = json.loads(result.stdout).get("size")
    return int(size) if size is not None else None


def run_preflight_checks(
    manifest: PatientManifest,
    *,
    allow_realign: bool = False,
    check_local_files: bool = True,
    check_headers: bool = True,
    strict: bool = False,
    remote_size: Callable[[str], int | None] | None = None,
    resolve_patterns: bool = True,
    lister: UriLister | None = None,
    header_reader: Callable[[str], AlignmentHeaderSummary | None] | None = None,
) -> PreflightReport:
    """Run comprehensive preflight checks on a :class:`PatientManifest` before compute launch.

    1. Expands brace ranges & globs and enforces strict R1<->R2 paired-read lockstep.
    2. Checks local file presence, non-empty size, gzip/CRAM magic, and BGZF EOF integrity.
    3. Inspects BAM/CRAM headers (or declared ``reference_build``) for:
       - uBAM accidentally placed in ``bam:`` (0 ``@SQ`` contigs)
       - Aligned BAM accidentally placed in ``ubam:``
       - Reference genome build & ``chr``-prefix mismatches against target ``genome_build`` / ``.fai``
       - Explicit realignment permission gate (``realign: true`` requires ``allow_realign=True``)
    """
    findings: list[PreflightFinding] = []
    expanded_fields: dict[str, int] = {}

    if resolve_patterns:
        try:
            res = resolve_manifest_patterns(manifest, lister=lister)
            manifest = res.manifest
            expanded_fields = dict(res.expanded_fields)
            for label, count in sorted(expanded_fields.items()):
                findings.append(
                    PreflightFinding(
                        severity="info",
                        code="PATTERN_EXPANDED",
                        assay_id=label.split(".", 1)[0],
                        message=f"Expanded {label} pattern to {count} concrete file(s).",
                        details={"count": count},
                    )
                )
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            findings.append(
                PreflightFinding(
                    severity="error",
                    code="PATTERN_RESOLUTION_FAILED",
                    assay_id=None,
                    message=str(exc),
                )
            )
            return PreflightReport(
                patient_id=manifest.patient_id,
                genome_build=manifest.genome_build,
                resolved_manifest=manifest,
                findings=tuple(findings),
            )

    ref_fai = _read_fai_contigs(manifest.reference_fasta)
    ref_has_chr = (
        any(k.startswith("chr") for k in ref_fai) if ref_fai else None
    )
    checked_files = remote_checked = headers_checked = skipped = 0
    if strict and (not check_headers or not check_local_files):
        raise ValueError("Strict preflight requires file and header checks")

    def _remote(uri: str, assay_id: str | None) -> None:
        nonlocal remote_checked, skipped
        if not strict and remote_size is None:
            skipped += 1
            findings.append(PreflightFinding("info", "REMOTE_METADATA_SKIPPED", assay_id,
                                              "Remote metadata was not requested. Use --strict to verify it."))
            return
        try:
            size = (remote_size or _remote_size)(uri)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
            size = None
        if type(size) is not int or size < 1:
            findings.append(PreflightFinding("error", "REMOTE_UNVERIFIED", assay_id,
                                              "Remote file is missing, empty, inaccessible or timed out."))
        else:
            remote_checked += 1

    def _inspect_header(uri: str, assay_id: str) -> AlignmentHeaderSummary | None:
        nonlocal headers_checked, skipped
        if header_reader:
            result = header_reader(uri)
        elif DataURI.parse(uri).is_remote and not strict:
            result = None
        else:
            result = read_alignment_header(uri, reference_fasta=manifest.reference_fasta)
        if result is None:
            skipped += 1
            findings.append(PreflightFinding("error" if strict else "warning", "HEADER_UNVERIFIED", assay_id,
                "No header read. Check samtools, file access and the alignment format."))
        else:
            headers_checked += 1
        return result

    for ref in (manifest.reference_fasta, manifest.annotation_gtf, manifest.transcriptome_fasta):
        if not ref:
            continue
        ref_uri = DataURI.parse(ref)
        if ref_uri.is_remote:
            _remote(ref, None)
        elif check_local_files:
            checked_files += 1
            err_code, err_msg = check_local_file_integrity(Path(ref_uri.key))
            if err_code and err_msg:
                findings.append(PreflightFinding("error", err_code, None, err_msg))

    for a in manifest.assays:
        # Enforce R1<->R2 lockstep even when resolve_patterns=False
        try:
            validate_paired_read_lockstep(a.all_fastq_1, a.all_fastq_2, assay_id=a.assay_id)
        except ValueError as exc:
            findings.append(PreflightFinding("error", "PAIRED_READ_MISMATCH", a.assay_id, str(exc)))

        # Require explicit permission when realigning an already-aligned BAM/CRAM
        if a.realign and not allow_realign:
            findings.append(
                PreflightFinding(
                    severity="error",
                    code="REALIGN_PERMISSION_REQUIRED",
                    assay_id=a.assay_id,
                    message=(
                        f"Assay {a.assay_id!r} requests realignment of existing aligned BAM/CRAM (`realign: true`). "
                        "Re-pass with `--allow-realign` / `allow_realign=True` to confirm this expensive step."
                    ),
                )
            )

        # CRAM requires a reference FASTA
        if a.has_cram and not manifest.reference_fasta:
            findings.append(
                PreflightFinding(
                    severity="error",
                    code="CRAM_MISSING_REFERENCE",
                    assay_id=a.assay_id,
                    message=(
                        f"Assay {a.assay_id!r} provides CRAM input without `reference.genome` (`reference_fasta`). "
                        "CRAM decoding requires the exact matching reference FASTA."
                    ),
                )
            )

        # Declared reference_build mismatch check (works even offline / for remote URIs!)
        if a.bam and a.reference_build and a.reference_build != manifest.genome_build:
            if a.realign and allow_realign:
                findings.append(
                    PreflightFinding(
                        severity="warning",
                        code="REFERENCE_BUILD_REALIGN_CONFIRMED",
                        assay_id=a.assay_id,
                        message=(
                            f"Assay {a.assay_id!r} is aligned to {a.reference_build} (target={manifest.genome_build}); "
                            "explicitly authorized to realign (`realign: true` + `--allow-realign`)."
                        ),
                    )
                )
            else:
                findings.append(
                    PreflightFinding(
                        severity="error",
                        code="REFERENCE_BUILD_MISMATCH",
                        assay_id=a.assay_id,
                        message=(
                            f"Assay {a.assay_id!r} is aligned to {a.reference_build}, incompatible with manifest target "
                            f"{manifest.genome_build}. Set `realign: true` on the sample and pass `--allow-realign` "
                            "to realign, or switch `reference.build`."
                        ),
                        details={"assay_build": a.reference_build, "target_build": manifest.genome_build},
                    )
                )

        # Check all concrete files for presence/integrity & index presence
        all_uris = (*a.all_fastq_1, *a.all_fastq_2, *a.all_bams, *a.all_ubams)
        for uri in all_uris:
            parsed = DataURI.parse(uri)
            if parsed.is_remote:
                _remote(uri, a.assay_id)
            elif check_local_files:
                checked_files += 1
                p = Path(parsed.key)
                err_code, err_msg = check_local_file_integrity(p)
                if err_code and err_msg:
                    findings.append(PreflightFinding("error", err_code, a.assay_id, err_msg))
                    continue
                # Warn if aligned BAM/CRAM lacks an index file
                if uri in a.all_bams and parsed.is_alignment and not a.realign:
                    idx_candidates = (
                        (Path(f"{p}.crai"), p.with_suffix(".crai"))
                        if parsed.is_cram
                        else (Path(f"{p}.bai"), p.with_suffix(".bai"), Path(f"{p}.csi"))
                    )
                    if not any(c.is_file() for c in idx_candidates):
                        findings.append(
                            PreflightFinding(
                                severity="warning",
                                code="MISSING_ALIGNMENT_INDEX",
                                assay_id=a.assay_id,
                                message=f"Aligned file lacks companion index (.bai/.crai): {p.name}",
                            )
                        )

        # Header checks on aligned BAM/CRAM and uBAM
        if check_headers:
            for bam_uri in a.all_bams:
                parsed = DataURI.parse(bam_uri)
                if not parsed.is_remote and not Path(parsed.key).is_file():
                    continue
                try:
                    hdr = _inspect_header(bam_uri, a.assay_id)
                except (OSError, EOFError, ValueError, RuntimeError, subprocess.SubprocessError):
                    findings.append(
                        PreflightFinding("error", "UNREADABLE_ALIGNMENT_HEADER", a.assay_id, "Could not read the alignment header.")
                    )
                    continue
                if hdr is None:
                    continue
                if hdr.is_unaligned and not (a.is_single_cell and a.platform == "pacbio_hifi"):
                    findings.append(
                        PreflightFinding(
                            severity="error",
                            code="UBAM_IN_ALIGNED_SLOT",
                            assay_id=a.assay_id,
                            message=(
                                f"{bam_uri!r} has 0 @SQ contigs (unaligned uBAM) but was declared under `bam:`. "
                                "Declare it under `ubam:` so alignment runs and MM/ML/@RG tags are preserved."
                            ),
                        )
                    )
                inferred = hdr.inferred_genome_build
                if inferred and inferred != manifest.genome_build:
                    if a.realign and allow_realign:
                        findings.append(
                            PreflightFinding(
                                severity="warning",
                                code="REFERENCE_BUILD_REALIGN_CONFIRMED",
                                assay_id=a.assay_id,
                                message=(
                                    f"Header @SQ contigs in {bam_uri!r} match {inferred} (target={manifest.genome_build}); "
                                    "authorized for realignment."
                                ),
                            )
                        )
                    else:
                        findings.append(
                            PreflightFinding(
                                severity="error",
                                code="REFERENCE_BUILD_MISMATCH",
                                assay_id=a.assay_id,
                                message=(
                                    f"Header @SQ contigs in {bam_uri!r} match {inferred}, incompatible with target "
                                    f"{manifest.genome_build}. Set `realign: true` and pass `--allow-realign` to realign."
                                ),
                                details={"header_build": inferred, "target_build": manifest.genome_build},
                            )
                        )
                if (
                    ref_has_chr is not None
                    and hdr.has_chr_prefix is not None
                    and hdr.has_chr_prefix != ref_has_chr
                    and not (a.realign and allow_realign)
                ):
                    findings.append(
                        PreflightFinding(
                            severity="error",
                            code="CONTIG_NAMING_MISMATCH",
                            assay_id=a.assay_id,
                            message=(
                                f"Contig naming mismatch in {bam_uri!r} "
                                f"({'chr-prefixed' if hdr.has_chr_prefix else 'no chr prefix'}) vs reference .fai "
                                f"({'chr-prefixed' if ref_has_chr else 'no chr prefix'})."
                            ),
                        )
                    )

            for ubam_uri in a.all_ubams:
                parsed = DataURI.parse(ubam_uri)
                if not parsed.is_remote and not Path(parsed.key).is_file():
                    continue
                try:
                    hdr = _inspect_header(ubam_uri, a.assay_id)
                except (OSError, EOFError, ValueError, RuntimeError, subprocess.SubprocessError):
                    findings.append(
                        PreflightFinding("error", "UNREADABLE_UBAM_HEADER", a.assay_id, "Could not read the alignment header.")
                    )
                    continue
                if hdr is None:
                    continue
                if not hdr.is_unaligned:
                    findings.append(
                        PreflightFinding(
                            severity="warning",
                            code="ALIGNED_BAM_IN_UBAM_SLOT",
                            assay_id=a.assay_id,
                            message=(
                                f"{ubam_uri!r} declared under `ubam:` already has {len(hdr.contigs)} @SQ contigs. "
                                "If already aligned to the target build, move it to `bam:`; otherwise it will be re-extracted & realigned."
                            ),
                        )
                    )
                if a.is_long_read:
                    findings.append(
                        PreflightFinding(
                            severity="info",
                            code="UBAM_METHYLATION_TAGS_PRESERVED",
                            assay_id=a.assay_id,
                            message=(
                                f"Long-read uBAM {Path(parsed.key).name} will stream via "
                                "`samtools fastq -T MM,ML,Mm,Ml | minimap2 -y` to preserve 5mC/5hmC tags and @RG."
                            ),
                        )
                    )

    return PreflightReport(
        patient_id=manifest.patient_id,
        genome_build=manifest.genome_build,
        resolved_manifest=manifest,
        findings=tuple(findings),
        expanded_fields=expanded_fields,
        checked_files=checked_files,
        remote_files_checked=remote_checked,
        headers_checked=headers_checked,
        skipped_checks=skipped,
    )
