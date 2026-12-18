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

"""Flexible clinical & vendor data intake for ``magnetar``.

Extracts and classifies sequencing file references from:
- Local files, directories, and cloud URIs (``s3://``, ``gs://``, ``https://``, SRA)
- Manifest CSV/TSV/JSON/TXT files and email/portal dumps
- Vendor delivery PDFs containing S3/GCS bucket paths (e.g. BostonGene, Tempus,
  Caris, Foundation Medicine), including line-wrapped URIs
"""

from __future__ import annotations

import importlib
import json
import re
import shutil
import subprocess
import zlib
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .io import DataURI, expand_sra_accession

# Match cloud/web URIs, allowing optional line-break continuations repaired beforehand.
_URI_RE = re.compile(
    r"(?:s3|gs|az|abfs|abfss|https?|ftp)://[^\s<>\"'`\])},;]+",
    re.IGNORECASE,
)
_SRA_TOKEN_RE = re.compile(r"\b([SED]RR\d{5,})\b")
_AWS_BUCKET_LINE_RE = re.compile(
    r"(?:bucket\s*(?:name)?|s3\s*bucket)\s*[:=]\s*([a-z0-9][a-z0-9._-]{2,62})",
    re.IGNORECASE,
)
_KEY_PATH_RE = re.compile(
    r"(?:prefix|path|key|folder|object)\s*[:=]\s*([^\s,;\"']+)",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:)]}>'\"`"

# Sequencing / clinical file extensions worth ingesting from PDFs/tables/dirs.
_GENOMIC_EXTENSIONS = (
    ".bam",
    ".cram",
    ".fastq.gz",
    ".fq.gz",
    ".fastq",
    ".fq",
    ".sra",
    ".vcf.gz",
    ".vcf",
    ".bcf",
    ".tsv",
    ".tsv.gz",
    ".sf",
    ".csv",
    ".txt",
    ".json",
    ".hla4digits",
    ".hlagenotype4digits",
    ".expression",
)


@dataclass(frozen=True)
class IntakeItem:
    """One extracted input artifact and its inferred pipeline role."""

    uri: str
    file_format: str
    role: str
    vendor_hint: str = ""
    source: str = ""
    confidence: str = "medium"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class IntakeReport:
    """Structured result of extracting and classifying clinical/vendor inputs."""

    sample: str
    items: tuple[IntakeItem, ...] = field(default_factory=tuple)
    unclassified: tuple[str, ...] = field(default_factory=tuple)
    sources: tuple[str, ...] = field(default_factory=tuple)
    vendor_hints: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def slots_dict(self) -> dict[str, Any]:
        """Convert classified items into keyword arguments for ``PipelineInputs``."""
        out: dict[str, Any] = {"sample": self.sample}
        single_roles = (
            "tumor_dna_fastq_1",
            "tumor_dna_fastq_2",
            "normal_dna_fastq_1",
            "normal_dna_fastq_2",
            "tumor_dna_bam",
            "normal_dna_bam",
            "rna_fastq_1",
            "rna_fastq_2",
            "rna_sra_url",
            "rna_bam",
            "existing_vcf",
            "existing_sv_vcf",
            "existing_germline_vcf",
            "existing_fusions",
            "existing_gene_expression",
            "existing_mhc_status",
            "existing_clonality_input",
            "existing_cn_segments",
            "existing_purity_evidence",
            "reference_fasta",
            "annotation_gtf",
        )
        for item in self.items:
            if item.role in single_roles and item.role not in out:
                out[item.role] = item.uri
            elif item.role == "long_read_flag":
                out["long_reads"] = True
        if any(item.vendor_hint in ("pacbio", "ont") for item in self.items):
            out.setdefault("long_reads", True)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magnetar.intake_report.v1",
            "sample": self.sample,
            "vendor_hints": list(self.vendor_hints),
            "sources": list(self.sources),
            "items": [item.to_dict() for item in self.items],
            "unclassified": list(self.unclassified),
            "resolved_inputs": self.slots_dict(),
            "warnings": list(self.warnings),
        }


def repair_wrapped_uris(text: str) -> str:
    """Rejoin cloud/HTTP URIs wrapped across PDF line breaks.

    Clinical delivery PDFs routinely split long ``s3://`` or ``gs://`` paths
    across lines right after ``/``, ``-``, ``_``, or mid-filename.
    """
    lines = text.splitlines()
    rebuilt: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        if re.search(r"(?:s3|gs|https?|ftp)://\S+$", line, re.IGNORECASE):
            while idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if not nxt:
                    break
                # Continue joining if current line ends in a path separator/delimiter
                # OR next line looks like a pure filename/path continuation (no spaces and
                # contains path/extension chars without starting a new URI or label).
                continues_path = (
                    line.endswith(("/", "-", "_", "."))
                    or (
                        " " not in nxt
                        and not re.match(r"^(?:s3|gs|https?|ftp)://", nxt, re.IGNORECASE)
                        and ":" not in nxt
                        and (
                            "/" in nxt
                            or any(nxt.lower().endswith(ext) for ext in _GENOMIC_EXTENSIONS)
                            or re.search(r"\.(?:bam|cram|vcf|fq|fastq|gz|tsv|csv|sra)\b", nxt, re.IGNORECASE)
                        )
                    )
                )
                if continues_path:
                    line = line + nxt
                    idx += 1
                else:
                    break
        rebuilt.append(line)
        idx += 1
    return "\n".join(rebuilt)


def _extract_pdf_text_fallback(pdf_bytes: bytes) -> str:
    """Zero-dependency fallback extractor for uncompressed and FlateDecode PDF streams."""
    chunks: list[str] = []
    # 1. Direct ASCII strings in raw PDF
    for match in re.finditer(rb"[\x20-\x7e]{8,}", pdf_bytes):
        chunks.append(match.group(0).decode("latin-1", errors="ignore"))
    # 2. Decompress FlateDecode streams
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, re.DOTALL):
        raw_stream = match.group(1)
        try:
            decoded = zlib.decompress(raw_stream)
        except zlib.error:
            continue
        text = decoded.decode("latin-1", errors="ignore")
        # Extract literal strings inside PDF text operators `(...) Tj` / `[...] TJ`
        paren_strings = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", text)
        if paren_strings:
            cleaned = [s.replace("\\(", "(").replace("\\)", ")").replace("\\\\", "\\") for s in paren_strings]
            chunks.append("\n".join(cleaned))
        else:
            chunks.append(text)
    return "\n".join(chunks)


def extract_text_from_pdf(pdf_path: str | Path, *, password: str | None = None) -> str:
    """Extract text from a PDF using ``pypdf``, ``pdftotext``, or a built-in fallback."""
    p = Path(pdf_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"PDF file not found: {p}")

    # 1. Preferred: pypdf (handles encrypted/password-protected clinical PDFs cleanly)
    try:
        pypdf_mod = importlib.import_module("pypdf")
        reader = pypdf_mod.PdfReader(str(p))
        if reader.is_encrypted:
            if not password:
                raise ValueError(
                    f"PDF {p.name} is password-protected; pass --pdf-password to decrypt it."
                )
            if reader.decrypt(password) == 0:
                raise ValueError(f"Incorrect password for encrypted PDF {p.name}.")
        extracted = "\n".join(page.extract_text() or "" for page in reader.pages)
        if extracted.strip():
            return extracted
    except ImportError:
        pass

    # 2. System pdftotext (poppler)
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        cmd = [pdftotext]
        if password:
            cmd.extend(["-upw", password])
        cmd.extend([str(p), "-"])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout

    # 3. Pure-Python fallback for simple / FlateDecode PDFs
    return _extract_pdf_text_fallback(p.read_bytes())


def extract_uris_from_text(text: str) -> list[str]:
    """Extract cloud/HTTP URIs, bucket+key combinations, and SRA accessions from text."""
    repaired = repair_wrapped_uris(text)
    found: list[str] = []

    for match in _URI_RE.finditer(repaired):
        uri = match.group(0).rstrip(_TRAILING_PUNCT)
        if uri and uri not in found:
            found.append(uri)

    # Handle vendor PDFs that print "Bucket: my-bucket" and "Path: cohort/sample/file.bam" on separate lines
    buckets = _AWS_BUCKET_LINE_RE.findall(repaired)
    keys = _KEY_PATH_RE.findall(repaired)
    if buckets and keys:
        bucket = buckets[0].strip().rstrip("/")
        for key in keys:
            k_clean = key.strip().lstrip("/").rstrip(_TRAILING_PUNCT)
            if any(k_clean.lower().endswith(ext) for ext in _GENOMIC_EXTENSIONS):
                scheme = "gs" if "gcs" in repaired.lower() or "google" in repaired.lower() else "s3"
                candidate = f"{scheme}://{bucket}/{k_clean}"
                if candidate not in found:
                    found.append(candidate)

    # Bare SRA accessions (SRR/ERR/DRR)
    for acc in _SRA_TOKEN_RE.findall(repaired):
        # Skip if already embedded inside an extracted URI
        if any(acc in existing for existing in found):
            continue
        expanded = expand_sra_accession(acc)
        if expanded not in found:
            found.append(expanded)

    return found


def extract_uris_from_pdf(pdf_path: str | Path, *, password: str | None = None) -> list[str]:
    """Extract genomic URIs and SRA accessions from a vendor/clinical PDF."""
    text = extract_text_from_pdf(pdf_path, password=password)
    return extract_uris_from_text(text)


def detect_vendor_hint(text: str) -> str:
    """Detect clinical genomics vendor / platform hints from a filename or URI."""
    low = text.lower()
    if "bostongene" in low or re.search(r"\bbg\d{5,}\b", low):
        return "bostongene"
    if "tempus" in low or re.search(r"\btl-\d{2}-[a-z0-9]+\b", low):
        return "tempus"
    if "caris" in low:
        return "caris"
    if "foundation" in low or "fmi" in low:
        return "foundation"
    if "pbmm2" in low or "pacbio" in low or "hifi" in low:
        return "pacbio"
    if "promethion" in low or "dorado" in low or "ont" in low or "nanopore" in low:
        return "ont"
    return ""


def _infer_sample_name(uris: Sequence[str]) -> str:
    for u in uris:
        name = Path(u.split("?", 1)[0]).name
        for pat in (
            r"(BG\d{5,})",
            r"(TL-\d{2}-[A-Z0-9]+)",
            r"(PFO[-_]?\d+)",
            r"([A-Za-z0-9]+(?:T|N|_tumor|_normal))",
        ):
            m = re.search(pat, name, re.IGNORECASE)
            if m:
                return re.sub(r"[^A-Za-z0-9._-]+", "_", m.group(1))
    return "patient"


def _is_read2(name_l: str) -> bool:
    return bool(re.search(r"(?:^|[._-])(?:r2|read2|2)(?:\.(?:fastq|fq)(?:\.gz)?$|[._-])", name_l))


def _is_read1(name_l: str) -> bool:
    return bool(re.search(r"(?:^|[._-])(?:r1|read1|1)(?:\.(?:fastq|fq)(?:\.gz)?$|[._-])", name_l))


def classify_clinical_uris(
    uris: Sequence[str],
    *,
    sample: str | None = None,
    source_label: str = "",
) -> IntakeReport:
    """Classify a collection of local/cloud genomic URIs into ``PipelineInputs`` roles.

    Understands BAM, CRAM, paired FASTQs, SRA, somatic/SV/germline VCFs,
    Kallisto/Salmon/piscem/oarfish expression tables, LILAC/T1K/seq2HLA MHC
    files, and BostonGene/Tempus/PacBio/ONT naming patterns.
    """
    sample_name = sample or _infer_sample_name(uris)
    items: list[IntakeItem] = []
    unclassified: list[str] = []
    vendors: list[str] = []
    warnings: list[str] = []

    for raw_uri in dict.fromkeys(str(u).strip() for u in uris if str(u).strip()):
        parsed = DataURI.parse(raw_uri)
        low = parsed.uri.lower()
        name_l = parsed.filename.lower()
        vendor = detect_vendor_hint(parsed.uri)
        if vendor and vendor not in vendors:
            vendors.append(vendor)

        # Skip index sidecar files (.bai, .crai, .tbi) as standalone artifacts
        if name_l.endswith((".bai", ".crai", ".tbi", ".csi", ".md5", ".sha256")):
            continue

        fmt = parsed.file_format
        is_rna = any(tok in low for tok in ("rna", "rnaseq", "rna-seq", "rna_seq", "transcript", "isoseq", "kinnex", "mas-seq", "masseq", "scrna", "sc_rna", "sc-rna", "cdna", "sclrs"))
        is_normal = any(tok in low for tok in ("normal", "germline", "blood", "pbmc", "bl_", "_bl", "colo829r", "_norm", "-norm", "control", "matched_normal"))
        is_tumor = any(tok in low for tok in ("tumor", "tumour", "somatic", "biopsy", "resection", "met", "ffpe", "colo829t"))

        role = ""
        confidence = "medium"
        note = ""

        if fmt in ("bam", "cram"):
            if "transcript.bam" in name_l or "rsem.transcript" in name_l:
                role = "rna_bam"
                note = "transcriptome-aligned RNA BAM (will extract FASTQs via samtools fastq)"
            elif is_rna:
                role = "rna_bam"
                confidence = "high"
            elif is_normal and not is_tumor:
                role = "normal_dna_bam"
                confidence = "high"
            else:
                role = "tumor_dna_bam"
                confidence = "high" if is_tumor else "medium"
            if fmt == "cram":
                note = (note + "; " if note else "") + "CRAM input (requires matching --reference-fasta)"

        elif fmt == "fastq":
            read_num = 2 if _is_read2(name_l) and not _is_read1(name_l) else 1
            if is_rna:
                role = f"rna_fastq_{read_num}"
                confidence = "high"
            elif is_normal and not is_tumor:
                role = f"normal_dna_fastq_{read_num}"
                confidence = "high"
            else:
                role = f"tumor_dna_fastq_{read_num}"
                confidence = "high" if is_tumor else "medium"

        elif fmt == "sra":
            role = "rna_sra_url"
            confidence = "high" if is_rna else "medium"
            if not is_rna:
                note = "SRA run assigned to rna_sra_url by default; override if DNA WGS SRA"

        elif fmt == "vcf":
            if any(tok in low for tok in ("somaticsv", "manta", "delly", "severus", "minisv", "savana", "nanomonsv", "sniffles", "sv.", "_sv", "-sv")):
                role = "existing_sv_vcf"
                confidence = "high"
            elif is_normal or "germline" in low:
                role = "existing_germline_vcf"
                confidence = "high"
            else:
                role = "existing_vcf"
                confidence = "high"

        elif fmt in ("tsv", "csv"):
            if name_l.endswith(".lilac.tsv") or "hlalossprediction" in name_l or "t1k" in low or "seq2hla" in low:
                role = "existing_mhc_status"
                confidence = "high"
            elif (
                name_l in ("fusions.tsv", "star-fusion.fusion_predictions.tsv", "star-fusion.fusion_predictions.abridged.tsv")
                or ("fusion" in name_l and "discarded" not in name_l)
            ):
                role = "existing_fusions"
                confidence = "high"
            elif any(tok in name_l for tok in ("facets", "purple.cnv.somatic")):
                role = "existing_clonality_input"
                confidence = "high"
            elif name_l.endswith("_segments.txt") or "cn_segments" in name_l:
                role = "existing_cn_segments"
                confidence = "high"
            elif any(tok in low for tok in ("abundance.tsv", "quant.sf", "gene_expression", "tpm", "kallisto", "salmon", "piscem", "oarfish")):
                role = "existing_gene_expression"
                confidence = "high"

        elif fmt == "json":
            if "purity_evidence" in name_l or "purity-evidence" in name_l:
                role = "existing_purity_evidence"
                confidence = "high"
            elif "mhc_allele_status" in name_l:
                role = "existing_mhc_status"
                confidence = "high"

        elif fmt == "fasta":
            role = "reference_fasta"
            confidence = "medium"
        elif fmt == "gtf":
            role = "annotation_gtf"
            confidence = "medium"

        if role:
            items.append(
                IntakeItem(
                    uri=parsed.uri,
                    file_format=fmt,
                    role=role,
                    vendor_hint=vendor,
                    source=source_label,
                    confidence=confidence,
                    notes=note,
                )
            )
        else:
            unclassified.append(parsed.uri)

    if any(item.file_format == "cram" for item in items) and not any(item.role == "reference_fasta" for item in items):
        warnings.append("CRAM alignment detected without reference_fasta in intake; specify --reference-fasta or human --genome-build.")

    return IntakeReport(
        sample=sample_name,
        items=tuple(items),
        unclassified=tuple(unclassified),
        sources=(source_label,) if source_label else (),
        vendor_hints=tuple(vendors),
        warnings=tuple(warnings),
    )


def intake_from_sources(
    sources: Sequence[str | Path],
    *,
    sample: str | None = None,
    pdf_password: str | None = None,
) -> IntakeReport:
    """Ingest any mix of PDFs, manifest CSV/TSV/TXT/JSON files, directories, or URIs."""
    collected_uris: list[str] = []
    source_labels: list[str] = []

    for src in sources:
        src_str = str(src).strip()
        if not src_str:
            continue
        source_labels.append(src_str)
        parsed = DataURI.parse(src_str)
        if parsed.is_remote:
            collected_uris.append(parsed.uri)
            continue

        p = Path(src_str).expanduser().resolve()
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and any(child.name.lower().endswith(ext) for ext in _GENOMIC_EXTENSIONS):
                    collected_uris.append(str(child))
        elif p.is_file():
            low = p.name.lower()
            if low.endswith(".pdf"):
                collected_uris.extend(extract_uris_from_pdf(p, password=pdf_password))
            elif low.endswith(".json"):
                text = p.read_text(encoding="utf-8", errors="ignore")
                try:
                    obj = json.loads(text)
                    if (
                        isinstance(obj, dict) and obj.get("schema") == "openvax2.purity_evidence.v1"
                    ) or "mhc_allele_status" in low:
                        collected_uris.append(str(p))
                    else:
                        collected_uris.extend(extract_uris_from_text(json.dumps(obj)))
                except json.JSONDecodeError:
                    collected_uris.extend(extract_uris_from_text(text))
            elif low.endswith((".txt", ".tsv", ".csv", ".md", ".yaml", ".yml")):
                # Could be EITHER a manifest containing URIs OR an actual data table (e.g. abundance.tsv)
                text = p.read_text(encoding="utf-8", errors="ignore")
                embedded = extract_uris_from_text(text)
                if embedded:
                    collected_uris.extend(embedded)
                else:
                    collected_uris.append(str(p))
            else:
                collected_uris.append(str(p))
        else:
            # Might be a bare SRA accession or nonexistent path treated as raw string
            expanded = expand_sra_accession(src_str)
            if expanded != src_str:
                collected_uris.append(expanded)
            else:
                raise FileNotFoundError(f"Intake source not found: {src_str}")

    report = classify_clinical_uris(
        collected_uris,
        sample=sample,
        source_label=", ".join(source_labels),
    )
    return IntakeReport(
        sample=report.sample,
        items=report.items,
        unclassified=report.unclassified,
        sources=tuple(source_labels),
        vendor_hints=report.vendor_hints,
        warnings=report.warnings,
    )
