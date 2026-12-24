"""Reference-aware bulk RNA expression used by the driver and standalone workers."""

import csv
import gzip
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

_ENSEMBL_NUM_VER_RE = re.compile(r"^(ENS[A-Z0-9]*?)\.\d+(?=$|_)", re.IGNORECASE)
_GENCODE_TX_RE = re.compile(r"^ENS[A-Z]*T\d+(?:\.\d+)?(?:_PAR_Y)?$", re.IGNORECASE)
_GENCODE_GENE_RE = re.compile(r"^ENS[A-Z]*G\d+(?:\.\d+)?(?:_PAR_Y)?$", re.IGNORECASE)


def normalize_ensembl_id(identifier: str) -> str:
    """Strip only numeric Ensembl/GENCODE version ``.N``, preserving ``_PAR_Y``."""
    cleaned = str(identifier or "").strip().upper()
    if cleaned.startswith("ENS"):
        cleaned = _ENSEMBL_NUM_VER_RE.sub(r"\1", cleaned)
    return cleaned


def parse_cdna_tx_to_gene(cdna_fa: Path) -> dict[str, tuple[str, str]]:
    """Map Ensembl and GENCODE FASTA transcripts to their gene IDs and symbols."""
    mapping: dict[str, tuple[str, str]] = {}
    opener = gzip.open if str(cdna_fa).endswith(".gz") else open
    with opener(cdna_fa, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith(">"):
                continue
            parts = line[1:].strip().split()
            tx_id = parts[0]
            gene_id, gene_sym = "", ""
            if "|" in tx_id:
                gparts = tx_id.split("|")
                if len(gparts) >= 2:
                    gene_id = normalize_ensembl_id(gparts[1])
                if len(gparts) >= 6 and gparts[5] != "-":
                    gene_sym = gparts[5].strip().upper()
            for tok in parts[1:]:
                if tok.startswith("gene:"):
                    gene_id = normalize_ensembl_id(tok.split(":", 1)[1])
                elif tok.startswith("gene_symbol:"):
                    gene_sym = tok.split(":", 1)[1].strip().upper()
            if gene_id:
                mapping[tx_id] = (gene_id, gene_sym)
                mapping[normalize_ensembl_id(tx_id.split("|")[0])] = (gene_id, gene_sym)
    return mapping


def gtf_transcripts(gtf: Path) -> dict[str, tuple[str, str]]:
    """Read annotated transcript features from the same GTF used for genome projection."""
    result = {}
    opener = gzip.open if gtf.suffix == ".gz" else open
    fields = re.compile(r'(?:^|;)\s*(gene_id|transcript_id|gene_name)\s+"([^"]+)"')
    with opener(gtf, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            columns = line.rstrip().split("\t")
            if len(columns) != 9 or columns[2] != "transcript":
                continue
            tags = dict(fields.findall(columns[8]))
            tx = tags["transcript_id"]
            gene = (normalize_ensembl_id(tags["gene_id"]), tags.get("gene_name", ""))
            if result.setdefault(tx, gene) != gene:
                raise ValueError(f"Conflicting gene assignments for {tx}")
    if not result:
        raise ValueError(f"No annotated transcript features in {gtf}")
    return result


def rollup_gencode_quant_to_gene_tsv(
    quant_path: str | Path,
    out_tsv: str | Path,
    *,
    id_col: str,
    tpm_col: str,
    transcript_to_gene: Mapping[str, tuple[str, str]] | None = None,
) -> Path:
    """Pure-Python ``_PAR_Y``-safe additive isoform roll-up for GENCODE pipe-headered
    quant tables (piscem-infer / oarfish / Salmon ``quant.sf`` / Kallisto ``abundance.tsv``)."""
    qpath = Path(quant_path)
    gene_tpm: dict[tuple[str, str], float] = defaultdict(float)
    unmapped = 0
    unmapped_tpm = 0.0
    with open(qpath, encoding="utf-8") as fh:
        lookup = transcript_to_gene or {}
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames or not {id_col, tpm_col} <= set(reader.fieldnames):
            raise ValueError(f"Missing transcript ID or TPM column in {qpath.name}")
        for row in reader:
            raw_id = (row.get(id_col) or "").strip()
            tpm = float(row.get(tpm_col) or "nan")
            if not raw_id or not math.isfinite(tpm) or tpm < 0:
                raise ValueError(f"Invalid transcript or TPM at {qpath.name}:{reader.line_num}")
            parts = raw_id.split("|")
            mapped = lookup.get(raw_id) or lookup.get(normalize_ensembl_id(parts[0]))
            if mapped:
                gene_tpm[mapped] += tpm
                continue
            if len(parts) >= 2 and _GENCODE_TX_RE.match(parts[0]) and _GENCODE_GENE_RE.match(parts[1]):
                gid = normalize_ensembl_id(parts[1])
                sym = parts[5].strip().upper() if len(parts) > 5 and parts[5].strip() not in ("", "-") else ""
                gene_tpm[(gid, sym)] += tpm
            else:
                unmapped += 1
                unmapped_tpm += tpm
    if unmapped > 0:
        raise ValueError(
            f"Could not roll up {unmapped} non-GENCODE transcript(s) ({unmapped_tpm:.4g} TPM) "
            f"in {qpath.name} without a reference transcriptome FASTA or pyensembl genome."
        )
    if not gene_tpm or not math.isfinite(sum(gene_tpm.values())) or sum(gene_tpm.values()) <= 0:
        raise ValueError(f"No mapped transcripts found in {qpath}")
    out = Path(out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as oh:
        writer = csv.writer(oh, delimiter="\t")
        writer.writerow(["gene_id", "gene_symbol", "tpm"])
        for (gid, sym), val in sorted(gene_tpm.items()):
            writer.writerow([gid, sym, f"{val:.6f}"])
    return out


def rollup_oarfish_gencode_to_gene_tsv(
    quant_path: str | Path,
    out_tsv: str | Path,
    *,
    id_col: str = "tname",
    reads_col: str = "num_reads",
    transcript_to_gene: Mapping[str, tuple[str, str]] | None = None,
) -> Path:
    """Pure-Python ``_PAR_Y``-safe roll-up converting oarfish transcript counts into linear gene TPM (#157)."""
    summary = rollup_oarfish_quant_to_gene_tsv(
        quant_path,
        out_tsv,
        transcript_to_gene=transcript_to_gene,
        id_col=id_col,
        reads_col=reads_col,
    )
    return Path(summary["out_tsv"])


def rollup_oarfish_quant_to_gene_tsv(
    quant_path: str | Path,
    out_tsv: str | Path,
    *,
    transcript_to_gene: Mapping[str, tuple[str, str]] | None = None,
    id_col: str = "tname",
    reads_col: str = "num_reads",
) -> dict[str, Any]:
    """Reference-aware, ``_PAR_Y``-safe Oarfish transcript-to-gene TPM roll-up with strict validation (#157).

    Validates every positive abundance row (rejecting non-finite, negative, zero-total, or
    unmapped transcript IDs instead of silently publishing unknown transcripts as genes).
    Distinguishes valid known genes lacking a symbol (``(gene_id, "")``) from unknown transcripts.
    """
    qpath = Path(quant_path)
    if not qpath.is_file():
        raise FileNotFoundError(f"Oarfish quant file not found: {qpath}")

    tx_lookup: dict[str, tuple[str, str]] = {}
    if transcript_to_gene:
        for raw_tx, (raw_gid, raw_sym) in transcript_to_gene.items():
            gid_norm = normalize_ensembl_id(raw_gid)
            sym_norm = str(raw_sym or "").strip()
            tx_key = str(raw_tx).strip()
            if tx_key:
                tx_lookup[tx_key] = (gid_norm, sym_norm)
                tx_norm = normalize_ensembl_id(tx_key)
                tx_lookup.setdefault(tx_norm, (gid_norm, sym_norm))

    gene_reads: dict[tuple[str, str], float] = defaultdict(float)
    total_reads = 0.0
    mapped_tx = 0
    symbolless_genes: set[str] = set()
    unmapped_ids: list[str] = []
    unmapped_reads = 0.0
    unmapped_zero_count = 0

    with open(qpath, encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames or id_col not in reader.fieldnames or reads_col not in reader.fieldnames:
            raise ValueError(
                f"Oarfish quant table {qpath.name} missing required columns ({id_col!r}, {reads_col!r}); "
                f"found {reader.fieldnames}"
            )
        for row_num, row in enumerate(reader, start=2):
            raw_id = (row.get(id_col) or "").strip()
            raw_v = row.get(reads_col)
            if not raw_id:
                raise ValueError(f"Missing transcript ID at {qpath.name}:{row_num}")
            if raw_v is None or str(raw_v).strip() == "":
                raise ValueError(f"Missing numeric count at {qpath.name}:{row_num} for {raw_id!r}")
            try:
                reads = float(raw_v)
            except ValueError as exc:
                raise ValueError(f"Non-numeric count {raw_v!r} at {qpath.name}:{row_num} for {raw_id!r}") from exc
            if not math.isfinite(reads) or reads < 0.0:
                raise ValueError(
                    f"Invalid non-finite or negative count {reads!r} at {qpath.name}:{row_num} for {raw_id!r}"
                )

            parts = raw_id.split("|")
            tx_tok = parts[0].strip()
            resolved: tuple[str, str] | None = None
            if tx_lookup:
                resolved = tx_lookup.get(tx_tok) or tx_lookup.get(normalize_ensembl_id(tx_tok))
            if resolved is None and len(parts) >= 2 and _GENCODE_TX_RE.match(parts[0]) and _GENCODE_GENE_RE.match(parts[1]):
                gid = normalize_ensembl_id(parts[1])
                sym = parts[5].strip().upper() if len(parts) > 5 and parts[5].strip() not in ("", "-") else ""
                resolved = (gid, sym)

            if resolved is not None:
                gid, sym = resolved
                if reads > 0.0:
                    gene_reads[(gid, sym)] += reads
                    total_reads += reads
                    mapped_tx += 1
                    if not sym:
                        symbolless_genes.add(gid)
            else:
                if reads > 0.0:
                    unmapped_ids.append(tx_tok)
                    unmapped_reads += reads
                else:
                    unmapped_zero_count += 1

    if unmapped_ids:
        sample_bad = ", ".join(unmapped_ids[:8])
        raise ValueError(
            f"Refusing to publish gene expression: {len(unmapped_ids)} unmapped transcript(s) with "
            f"{unmapped_reads:.4g} positive reads (e.g. {sample_bad}) in {qpath.name} — check GTF/transcriptome match."
        )
    if not math.isfinite(total_reads) or total_reads <= 0.0 or not gene_reads:
        raise ValueError(f"No positive mapped transcript counts found in {qpath.name} (total_reads={total_reads}).")

    scale = 1_000_000.0 / total_reads
    out = Path(out_tsv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as oh:
        writer = csv.writer(oh, delimiter="\t")
        writer.writerow(["gene_id", "gene_symbol", "tpm"])
        for (gid, sym), r_val in sorted(gene_reads.items(), key=lambda item: (-item[1], item[0])):
            writer.writerow([gid, sym, f"{r_val * scale:.6f}"])
    return {
        "out_tsv": str(out),
        "genes_expressed": len(gene_reads),
        "mapped_transcripts_positive": mapped_tx,
        "symbolless_genes_expressed": len(symbolless_genes),
        "total_mapped_reads": round(total_reads, 4),
        "unmapped_zero_read_transcripts": unmapped_zero_count,
    }


def quantified_expression(tool: str, table: str, reference: str, output: str) -> None:
    """Convert one compiled bulk quantification using its bound annotation or cDNA reference."""
    if tool == "oarfish":
        rollup_oarfish_quant_to_gene_tsv(table, output, transcript_to_gene=gtf_transcripts(Path(reference)))
    elif tool == "piscem":
        rollup_gencode_quant_to_gene_tsv(
            table, output, id_col="target_name", tpm_col="tpm",
            transcript_to_gene=parse_cdna_tx_to_gene(Path(reference)),
        )
    else:
        raise ValueError(f"Unknown transcript quantifier {tool}")
