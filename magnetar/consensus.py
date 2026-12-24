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

"""Pure-Python cross-modality somatic SNV/indel and SV evidence reconciliation.

Reconciles per-modality somatic VCFs (e.g. Illumina WES, Illumina WGS, PacBio
HiFi WGS, ONT WGS) into provenance-annotated consensus VCFs ready for Vaxrank
and Arriba ``-d`` **without** pooling raw BAMs across incompatible sequencing
error models.
"""

from __future__ import annotations

import gzip
import re
import statistics
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TextIO

CONSENSUS_SUMMARY_SCHEMA = "magnetar.consensus_summary.v1"

_BND_MATE_RE = re.compile(r"[\[\]]([^:\[\]]+):(\d+)[\[\]]")
_CHROM_NUM_RE = re.compile(r"^(?:chr)?(\d+)$", re.IGNORECASE)


def _open_vcf_text(path: Path) -> TextIO:
    """Open plain ``.vcf`` or bgzip/gzip ``.vcf.gz`` as UTF-8 text."""
    with open(path, "rb") as raw:
        magic = raw.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")


def _write_vcf_text(path: Path, lines: list[str]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    if str(path).lower().endswith(".gz"):
        with gzip.open(path, "wt", encoding="utf-8") as oh:
            oh.write(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def classify_assay_platform(assay_label: str) -> str:
    """Recognize explicit platform tokens, leaving arbitrary identifiers unknown."""
    tokens = set(re.findall(r"[a-z0-9]+", str(assay_label).lower()))
    platforms = {
        name for name, aliases in (
            ("pacbio", {"pacbio", "hifi", "pb", "revio", "ccs"}),
            ("ont", {"ont", "nanopore", "promethion"}),
            ("illumina", {"illumina", "ilmn", "sr", "shortread"}),
        ) if tokens & aliases
    }
    if len(platforms) == 1:
        return platforms.pop()
    if not platforms and tokens & {"longread", "lr", "severus", "minisv", "nanomonsv"}:
        return "longread"
    return "unknown"


def is_long_read_assay(assay_label: str) -> bool:
    """Return True if ``assay_label`` corresponds to PacBio/ONT/long-read evidence."""
    return classify_assay_platform(assay_label) in ("pacbio", "ont", "longread")


def normalize_allele(chrom: str, pos: int, ref: str, alt: str) -> tuple[str, int, str, str]:
    """Minimal-representation normalization for SNVs/indels (symbolic alleles kept verbatim)."""
    ref_u = ref.upper()
    alt_u = alt.upper()
    if not ref_u or not alt_u or alt_u.startswith("<") or "[" in alt_u or "]" in alt_u or alt_u == "*":
        return chrom, pos, ref_u, alt_u
    # Trim shared suffix bases while preserving >=1 base in both alleles
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[-1] == alt_u[-1]:
        ref_u = ref_u[:-1]
        alt_u = alt_u[:-1]
    # Trim shared prefix bases while preserving >=1 base in both alleles
    while len(ref_u) > 1 and len(alt_u) > 1 and ref_u[0] == alt_u[0]:
        ref_u = ref_u[1:]
        alt_u = alt_u[1:]
        pos += 1
    return chrom, pos, ref_u, alt_u


def _chrom_sort_key(chrom: str) -> tuple[int, int, str]:
    m = _CHROM_NUM_RE.match(chrom)
    if m:
        return (0, int(m.group(1)), chrom)
    c_low = chrom.lower().removeprefix("chr")
    if c_low == "x":
        return (1, 23, chrom)
    if c_low == "y":
        return (1, 24, chrom)
    if c_low in ("m", "mt"):
        return (1, 25, chrom)
    return (2, 0, chrom)


def _parse_info_field(info_str: str) -> dict[str, str]:
    parsed: dict[str, str] = {}
    if not info_str or info_str == ".":
        return parsed
    for item in info_str.split(";"):
        if not item:
            continue
        if "=" in item:
            k, v = item.split("=", 1)
            parsed[k] = v
        else:
            parsed[item] = "1"
    return parsed


def _pick_tumor_sample_index(sample_names: list[str]) -> int | None:
    if not sample_names:
        return None
    if len(sample_names) == 1:
        return 0
    for idx, sname in enumerate(sample_names):
        low = sname.lower()
        if any(tok in low for tok in ("tumor", "tumour", "_t", "-t")):
            return idx
    for idx, sname in enumerate(sample_names):
        low = sname.lower()
        if not any(tok in low for tok in ("normal", "germline", "blood", "control", "_n", "-n")):
            return idx
    # Strelka2 convention is NORMAL=0, TUMOR=1
    return 1


def _safe_float(raw: str | None) -> float | None:
    if raw is None or raw in ("", ".", "NA", "NaN"):
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _safe_int(raw: str | None) -> int | None:
    if raw is None or raw in ("", ".", "NA"):
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def _extract_vaf_and_dp(
    info_map: dict[str, str],
    fmt_keys: list[str],
    sample_vals: list[str],
    alt_idx: int,
    alt_base: str,
) -> tuple[float | None, int | None]:
    """Extract tumor VAF and DP across Mutect2, DeepSomatic, ClairS, and Strelka2 VCF formats."""
    fmt = dict(zip(fmt_keys, sample_vals, strict=False))
    vaf: float | None = None
    dp: int | None = _safe_int(fmt.get("DP")) or _safe_int(info_map.get("DP"))

    for key in ("AF", "VAF", "FREQ"):
        if key in fmt and fmt[key] not in ("", "."):
            parts = fmt[key].split(",")
            raw_v = parts[alt_idx] if alt_idx < len(parts) else parts[0]
            if raw_v.endswith("%"):
                parsed = _safe_float(raw_v[:-1])
                vaf = (parsed / 100.0) if parsed is not None else None
            else:
                vaf = _safe_float(raw_v)
            if vaf is not None:
                break

    if "AD" in fmt and fmt["AD"] not in ("", "."):
        ad_parts = [_safe_int(tok) for tok in fmt["AD"].split(",")]
        ref_c = ad_parts[0] if ad_parts else None
        alt_c = ad_parts[alt_idx + 1] if (alt_idx + 1) < len(ad_parts) else None
        if ref_c is not None and alt_c is not None:
            ad_sum = ref_c + alt_c
            if dp is None and ad_sum > 0:
                dp = ad_sum
            if vaf is None and ad_sum > 0:
                vaf = alt_c / ad_sum

    # Strelka2 SNV tier-1 base counts (AU/CU/GU/TU)
    if vaf is None and len(alt_base) == 1 and alt_base in ("A", "C", "G", "T"):
        counts: dict[str, int] = {}
        for base in ("A", "C", "G", "T"):
            bk = f"{base}U"
            if bk in fmt and fmt[bk] not in ("", "."):
                c1 = _safe_int(fmt[bk].split(",")[0])
                if c1 is not None:
                    counts[base] = c1
        total_u = sum(counts.values())
        if total_u > 0 and alt_base in counts:
            vaf = counts[alt_base] / total_u
            if dp is None:
                dp = total_u

    # Strelka2 indel TIR/TAR counts
    if vaf is None and "TIR" in fmt and "TAR" in fmt:
        tir = _safe_int(fmt["TIR"].split(",")[0])
        tar = _safe_int(fmt["TAR"].split(",")[0])
        if tir is not None and tar is not None and (tir + tar) > 0:
            vaf = tir / (tir + tar)
            if dp is None:
                dp = tir + tar

    # INFO fallback
    if vaf is None:
        for key in ("AF", "VAF"):
            if key in info_map:
                parts = info_map[key].split(",")
                vaf = _safe_float(parts[alt_idx] if alt_idx < len(parts) else parts[0])
                if vaf is not None:
                    break

    if vaf is not None:
        vaf = max(0.0, min(1.0, vaf))
    return vaf, dp


@dataclass(frozen=True)
class AssayCallsetProvenance:
    """Structured provenance for a single VCF callset in consensus reconciliation (#229).

    Parameters
    ----------
    assay_id : str
        Canonical assay identifier invariant to output directory naming.
    platform : str, default "unknown"
        Sequencing platform (``illumina``, ``pacbio``, ``ont``, ``longread``,
        or ``unknown``). Unrecognized tokens stay ``unknown``.
    library_id : str, default ""
        Physical sequencing library identifier. Multiple callers or technical
        reruns sharing the same ``library_id`` count as one independent assay.
    specimen_id : str, default ""
        Specimen/biopsy identifier. Reconciling distinct non-empty specimens
        in a single-specimen consensus call is rejected.
    caller : str, default ""
        Variant caller identifier (e.g. ``deepsomatic``, ``mutect2``, ``strelka2``).
    aliquot_id : str, default ""
        Optional aliquot identifier within ``specimen_id``.
    """

    assay_id: str
    platform: str = "unknown"
    library_id: str = ""
    specimen_id: str = ""
    caller: str = ""
    aliquot_id: str = ""

    def __post_init__(self) -> None:
        clean_id = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.assay_id).strip())
        if not clean_id:
            raise ValueError("AssayCallsetProvenance.assay_id must be non-empty")
        object.__setattr__(self, "assay_id", clean_id)
        norm_plat = classify_assay_platform(self.platform) if str(self.platform or "").strip() else "unknown"
        object.__setattr__(self, "platform", norm_plat)
        object.__setattr__(self, "library_id", str(self.library_id or "").strip())
        object.__setattr__(self, "specimen_id", str(self.specimen_id or "").strip())
        object.__setattr__(self, "caller", re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.caller or "").strip()))
        object.__setattr__(self, "aliquot_id", str(self.aliquot_id or "").strip())

    @property
    def independent_assay_key(self) -> tuple[str, str]:
        """Identity key distinguishing independent libraries from same-library reruns/callers."""
        return (self.specimen_id, self.library_id or self.assay_id)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AssayVariantCall:
    """Single-assay somatic SNV/indel observation."""

    assay: str
    platform: str
    chrom: str
    pos: int
    ref: str
    alt: str
    filt: str
    vaf: float | None = None
    dp: int | None = None
    qual: float | None = None
    library_id: str = ""
    specimen_id: str = ""
    caller: str = ""

    @property
    def independent_assay_key(self) -> tuple[str, str]:
        return (self.specimen_id, self.library_id or self.assay)


@dataclass(frozen=True)
class ConsensusSomaticSummary:
    """Structured summary of cross-modality somatic SNV/indel reconciliation."""

    out_vcf: str
    assays: tuple[str, ...]
    total_variants: int
    multi_platform_variants: int
    multi_assay_variants: int
    single_lr_variants: int
    single_sr_variants: int
    unknown_platform_variants: int = 0
    per_assay_counts: dict[str, int] = field(default_factory=dict)
    tier_counts: dict[str, int] = field(default_factory=dict)
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CONSENSUS_SUMMARY_SCHEMA,
            "kind": "somatic_snv_indel",
            **asdict(self),
            "assays": list(self.assays),
        }


def _assign_consensus_tier(calls: list[AssayVariantCall]) -> tuple[str, int, int, bool, bool]:
    platforms = {c.platform for c in calls} - {"unknown"}
    indep_assays = {c.independent_assay_key for c in calls}
    has_lr = bool(platforms & {"pacbio", "ont", "longread"})
    has_sr = "illumina" in platforms
    max_dp = max((c.dp for c in calls if c.dp is not None), default=0)

    if len(platforms) >= 2:
        tier = "MULTI_PLATFORM"
    elif len(indep_assays) >= 2:
        tier = "MULTI_ASSAY"
    elif has_lr:
        tier = "SINGLE_LR"
    elif has_sr and max_dp >= 80:
        tier = "SINGLE_SR_DEEP"
    else:
        tier = "SINGLE_ASSAY"
    return tier, len(indep_assays), len(platforms), has_sr, has_lr


def reconcile_somatic_vcfs(
    assay_vcfs: Mapping[str, str | Path],
    out_vcf: str | Path,
    *,
    sample: str = "TUMOR",
    pass_only: bool = True,
    allow_unfiltered_dot: bool = True,
    min_assays: int = 1,
    reference_contigs: Mapping[str, int] | list[str] | tuple[str, ...] | None = None,
    assay_platforms: Mapping[str, str] | None = None,
    callset_provenance: Mapping[str, AssayCallsetProvenance] | None = None,
) -> ConsensusSomaticSummary:
    """Reconcile multi-modality somatic SNV/indel VCFs into one annotated consensus VCF.

    Variants are normalized to minimal representation with consistent chromosome
    alias reconciliation (``1`` <-> ``chr1``, ``X`` <-> ``chrX``, ``MT`` <-> ``chrM``,
    while preserving alternate contigs verbatim), matched across assays, and
    annotated with ``ASSAY_SUPPORT``, ``N_CALLSETS``, ``N_ASSAYS``,
    ``N_PLATFORMS``, ``PLATFORMS``, ``SR_SUPPORTED``, ``LR_SUPPORTED``,
    ``CONSENSUS_TIER``, ``ASSAY_VAFS``, ``ASSAY_DPS``, ``MAX_VAF``,
    ``MEDIAN_VAF``, and ``MAX_DP``. When ``callset_provenance`` is provided,
    independent libraries, platforms, and callers are counted explicitly and
    results are invariant to directory names and input ordering.
    """
    if not assay_vcfs:
        raise ValueError("assay_vcfs must contain at least one assay -> VCF path entry")
    if min_assays < 1:
        raise ValueError("min_assays must be >= 1")

    ref_alias_map: dict[str, str] | None = None
    ref_contig_lengths: dict[str, int] = {}
    if reference_contigs is not None:
        raw_names = list(reference_contigs.keys()) if isinstance(reference_contigs, Mapping) else list(reference_contigs)
        if isinstance(reference_contigs, Mapping):
            ref_contig_lengths = {str(k): int(v) for k, v in reference_contigs.items()}
        ref_alias_map = {}
        for cname in raw_names:
            ck = canonical_chrom(cname)
            if ck in ref_alias_map and ref_alias_map[ck] != cname:
                raise ValueError(f"Ambiguous reference contig alias mapping for {ck!r}: {ref_alias_map[ck]!r} vs {cname!r}")
            ref_alias_map[ck] = cname

    # Resolve canonical callset identities & check single-specimen integrity up front.
    resolved_entries: list[tuple[str, Path, AssayCallsetProvenance]] = []
    seen_specimens: set[str] = set()
    used_labels: dict[str, int] = {}
    for raw_label, raw_path in assay_vcfs.items():
        vpath = Path(raw_path).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Somatic VCF not found for assay {raw_label!r}: {vpath}")
        prov = None
        if callset_provenance is not None:
            prov = callset_provenance.get(raw_label) or callset_provenance.get(str(vpath)) or callset_provenance.get(str(raw_path))
        if prov is None:
            clean_fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_label).strip())
            if not clean_fallback:
                raise ValueError(f"Invalid empty assay label for {raw_path!r}")
            plat_str = clean_fallback if assay_platforms is None else assay_platforms.get(raw_label, "")
            prov = AssayCallsetProvenance(assay_id=clean_fallback, platform=plat_str)
        if prov.specimen_id:
            seen_specimens.add(prov.specimen_id)
        base_lbl = f"{prov.assay_id}:{prov.caller}" if (prov.caller and prov.assay_id in used_labels) else prov.assay_id
        if base_lbl in used_labels:
            used_labels[base_lbl] += 1
            callset_label = f"{base_lbl}_{used_labels[base_lbl]}"
        else:
            used_labels[base_lbl] = 1
            callset_label = base_lbl
        resolved_entries.append((callset_label, vpath, prov))

    if len(seen_specimens) > 1:
        raise ValueError(
            f"Refusing to pool somatic VCFs across distinct specimens {sorted(seen_specimens)} in one consensus VCF. "
            "Finalize each specimen separately and use reconcile_patient_specimens()."
        )

    # Sort canonically by (callset_label, assay_id, library_id, caller) so input order has zero effect.
    resolved_entries.sort(key=lambda item: (item[0], item[2].assay_id, item[2].library_id, item[2].caller))

    grouped: dict[tuple[str, int, str, str], dict[str, AssayVariantCall]] = defaultdict(dict)
    output_chrom_by_canon: dict[str, str] = {}
    contigs_seen: list[str] = []
    per_assay_counts: dict[str, int] = {}
    provenance_map: dict[str, dict[str, Any]] = {}
    allowed_filters = ("PASS", ".") if allow_unfiltered_dot else ("PASS",)
    contig_lengths_seen: dict[str, int] = {}

    for clean_label, vpath, prov in resolved_entries:
        platform = prov.platform
        per_assay_counts[clean_label] = 0
        provenance_map[clean_label] = prov.to_dict()
        sample_names: list[str] = []
        tumor_idx: int | None = None

        with _open_vcf_text(vpath) as fh:
            for line in fh:
                if not line:
                    continue
                if line.startswith("##contig=<"):
                    m_id = re.search(r"ID=([^,>]+)", line)
                    m_len = re.search(r"length=(\d+)", line)
                    if m_id and m_len:
                        ck = canonical_chrom(m_id.group(1))
                        clen = int(m_len.group(1))
                        if ck in contig_lengths_seen and contig_lengths_seen[ck] != clen:
                            raise ValueError(
                                f"Incompatible genome builds across inputs for {ck!r}: "
                                f"length {contig_lengths_seen[ck]} vs {clen} in {vpath.name}"
                            )
                        contig_lengths_seen[ck] = clen
                        if ref_alias_map is not None and ck in ref_alias_map:
                            rname = ref_alias_map[ck]
                            if rname in ref_contig_lengths and ref_contig_lengths[rname] != clen:
                                raise ValueError(
                                    f"Incompatible contig length for {m_id.group(1)!r} ({clen}) vs reference {rname!r} ({ref_contig_lengths[rname]})"
                                )
                    continue
                if line.startswith("##"):
                    continue
                if line.startswith("#CHROM"):
                    cols = line.rstrip("\r\n").split("\t")
                    sample_names = cols[9:] if len(cols) > 9 else []
                    tumor_idx = _pick_tumor_sample_index(sample_names)
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 8:
                    continue
                raw_chrom = cols[0]
                canon_c = canonical_chrom(raw_chrom)
                if ref_alias_map is not None:
                    if raw_chrom in ref_alias_map.values():
                        out_chrom = raw_chrom
                    elif canon_c in ref_alias_map:
                        out_chrom = ref_alias_map[canon_c]
                    else:
                        raise ValueError(f"Contig {raw_chrom!r} in {vpath.name} is absent from verified reference dictionary")
                else:
                    if canon_c not in output_chrom_by_canon:
                        output_chrom_by_canon[canon_c] = raw_chrom
                    elif raw_chrom.startswith("chr") and not output_chrom_by_canon[canon_c].startswith("chr"):
                        # Prefer canonical chr-prefixed spelling when inputs mix 1 and chr1.
                        output_chrom_by_canon[canon_c] = raw_chrom
                    out_chrom = output_chrom_by_canon[canon_c]
                try:
                    pos = int(cols[1])
                except ValueError:
                    continue
                ref = cols[3]
                alts = [a for a in cols[4].split(",") if a and a != "."]
                qual = _safe_float(cols[5])
                filt = cols[6] or "."
                if pass_only and filt not in allowed_filters:
                    continue
                info_map = _parse_info_field(cols[7])
                fmt_keys = cols[8].split(":") if len(cols) > 8 else []
                sample_vals = (
                    cols[9 + tumor_idx].split(":")
                    if (tumor_idx is not None and len(cols) > 9 + tumor_idx)
                    else []
                )
                for alt_idx, alt in enumerate(alts):
                    _, n_pos, n_ref, n_alt = normalize_allele(canon_c, pos, ref, alt)
                    vaf, dp = _extract_vaf_and_dp(info_map, fmt_keys, sample_vals, alt_idx, n_alt)
                    call = AssayVariantCall(
                        assay=clean_label,
                        platform=platform,
                        chrom=out_chrom,
                        pos=n_pos,
                        ref=n_ref,
                        alt=n_alt,
                        filt=filt,
                        vaf=vaf,
                        dp=dp,
                        qual=qual,
                        library_id=prov.library_id,
                        specimen_id=prov.specimen_id,
                        caller=prov.caller,
                    )
                    key = (canon_c, n_pos, n_ref, n_alt)
                    prev = grouped[key].get(clean_label)
                    if prev is None or (call.dp or 0) > (prev.dp or 0):
                        grouped[key][clean_label] = call
                        if prev is None:
                            per_assay_counts[clean_label] += 1

    for canon_c, _, _, _ in grouped:
        resolved_c = ref_alias_map[canon_c] if (ref_alias_map is not None and canon_c in ref_alias_map) else output_chrom_by_canon.get(canon_c, canon_c)
        if resolved_c not in contigs_seen:
            contigs_seen.append(resolved_c)

    header = [
        "##fileformat=VCFv4.2",
        "##source=magnetar.consensus",
        *[f"##contig=<ID={c}>" for c in sorted(contigs_seen, key=_chrom_sort_key)],
        '##INFO=<ID=ASSAY_SUPPORT,Number=.,Type=String,Description="Sorted assay/caller labels supporting this somatic allele">',
        '##INFO=<ID=N_CALLSETS,Number=1,Type=Integer,Description="Number of callsets supporting this somatic allele">',
        '##INFO=<ID=N_ASSAYS,Number=1,Type=Integer,Description="Number of independent assays/libraries supporting this somatic allele">',
        '##INFO=<ID=N_PLATFORMS,Number=1,Type=Integer,Description="Number of distinct known sequencing technologies supporting this allele">',
        '##INFO=<ID=PLATFORMS,Number=.,Type=String,Description="Sorted known sequencing platforms supporting this allele (or unknown)">',
        '##INFO=<ID=SR_SUPPORTED,Number=0,Type=Flag,Description="Supported by at least one short-read (Illumina) assay">',
        '##INFO=<ID=LR_SUPPORTED,Number=0,Type=Flag,Description="Supported by at least one long-read (PacBio/ONT) assay">',
        '##INFO=<ID=CONSENSUS_TIER,Number=1,Type=String,Description="Confidence tier: MULTI_PLATFORM, MULTI_ASSAY, SINGLE_LR, SINGLE_SR_DEEP, or SINGLE_ASSAY">',
        '##INFO=<ID=ASSAY_VAFS,Number=.,Type=String,Description="Per-assay tumor VAF observations">',
        '##INFO=<ID=ASSAY_DPS,Number=.,Type=String,Description="Per-assay tumor depth observations">',
        '##INFO=<ID=MAX_VAF,Number=1,Type=Float,Description="Maximum tumor VAF observed across supporting assays">',
        '##INFO=<ID=MEDIAN_VAF,Number=1,Type=Float,Description="Median tumor VAF observed across supporting assays">',
        '##INFO=<ID=MAX_DP,Number=1,Type=Integer,Description="Maximum tumor depth observed across supporting assays">',
        '##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">',
        '##FORMAT=<ID=AF,Number=1,Type=Float,Description="Representative consensus tumor allele fraction">',
        '##FORMAT=<ID=DP,Number=1,Type=Integer,Description="Maximum tumor depth across supporting assays">',
        f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}",
    ]

    records: list[str] = []
    tier_counts: dict[str, int] = defaultdict(int)
    multi_plat = 0
    multi_assay = 0
    single_lr = 0
    single_sr = 0
    unknown_plat = 0

    for (canon_c, pos, ref, alt), assay_map in sorted(
        grouped.items(),
        key=lambda kv: (_chrom_sort_key(kv[0][0]), kv[0][1], kv[0][2], kv[0][3]),
    ):
        chrom = (
            ref_alias_map[canon_c]
            if (ref_alias_map is not None and canon_c in ref_alias_map)
            else output_chrom_by_canon.get(canon_c, canon_c)
        )
        calls = [assay_map[k] for k in sorted(assay_map)]
        tier, n_indep_assays, n_plat, has_sr, has_lr = _assign_consensus_tier(calls)
        if n_indep_assays < min_assays:
            continue
        tier_counts[tier] += 1
        if n_plat >= 2:
            multi_plat += 1
        if n_indep_assays >= 2:
            multi_assay += 1
        elif has_lr:
            single_lr += 1
        elif has_sr:
            single_sr += 1
        else:
            unknown_plat += 1

        known_platforms = sorted({c.platform for c in calls} - {"unknown"})
        plat_tag = ",".join(known_platforms) if known_platforms else "unknown"
        vafs = [c.vaf for c in calls if c.vaf is not None]
        dps = [c.dp for c in calls if c.dp is not None]
        quals = [c.qual for c in calls if c.qual is not None]

        info_parts = [
            f"ASSAY_SUPPORT={','.join(c.assay for c in calls)}",
            f"N_CALLSETS={len(calls)}",
            f"N_ASSAYS={n_indep_assays}",
            f"N_PLATFORMS={n_plat}",
            f"PLATFORMS={plat_tag}",
            f"CONSENSUS_TIER={tier}",
        ]
        if has_sr:
            info_parts.append("SR_SUPPORTED")
        if has_lr:
            info_parts.append("LR_SUPPORTED")
        vaf_tags = [f"{c.assay}={c.vaf:.4f}" for c in calls if c.vaf is not None]
        dp_tags = [f"{c.assay}={c.dp}" for c in calls if c.dp is not None]
        if vaf_tags:
            info_parts.append(f"ASSAY_VAFS={','.join(vaf_tags)}")
        if dp_tags:
            info_parts.append(f"ASSAY_DPS={','.join(dp_tags)}")
        med_vaf: float | None = None
        if vafs:
            med_vaf = statistics.median(vafs)
            info_parts.append(f"MAX_VAF={max(vafs):.4f}")
            info_parts.append(f"MEDIAN_VAF={med_vaf:.4f}")
        max_dp = max(dps) if dps else None
        if max_dp is not None:
            info_parts.append(f"MAX_DP={max_dp}")

        # Preserve FILTER=. when every supporting input record was unfiltered ('.') rather than PASS.
        out_filt = "PASS" if any(c.filt == "PASS" for c in calls) else (calls[0].filt or ".")
        qual_s = f"{max(quals):.1f}" if quals else "."
        af_s = f"{med_vaf:.4f}" if med_vaf is not None else "."
        dp_s = str(max_dp) if max_dp is not None else "."
        records.append(
            f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t{qual_s}\t{out_filt}\t{';'.join(info_parts)}\tGT:AF:DP\t0/1:{af_s}:{dp_s}"
        )

    out_path = _write_vcf_text(Path(out_vcf).expanduser().resolve(), header + records)
    return ConsensusSomaticSummary(
        out_vcf=str(out_path),
        assays=tuple(per_assay_counts),
        total_variants=len(records),
        multi_platform_variants=multi_plat,
        multi_assay_variants=multi_assay,
        single_lr_variants=single_lr,
        single_sr_variants=single_sr,
        unknown_platform_variants=unknown_plat,
        per_assay_counts=dict(per_assay_counts),
        tier_counts=dict(sorted(tier_counts.items())),
        provenance=provenance_map,
    )


@dataclass(frozen=True)
class AssaySVCall:
    """Single-assay somatic structural variant observation."""

    assay: str
    platform: str
    chrom: str
    pos: int
    sv_id: str
    ref: str
    alt: str
    qual: str
    filt: str
    svtype: str
    end: int | None
    svlen: int | None
    mate_chrom: str | None
    mate_pos: int | None
    raw_info: dict[str, str]
    library_id: str = ""
    specimen_id: str = ""
    caller: str = ""

    @property
    def independent_assay_key(self) -> tuple[str, str]:
        return (self.specimen_id, self.library_id or self.assay)


@dataclass(frozen=True)
class ConsensusSVSummary:
    """Structured summary of cross-modality somatic SV reconciliation."""

    out_vcf: str
    assays: tuple[str, ...]
    total_events: int
    multi_platform_events: int
    longread_anchored_events: int
    shortread_only_events: int
    unknown_platform_events: int = 0
    per_assay_counts: dict[str, int] = field(default_factory=dict)
    provenance: dict[str, dict[str, Any]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": CONSENSUS_SUMMARY_SCHEMA,
            "kind": "somatic_sv",
            **asdict(self),
            "assays": list(self.assays),
        }


def canonical_chrom(chrom: str | None) -> str:
    """Normalize contig names across ``1``/``X``/``MT``/``CHR6``/``chr6`` for cross-caller matching."""
    raw = str(chrom or "").strip()
    if not raw:
        return ""
    body = raw[3:] if raw.lower().startswith("chr") else raw
    up = body.upper()
    if up in ("M", "MT"):
        return "chrM"
    if up in ("X", "Y") or up.isdigit():
        return f"chr{up}"
    return f"chr{body}" if raw.lower().startswith("chr") else raw


def _infer_sv_fields(chrom: str, pos: int, ref: str, alt: str, info_map: dict[str, str]) -> tuple[str, int | None, int | None, str | None, int | None]:
    svtype = (info_map.get("SVTYPE") or "").upper()
    mate_chrom: str | None = None
    mate_pos: int | None = None

    m_bnd = _BND_MATE_RE.search(alt)
    if m_bnd:
        mate_chrom = m_bnd.group(1)
        mate_pos = int(m_bnd.group(2))
        if not svtype:
            svtype = "BND"
    if not svtype:
        if alt.startswith("<") and alt.endswith(">"):
            svtype = alt[1:-1].split(":", 1)[0].upper()
        elif len(alt) > len(ref):
            svtype = "INS"
        elif len(ref) > len(alt):
            svtype = "DEL"
        else:
            svtype = "BND"
    if svtype == "TRA":
        svtype = "BND"

    end = _safe_int(info_map.get("END"))
    svlen = _safe_int(info_map.get("SVLEN"))
    if (
        end is None
        and mate_chrom is not None
        and mate_pos is not None
        and svtype in ("DEL", "DUP", "INV")
        and canonical_chrom(mate_chrom) == canonical_chrom(chrom)
        and mate_pos >= pos
    ):
        end = mate_pos
    if svlen is None and end is not None and svtype != "BND":
        svlen = abs(end - pos)
    elif svlen is not None:
        svlen = abs(svlen)
    if end is None and svlen is not None and svtype in ("DEL", "DUP", "INV"):
        end = pos + svlen
    if mate_chrom is None and svtype == "BND" and "CHR2" in info_map:
        mate_chrom = info_map["CHR2"]
        mate_pos = end
    return svtype, end, svlen, mate_chrom, mate_pos


def _svs_match(a: AssaySVCall, b: AssaySVCall, slop_bp: int, size_ratio_tol: float) -> bool:
    if canonical_chrom(a.chrom) != canonical_chrom(b.chrom) or a.svtype != b.svtype:
        return False
    if abs(a.pos - b.pos) > slop_bp:
        return False
    if a.svtype == "BND":
        if a.mate_chrom and b.mate_chrom:
            if canonical_chrom(a.mate_chrom) != canonical_chrom(b.mate_chrom):
                return False
            if a.mate_pos is not None and b.mate_pos is not None and abs(a.mate_pos - b.mate_pos) > slop_bp:
                return False
        return True
    if a.end is not None and b.end is not None and abs(a.end - b.end) <= slop_bp:
        return True
    if a.svlen is not None and b.svlen is not None and max(a.svlen, b.svlen) > 0:
        ratio = min(a.svlen, b.svlen) / max(a.svlen, b.svlen)
        return ratio >= size_ratio_tol
    return True


def reconcile_sv_vcfs(
    assay_sv_vcfs: Mapping[str, str | Path],
    out_vcf: str | Path,
    *,
    breakpoint_slop_bp: int = 500,
    size_ratio_tolerance: float = 0.5,
    pass_only: bool = True,
    min_assays: int = 1,
    assay_platforms: Mapping[str, str] | None = None,
    callset_provenance: Mapping[str, AssayCallsetProvenance] | None = None,
) -> ConsensusSVSummary:
    """Cluster & reconcile somatic SV VCFs across short- and long-read callers.

    When both long-read (Severus / minisv / PacBio / ONT) and short-read
    (Manta / DELLY) callers support the same event, emits the long-read
    breakpoint coordinates as the primary VCF record while recording full
    orthogonal support in ``INFO/ASSAY_SUPPORT``, ``INFO/N_CALLSETS``,
    ``INFO/N_ASSAYS``, ``INFO/N_PLATFORMS``, ``INFO/PLATFORMS``,
    ``INFO/SR_SUPPORTED``, ``INFO/LR_SUPPORTED``, and
    ``INFO/PREF_BREAKPOINT_SOURCE``.
    """
    if not assay_sv_vcfs:
        raise ValueError("assay_sv_vcfs must contain at least one assay -> SV VCF path entry")
    if min_assays < 1:
        raise ValueError("min_assays must be >= 1")

    resolved_entries: list[tuple[str, Path, AssayCallsetProvenance]] = []
    seen_specimens: set[str] = set()
    used_labels: dict[str, int] = {}
    for raw_label, raw_path in assay_sv_vcfs.items():
        vpath = Path(raw_path).expanduser().resolve()
        if not vpath.is_file():
            raise FileNotFoundError(f"Somatic SV VCF not found for assay {raw_label!r}: {vpath}")
        prov = None
        if callset_provenance is not None:
            prov = callset_provenance.get(raw_label) or callset_provenance.get(str(vpath)) or callset_provenance.get(str(raw_path))
        if prov is None:
            clean_fallback = re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_label).strip())
            if not clean_fallback:
                raise ValueError(f"Invalid empty SV assay label for {raw_path!r}")
            plat_str = clean_fallback if assay_platforms is None else assay_platforms.get(raw_label, "")
            prov = AssayCallsetProvenance(assay_id=clean_fallback, platform=plat_str)
        if prov.specimen_id:
            seen_specimens.add(prov.specimen_id)
        base_lbl = f"{prov.assay_id}:{prov.caller}" if (prov.caller and prov.assay_id in used_labels) else prov.assay_id
        if base_lbl in used_labels:
            used_labels[base_lbl] += 1
            callset_label = f"{base_lbl}_{used_labels[base_lbl]}"
        else:
            used_labels[base_lbl] = 1
            callset_label = base_lbl
        resolved_entries.append((callset_label, vpath, prov))

    if len(seen_specimens) > 1:
        raise ValueError(
            f"Refusing to pool somatic SV VCFs across distinct specimens {sorted(seen_specimens)} in one consensus VCF."
        )
    resolved_entries.sort(key=lambda item: (item[0], item[2].assay_id, item[2].library_id, item[2].caller))

    all_calls: list[AssaySVCall] = []
    contigs_seen: list[str] = []
    per_assay_counts: dict[str, int] = {}
    provenance_map: dict[str, dict[str, Any]] = {}

    for clean_label, vpath, prov in resolved_entries:
        platform = prov.platform
        per_assay_counts[clean_label] = 0
        provenance_map[clean_label] = prov.to_dict()

        with _open_vcf_text(vpath) as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 8:
                    continue
                chrom = cols[0]
                try:
                    pos = int(cols[1])
                except ValueError:
                    continue
                sv_id = cols[2] or "."
                ref = cols[3]
                alt = cols[4]
                qual = cols[5] or "."
                filt = cols[6] or "."
                if pass_only and filt not in ("PASS", "."):
                    continue
                info_map = _parse_info_field(cols[7])
                svtype, end, svlen, mate_chrom, mate_pos = _infer_sv_fields(chrom, pos, ref, alt, info_map)
                if chrom not in contigs_seen:
                    contigs_seen.append(chrom)
                if mate_chrom and mate_chrom not in contigs_seen:
                    contigs_seen.append(mate_chrom)
                all_calls.append(
                    AssaySVCall(
                        assay=clean_label,
                        platform=platform,
                        chrom=chrom,
                        pos=pos,
                        sv_id=sv_id,
                        ref=ref,
                        alt=alt,
                        qual=qual,
                        filt=filt,
                        svtype=svtype,
                        end=end,
                        svlen=svlen,
                        mate_chrom=mate_chrom,
                        mate_pos=mate_pos,
                        raw_info=info_map,
                        library_id=prov.library_id,
                        specimen_id=prov.specimen_id,
                        caller=prov.caller,
                    )
                )
                per_assay_counts[clean_label] += 1

    # Greedy deterministic clustering ordered by (chrom, svtype, pos)
    all_calls.sort(key=lambda c: (_chrom_sort_key(c.chrom), c.svtype, c.pos, c.assay))
    clusters: list[list[AssaySVCall]] = []
    for call in all_calls:
        placed = False
        for cluster in clusters:
            if any(_svs_match(call, existing, breakpoint_slop_bp, size_ratio_tolerance) for existing in cluster):
                cluster.append(call)
                placed = True
                break
        if not placed:
            clusters.append([call])

    header = [
        "##fileformat=VCFv4.2",
        "##source=magnetar.consensus_sv",
        *[f"##contig=<ID={c}>" for c in sorted(contigs_seen, key=_chrom_sort_key)],
        '##INFO=<ID=SVTYPE,Number=1,Type=String,Description="Type of structural variant">',
        '##INFO=<ID=END,Number=1,Type=Integer,Description="End position of the structural variant">',
        '##INFO=<ID=SVLEN,Number=1,Type=Integer,Description="Length of structural variant">',
        '##INFO=<ID=CHR2,Number=1,Type=String,Description="Mate chromosome for breakend/translocation">',
        '##INFO=<ID=ASSAY_SUPPORT,Number=.,Type=String,Description="Sorted assay/caller labels supporting this somatic SV event">',
        '##INFO=<ID=N_CALLSETS,Number=1,Type=Integer,Description="Number of unique callsets supporting this somatic SV">',
        '##INFO=<ID=N_ASSAYS,Number=1,Type=Integer,Description="Number of independent assays/libraries supporting this somatic SV">',
        '##INFO=<ID=N_PLATFORMS,Number=1,Type=Integer,Description="Number of distinct known sequencing technologies supporting this somatic SV">',
        '##INFO=<ID=PLATFORMS,Number=.,Type=String,Description="Sorted known sequencing platforms supporting this somatic SV (or unknown)">',
        '##INFO=<ID=SR_SUPPORTED,Number=0,Type=Flag,Description="Supported by at least one short-read SV caller">',
        '##INFO=<ID=LR_SUPPORTED,Number=0,Type=Flag,Description="Supported by at least one long-read SV caller">',
        '##INFO=<ID=PREF_BREAKPOINT_SOURCE,Number=1,Type=String,Description="Assay/caller providing the canonical breakpoint coordinates (long-read prioritized)">',
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
    ]

    records: list[str] = []
    multi_plat = 0
    lr_anchored = 0
    sr_only = 0
    unknown_plat = 0

    for idx, cluster in enumerate(clusters, start=1):
        # Deduplicate per-callset entries within the same event
        by_assay: dict[str, AssaySVCall] = {}
        for c in cluster:
            if c.assay not in by_assay:
                by_assay[c.assay] = c
        unique_calls = [by_assay[k] for k in sorted(by_assay)]
        indep_assays = {c.independent_assay_key for c in unique_calls}
        if len(indep_assays) < min_assays:
            continue

        # Prioritize long-read breakpoint representation (PacBio > ONT > generic LR > Illumina > unknown)
        plat_rank = {"pacbio": 0, "ont": 1, "longread": 2, "illumina": 3}
        rep = min(unique_calls, key=lambda c: (plat_rank.get(c.platform, 9), c.assay))
        platforms = {c.platform for c in unique_calls} - {"unknown"}
        has_lr = bool(platforms & {"pacbio", "ont", "longread"})
        has_sr = "illumina" in platforms
        if len(platforms) >= 2:
            multi_plat += 1
        if has_lr:
            lr_anchored += 1
        elif has_sr:
            sr_only += 1
        else:
            unknown_plat += 1

        plat_tag = ",".join(sorted(platforms)) if platforms else "unknown"
        info_parts = [f"SVTYPE={rep.svtype}"]
        if rep.end is not None and rep.svtype != "BND":
            info_parts.append(f"END={rep.end}")
        if rep.svlen is not None and rep.svtype != "BND":
            signed_len = -rep.svlen if rep.svtype == "DEL" else rep.svlen
            info_parts.append(f"SVLEN={signed_len}")
        if rep.mate_chrom:
            info_parts.append(f"CHR2={rep.mate_chrom}")
        info_parts.extend([
            f"ASSAY_SUPPORT={','.join(c.assay for c in unique_calls)}",
            f"N_CALLSETS={len(unique_calls)}",
            f"N_ASSAYS={len(indep_assays)}",
            f"N_PLATFORMS={len(platforms)}",
            f"PLATFORMS={plat_tag}",
            f"PREF_BREAKPOINT_SOURCE={rep.assay}",
        ])
        if has_sr:
            info_parts.append("SR_SUPPORTED")
        if has_lr:
            info_parts.append("LR_SUPPORTED")

        sv_id = rep.sv_id if rep.sv_id != "." else f"CONS_SV_{idx}"
        records.append(
            f"{rep.chrom}\t{rep.pos}\t{sv_id}\t{rep.ref}\t{rep.alt}\t{rep.qual}\tPASS\t{';'.join(info_parts)}"
        )

    out_path = _write_vcf_text(Path(out_vcf).expanduser().resolve(), header + records)
    return ConsensusSVSummary(
        out_vcf=str(out_path),
        assays=tuple(per_assay_counts),
        total_events=len(records),
        multi_platform_events=multi_plat,
        longread_anchored_events=lr_anchored,
        shortread_only_events=sr_only,
        unknown_platform_events=unknown_plat,
        per_assay_counts=dict(per_assay_counts),
        provenance=provenance_map,
    )
