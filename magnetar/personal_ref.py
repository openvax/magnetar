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

"""Personal diploid normal (hifiasm) + HPRC minigraph pangenome Q3/Q4 refinement (#104).

Combines 100%-read matched-normal ``hifiasm`` diploid assembly with targeted Q2/Q3/Q4 +
candidate-site competitive realignment against the patient's own diploid normal and HPRC
``minigraph`` pangenome while enforcing all downstream statistical invariants:

1. **100%-read ``hifiasm`` diploid normal assembly**: strictly validates
   ``validate_consumer_subset_input("hifiasm", input_kind="full_all_reads")`` so matched-normal
   reads are never subset before de novo assembly.
2. **Targeted Q2/Q3/Q4 + high-MAPQ paralog guard + multi-sample union**: builds refinement
   regions covering ``Q2 ∪ Q3 ∪ Q4`` padded loci, ``±500 bp`` around EVERY candidate somatic
   SNV/indel across all patient specimens (preserving longitudinal zero-alt recounts), and the
   entire indivisible MHC superlocus (``chr6:28.5–33.6M``).
3. **Personal diploid ``chr6p`` MHC/HLA reference extraction**: extracts full-length diploid
   ``hifiasm`` normal contigs spanning ``chr6p`` MHC from PAF + FASTA, and provides an
   indivisible MHC superlocus + HLA/alt decoy + unmapped read extractor so ``HLA-A/B/C``
   pseudogene paralogs (``HLA-H/J/K/L/G``) are never decoupled.
4. **Competitive realignment filter + germline-CN≠2 clonal CCF guard**: distinguishes GRCh38
   paralog false positives (``germline_paralog_artifact``) from confirmed somatic calls, and
   flags somatic SNVs in germline-duplicated Q3 segdups (``normal_cn != 2``) as
   ``exclude_from_clonal_ccf_fit=True`` while retaining them in the somatic VCF.
"""

from __future__ import annotations

import gzip
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .read_router import (
    EmittedPartitionArtifact,
    GlobalAlignmentStats,
    QuadrantPartition,
    compute_file_sha256,
    load_vcf_site_intervals,
    merge_genomic_intervals,
    validate_consumer_subset_input,
)
from .tumor_profiler import GRCH37_MHC_LOCUS, GRCH38_MHC_LOCUS

PERSONAL_REF_SCHEMA = "magnetar.personal_ref_refinement.v1"

VALID_REFINEMENT_STATUSES: tuple[str, ...] = (
    "confirmed_somatic",
    "germline_paralog_artifact",
    "ambiguous_segdup",
)


@dataclass(frozen=True)
class PersonalRefConfig:
    """Strictly opt-in configuration for personal-normal & pangenome Q3/Q4 refinement (#104)."""

    enable_personal_normal: bool = False
    pangenome_gfa: str | None = None
    chm13_fasta: str | None = None
    candidate_paralog_guard_pad_bp: int = 500
    sv_pad_bp: int = 10_000
    genome_build: str = "GRCh38"
    hifiasm_threads: int = 32
    minigraph_threads: int = 32
    paralog_score_margin: int = 10

    def __post_init__(self) -> None:
        if self.candidate_paralog_guard_pad_bp < 500:
            raise ValueError(
                f"candidate_paralog_guard_pad_bp must be >= 500 to satisfy the personal_ref_confirm contract; "
                f"got {self.candidate_paralog_guard_pad_bp}"
            )
        if self.sv_pad_bp < 0:
            raise ValueError("sv_pad_bp must be >= 0")
        if self.hifiasm_threads < 1 or self.minigraph_threads < 1:
            raise ValueError("hifiasm_threads and minigraph_threads must be >= 1")
        if self.paralog_score_margin < 0:
            raise ValueError("paralog_score_margin must be >= 0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_hifiasm_diploid_normal_command(
    normal_reads_fq: str | Path,
    out_prefix: str | Path,
    *,
    threads: int = 32,
    input_kind: str = "full_all_reads",
) -> tuple[str, ...]:
    """Build Heng Li ``hifiasm`` diploid normal assembly command while enforcing 100%-read contract.

    Raises :class:`~magnetar.read_router.SubsetContractViolation` if ``input_kind != "full_all_reads"``.
    """
    validate_consumer_subset_input("hifiasm", input_kind=input_kind, includes_spanning_reads=True)
    if threads < 1:
        raise ValueError("threads must be >= 1")
    return ("hifiasm", "-t", str(threads), "-o", str(out_prefix), str(normal_reads_fq))


def build_hifiasm_gfa_to_fasta_commands(out_prefix: str | Path) -> tuple[tuple[str, str], ...]:
    """Return ``(gfa_path, fasta_path)`` pairs for converting diploid ``hifiasm`` hap1/hap2 GFAs to FASTA."""
    pref = str(out_prefix)
    return (
        (f"{pref}.bp.hap1.p_ctg.gfa", f"{pref}.hap1.fa"),
        (f"{pref}.bp.hap2.p_ctg.gfa", f"{pref}.hap2.fa"),
    )


@dataclass(frozen=True)
class MinigraphCommandPlan:
    """Command specification for aligning long reads to an HPRC ``minigraph`` pangenome GFA."""

    argv: tuple[str, ...]
    out_gaf: str
    pangenome_gfa: str
    reads_fq: str
    threads: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "argv": list(self.argv),
            "out_gaf": self.out_gaf,
            "pangenome_gfa": self.pangenome_gfa,
            "reads_fq": self.reads_fq,
            "threads": self.threads,
        }


def build_minigraph_pangenome_commands(
    reads_fq: str | Path,
    pangenome_gfa: str | Path,
    out_gaf: str | Path,
    *,
    threads: int = 32,
) -> MinigraphCommandPlan:
    """Construct ``minigraph -cx lr --ds`` pangenome alignment command plan (writes GAF to stdout -> ``out_gaf``)."""
    if threads < 1:
        raise ValueError("threads must be >= 1")
    argv = ("minigraph", "-cx", "lr", "--ds", "-t", str(threads), str(pangenome_gfa), str(reads_fq))
    return MinigraphCommandPlan(
        argv=argv,
        out_gaf=str(out_gaf),
        pangenome_gfa=str(pangenome_gfa),
        reads_fq=str(reads_fq),
        threads=threads,
    )


def _mhc_superlocus_for_build(genome_build: str) -> tuple[str, int, int]:
    if genome_build.upper() in ("GRCH37", "HG19", "B37"):
        return GRCH37_MHC_LOCUS
    return GRCH38_MHC_LOCUS


def build_q3_q4_refinement_regions(
    quadrant_partition: QuadrantPartition,
    *,
    candidate_somatic_vcfs: Sequence[str | Path] = (),
    paralog_guard_pad_bp: int = 500,
    contig_lengths: Mapping[str, int] | None = None,
    global_stats: GlobalAlignmentStats | str | Path | None = None,
) -> tuple[tuple[str, int, int], ...]:
    """Build merged target regions for Q2/Q3/Q4 + candidate-site personal-reference refinement.

    Enforces three critical biological invariants (#104):
    1. **High-MAPQ paralog guard**: includes ``±paralog_guard_pad_bp`` (default ``±500 bp``) around
       every candidate somatic SNV/indel so high-MAPQ GRCh38 paralog artifacts are caught.
    2. **Multi-sample / longitudinal union invariant**: accepts all specimen somatic VCFs for a
       patient and unions every candidate site so zero-alt recounts remain intact across specimens.
    3. **Indivisible MHC superlocus**: always includes the entire ``chr6:28.5–33.6M`` (GRCh38) or
       ``6:28–34M`` (GRCh37) superlocus intact so HLA-A/B/C and pseudogenes are never separated.
    """
    if global_stats is not None:
        validate_consumer_subset_input(
            "personal_ref_confirm",
            input_kind="hard_locus_full_pileup",
            includes_spanning_reads=True,
            global_stats=global_stats,
            pad_bp=paralog_guard_pad_bp,
        )
    elif paralog_guard_pad_bp < 500:
        raise ValueError(f"paralog_guard_pad_bp must be >= 500; got {paralog_guard_pad_bp}")

    intervals: list[tuple[str, int, int]] = list(quadrant_partition.hard_locus_padded_intervals)
    intervals.append(_mhc_superlocus_for_build(quadrant_partition.policy.genome_build))
    for vcf in candidate_somatic_vcfs:
        intervals.extend(load_vcf_site_intervals(vcf, pad_bp=paralog_guard_pad_bp))
    return merge_genomic_intervals(intervals, contig_lengths=contig_lengths)


@dataclass(frozen=True)
class PersonalMhcContigHit:
    """One diploid ``hifiasm`` normal contig overlapping the patient's ``chr6p`` MHC superlocus."""

    contig_name: str
    contig_length: int
    ref_chrom: str
    ref_start: int
    ref_end: int
    overlap_bp: int
    mapq: int
    strand: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _open_text_maybe_gz(path: Path):
    return gzip.open(path, "rt", encoding="utf-8", errors="replace") if path.suffix == ".gz" else path.open("r", encoding="utf-8", errors="replace")


def _is_hla_or_mhc_alt_contig(contig: str) -> bool:
    u = contig.upper()
    return (
        u.startswith("HLA-")
        or "_MHC" in u
        or (u.startswith("CHR6_") and u.endswith("_ALT"))
        or "GL00025" in u
        or "KI270758" in u
    )


def extract_personal_mhc_contigs(
    assembly_paf: str | Path,
    assembly_fasta: str | Path,
    out_fasta: str | Path,
    *,
    genome_build: str = "GRCh38",
    min_mapq: int = 20,
    min_overlap_bp: int = 5_000,
) -> tuple[PersonalMhcContigHit, ...]:
    """Extract full-length diploid personal ``chr6p`` MHC contigs from ``hifiasm`` PAF + FASTA.

    Scans ``assembly_paf`` (normal diploid assembly aligned to GRCh38/GRCh37) for contigs
    overlapping the indivisible MHC superlocus (``chr6:28.5–33.6M`` on GRCh38; ``6:28–34M`` on
    GRCh37) with ``mapq >= min_mapq`` and ``overlap_bp >= min_overlap_bp``, then writes the
    complete contig sequences from ``assembly_fasta`` to ``out_fasta``.
    """
    mhc_chrom, mhc_start, mhc_end = _mhc_superlocus_for_build(genome_build)
    accepted_chroms = {mhc_chrom, mhc_chrom.removeprefix("chr"), f"chr{mhc_chrom.removeprefix('chr')}"}

    best_hit_by_contig: dict[str, PersonalMhcContigHit] = {}
    with _open_text_maybe_gz(Path(assembly_paf)) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 12:
                continue
            qname = cols[0]
            qlen = int(cols[1])
            strand = cols[4]
            tname = cols[5]
            tstart = int(cols[7])
            tend = int(cols[8])
            mapq = int(cols[11])
            if tname not in accepted_chroms or mapq < min_mapq:
                continue
            ov = min(tend, mhc_end) - max(tstart, mhc_start)
            if ov < min_overlap_bp:
                continue
            hit = PersonalMhcContigHit(
                contig_name=qname,
                contig_length=qlen,
                ref_chrom=tname,
                ref_start=tstart,
                ref_end=tend,
                overlap_bp=ov,
                mapq=mapq,
                strand=strand,
            )
            prev = best_hit_by_contig.get(qname)
            if prev is None or hit.overlap_bp > prev.overlap_bp:
                best_hit_by_contig[qname] = hit

    wanted = set(best_hit_by_contig)
    out_p = Path(out_fasta)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    written_contigs: set[str] = set()
    with _open_text_maybe_gz(Path(assembly_fasta)) as src, out_p.open("w", encoding="utf-8") as dst:
        keep_current = False
        for line in src:
            if line.startswith(">"):
                cname = line[1:].strip().split()[0]
                keep_current = cname in wanted
                if keep_current:
                    written_contigs.add(cname)
                    dst.write(line)
            elif keep_current:
                dst.write(line)

    missing = wanted - written_contigs
    if missing:
        raise KeyError(f"MHC contigs from PAF missing in assembly FASTA {assembly_fasta}: {sorted(missing)}")
    return tuple(sorted(best_hit_by_contig.values(), key=lambda h: (h.ref_start, h.contig_name)))


def extract_indivisible_mhc_reads(
    align_path: str | Path,
    out_align: str | Path,
    *,
    global_stats: GlobalAlignmentStats | str | Path,
    genome_build: str = "GRCh38",
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> EmittedPartitionArtifact:
    """Extract the ENTIRE indivisible ``chr6p`` MHC superlocus + HLA/alt decoys + unmapped reads.

    Prevents ``HLA-A/B/C`` pseudogene paralog leakage (``HLA-H/J/K/L/G``) by never extracting
    individual HLA gene windows independently before competitive realignment to personal diploid
    MHC contigs (#104).
    """
    validate_consumer_subset_input(
        "mhc_hla_profile",
        input_kind="hard_locus_full_pileup",
        includes_spanning_reads=True,
        global_stats=global_stats,
    )
    in_p = Path(align_path)
    out_p = Path(out_align)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    is_cram = out_p.suffix == ".cram"
    if (is_cram or in_p.suffix == ".cram") and not reference_fasta:
        raise ValueError("CRAM MHC superlocus extraction requires reference_fasta")

    mhc_chrom, mhc_start, mhc_end = _mhc_superlocus_for_build(genome_build)
    idx_p = Path(f"{out_p}.{'crai' if is_cram else 'bai'}")
    t_in = str(max(1, threads // 2))
    t_out = str(max(1, threads - max(1, threads // 2)))

    view_cmd = ["samtools", "view", "-h", "-@", t_in]
    if reference_fasta:
        view_cmd.extend(["-T", str(reference_fasta)])
    view_cmd.append(str(in_p))

    retained = 0
    with tempfile.TemporaryDirectory(prefix="magnetar-mhc-extract-") as tmpdir:
        sort_cmd = ["samtools", "sort", "-@", t_out, "--write-index", "-T", str(Path(tmpdir) / "sort")]
        if is_cram:
            sort_cmd.extend(["-O", "cram,version=3.1", "--reference", str(reference_fasta)])
        else:
            sort_cmd.extend(["-O", "bam", "-l", "1"])
        sort_cmd.extend(["-o", f"{out_p}##idx##{idx_p}", "-"])

        with (
            subprocess.Popen(view_cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as src_proc,
            subprocess.Popen(sort_cmd, stdin=subprocess.PIPE, text=True, bufsize=1 << 20) as dst_proc,
        ):
            assert src_proc.stdout is not None
            assert dst_proc.stdin is not None
            for line in src_proc.stdout:
                if line.startswith("@"):
                    dst_proc.stdin.write(line)
                    continue
                parts = line.split("\t", 6)
                if len(parts) < 6:
                    continue
                flag = int(parts[1])
                chrom = parts[2]
                pos0 = max(0, int(parts[3]) - 1)
                keep = (
                    bool(flag & 0x4)
                    or chrom == "*"
                    or _is_hla_or_mhc_alt_contig(chrom)
                    or (chrom == mhc_chrom and mhc_start <= pos0 < mhc_end)
                )
                if keep:
                    dst_proc.stdin.write(line)
                    retained += 1
            dst_proc.stdin.close()
            dst_rc = dst_proc.wait()
            src_rc = src_proc.wait()
            if src_rc != 0 or dst_rc != 0:
                raise RuntimeError(f"Indivisible MHC extraction failed (view rc={src_rc}, sort rc={dst_rc})")

    if not idx_p.is_file():
        subprocess.run(["samtools", "index", "-@", str(max(1, threads)), str(out_p)], check=True)
    subprocess.run(["samtools", "quickcheck", "-v", str(out_p)], check=True)

    gstats_path = str(global_stats) if isinstance(global_stats, (str, Path)) else None
    return EmittedPartitionArtifact(
        name="indivisible_mhc_superlocus",
        path=str(out_p),
        input_kind="hard_locus_full_pileup",
        read_count=retained,
        size_bytes=out_p.stat().st_size,
        sha256=compute_file_sha256(out_p),
        includes_spanning_reads=True,
        post_hiphase=False,
        pad_bp=0,
        global_stats_path=gstats_path,
    )


@dataclass(frozen=True)
class CompetitiveRealignmentEvidence:
    """Competitive alignment evidence for one candidate somatic variant against GRCh38 vs personal normal."""

    variant_id: str
    chrom: str
    pos: int
    ref: str
    alt: str
    quadrant: str
    grch38_alignment_score: int
    personal_normal_alignment_score: int
    grch38_mapq: int
    personal_normal_mapq: int
    pangenome_alignment_score: int | None = None
    normal_supporting_reads_personal: int = 0
    present_in_personal_normal_assembly: bool = False
    normal_cn: int = 2
    tumor_ref_reads: int = 0
    tumor_alt_reads: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefinedSomaticCall:
    """Refined somatic decision with explicit germline-CN!=2 clonal CCF guard."""

    variant_id: str
    chrom: str
    pos: int
    quadrant: str
    status: str
    score_delta_personal_vs_grch38: int
    exclude_from_clonal_ccf_fit: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RefinementReport:
    """Structured summary of personal-normal & pangenome Q3/Q4 competitive realignment."""

    schema: str
    total_candidates: int
    confirmed_somatic: int
    germline_paralog_artifacts: int
    ambiguous_segdups: int
    flagged_exclude_from_clonal_ccf: int
    calls: tuple[RefinedSomaticCall, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "total_candidates": self.total_candidates,
            "confirmed_somatic": self.confirmed_somatic,
            "germline_paralog_artifacts": self.germline_paralog_artifacts,
            "ambiguous_segdups": self.ambiguous_segdups,
            "flagged_exclude_from_clonal_ccf": self.flagged_exclude_from_clonal_ccf,
            "calls": [c.to_dict() for c in self.calls],
        }


def evaluate_competitive_realignment_filter(
    evidences: Sequence[CompetitiveRealignmentEvidence],
    *,
    paralog_score_margin: int = 10,
    min_normal_support: int = 2,
    low_mapq_threshold: int = 20,
) -> RefinementReport:
    """Classify candidate somatic loci via competitive GRCh38 vs personal-normal/pangenome scores.

    - Flags ``germline_paralog_artifact`` when reads supporting the candidate align better to the
      patient's diploid personal normal (or HPRC pangenome) by ``>= paralog_score_margin`` AND
      normal evidence confirms the germline allele.
    - Flags ``ambiguous_segdup`` when Q3/Q4 loci remain low-MAPQ across both references without
      personal-normal resolution.
    - Enforces the **germline-CN≠2 guard**: any confirmed somatic SNV in a Q3 germline-duplicated
      segdup where ``normal_cn != 2`` is kept in the somatic callset with
      ``exclude_from_clonal_ccf_fit=True`` so clonal CCF modeling is not biased by assumed diploid CN.
    """
    calls: list[RefinedSomaticCall] = []
    n_confirmed = 0
    n_paralog = 0
    n_ambig = 0
    n_ccf_excl = 0

    for ev in evidences:
        best_personal = ev.personal_normal_alignment_score
        if ev.pangenome_alignment_score is not None and ev.pangenome_alignment_score > best_personal:
            best_personal = ev.pangenome_alignment_score
        delta = best_personal - ev.grch38_alignment_score
        normal_confirmed = (
            ev.present_in_personal_normal_assembly
            or ev.normal_supporting_reads_personal >= min_normal_support
        )

        if delta >= paralog_score_margin and normal_confirmed:
            status = "germline_paralog_artifact"
            exclude_ccf = True
            reason = (
                f"personal_normal_or_pangenome_score_delta=+{delta} (>={paralog_score_margin}) "
                f"with germline normal support (reads={ev.normal_supporting_reads_personal}, "
                f"in_asm={ev.present_in_personal_normal_assembly})"
            )
            n_paralog += 1
        elif (
            ev.quadrant in ("Q3", "Q4")
            and ev.grch38_mapq < low_mapq_threshold
            and ev.personal_normal_mapq < low_mapq_threshold
        ):
            status = "ambiguous_segdup"
            exclude_ccf = True
            reason = (
                f"low_mapq_on_both_references (grch38_mapq={ev.grch38_mapq}, "
                f"personal_mapq={ev.personal_normal_mapq}) in {ev.quadrant}"
            )
            n_ambig += 1
        else:
            status = "confirmed_somatic"
            n_confirmed += 1
            if ev.normal_cn != 2 and ev.quadrant in ("Q3", "Q4"):
                exclude_ccf = True
                reason = (
                    f"confirmed_somatic_in_germline_cn_{ev.normal_cn}_segdup "
                    "(kept in somatic VCF; excluded from diploid clonal CCF mixture fit)"
                )
            else:
                exclude_ccf = False
                reason = "confirmed_somatic"

        if exclude_ccf:
            n_ccf_excl += 1
        calls.append(
            RefinedSomaticCall(
                variant_id=ev.variant_id,
                chrom=ev.chrom,
                pos=ev.pos,
                quadrant=ev.quadrant,
                status=status,
                score_delta_personal_vs_grch38=delta,
                exclude_from_clonal_ccf_fit=exclude_ccf,
                reason=reason,
            )
        )

    return RefinementReport(
        schema=PERSONAL_REF_SCHEMA,
        total_candidates=len(calls),
        confirmed_somatic=n_confirmed,
        germline_paralog_artifacts=n_paralog,
        ambiguous_segdups=n_ambig,
        flagged_exclude_from_clonal_ccf=n_ccf_excl,
        calls=tuple(calls),
    )
