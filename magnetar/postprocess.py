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

"""Unified single-command post-NGS orchestrator for ``magnetar``.

Replaces manual multi-command chaining (``magnetar consensus`` +
``magnetar sleuth`` + ``magnetar benchmark`` + ``magnetar assemble`` +
``vaxrank``) with one clean, repeatable pipeline step that:

1. Reconciles multi-assay somatic SNV/indel and SV VCFs when >1 VCF exists.
2. Runs holistic QC, lineage confirmation, driver/immune-escape audit, and
   bulk-RNA TME deconvolution (``magnetar.sleuth`` + ``pirlygenes``).
3. Benchmarks somatic SNV/indel and SV calls against truth VCFs automatically
   whenever a ``PatientManifest`` declares ``truth_somatic_vcf`` / ``truth_sv_vcf``.
4. Assembles canonical OpenVax / Vaxrank inputs (wiring patient HLA alleles,
   MHC allele status, cancer type, purity, germline VCF, SV VCF, fusions, TPM).
5. Optionally invokes ``vaxrank`` while automatically preserving standalone
   **Isovar** (``isovar/<sample>.isovar.csv``), **Topiary**
   (``topiary/<sample>.epitopes.tsv``, ``topiary/<sample>.neoepitopes.csv``),
   and **Vaxrank** (``vaxrank/`` + ``tumor_board_dossier.json``) outputs in a
   single unified pass.
"""

from __future__ import annotations

import bisect
import gzip
import json
import re
import shutil
import subprocess
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .assemble import (
    AssembledVaxrankInputs,
    assemble_vaxrank_inputs,
    build_vaxrank_command,
    run_vaxrank,
)
from .compare import benchmark_against_truth
from .consensus import _open_vcf_text, canonical_chrom
from .manifest import PatientManifest, load_patient_manifest
from .planner import PipelineInputs
from .sleuth import HolisticSleuthReport, run_holistic_sleuth

POSTPROCESS_SUMMARY_SCHEMA = "magnetar.postprocess_summary.v1"


def extract_coding_exons_bed(
    gtf_path: str | Path,
    out_bed: str | Path,
    *,
    pad_bp: int = 25,
    feature_types: tuple[str, ...] = ("CDS", "start_codon", "stop_codon"),
) -> tuple[Path, int]:
    """Build a sorted, merged 0-based BED of coding exons ± ``pad_bp`` from a GENCODE/Ensembl GTF.

    Pre-filtering high-TMB whole-genome somatic VCFs (~30k-100k SNVs) to coding exons ± 25 bp
    cuts downstream ``varcode`` / ``isovar`` / ``topiary`` / ``vaxrank`` runtime by ~15-30x
    with zero loss of coding or canonical/extended splice-site neoantigens (while leaving the
    full WGS VCF untouched for TMB, mutational signatures, and truth benchmarking).
    """
    src = Path(gtf_path).expanduser().resolve()
    dst = Path(out_bed).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    wanted = set(feature_types)
    raw_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)

    opener = gzip.open if src.suffix == ".gz" else open
    with opener(src, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 6)
            if len(parts) < 5 or parts[2] not in wanted:
                continue
            chrom = parts[0]
            start = max(0, int(parts[3]) - 1 - pad_bp)
            end = int(parts[4]) + pad_bp
            raw_intervals[chrom].append((start, end))

    merged_count = 0
    with open(dst, "w", encoding="utf-8") as oh:
        for chrom in sorted(raw_intervals):
            ivs = sorted(raw_intervals[chrom])
            cur_s, cur_e = ivs[0]
            for s, e in ivs[1:]:
                if s <= cur_e:
                    cur_e = max(cur_e, e)
                else:
                    oh.write(f"{chrom}\t{cur_s}\t{cur_e}\n")
                    merged_count += 1
                    cur_s, cur_e = s, e
            oh.write(f"{chrom}\t{cur_s}\t{cur_e}\n")
            merged_count += 1
    return dst, merged_count


def _normalize_vcf_allele(chrom: str, pos: int, ref: str, alt: str) -> tuple[str, int, str, str]:
    """Minimal trimmed representation of a single VCF allele for overlap matching."""
    r = ref.upper()
    a = alt.upper()
    p = pos
    if not a or a.startswith("<") or "[" in a or "]" in a or a == "*":
        return (chrom, p, r, a)
    while len(r) > 1 and len(a) > 1 and r[-1] == a[-1]:
        r = r[:-1]
        a = a[:-1]
    while len(r) > 1 and len(a) > 1 and r[0] == a[0]:
        r = r[1:]
        a = a[1:]
        p += 1
    return (chrom, p, r, a)


def _write_vcf_lines(
    dst: Path,
    lines: Sequence[str] | Any,
    *,
    require_bgzf: bool = False,
    build_index: bool = False,
) -> tuple[bool, bool]:
    """Write VCF lines to ``dst``, using BGZF when ``dst`` ends with ``.gz`` and bgzip/bcftools is available.

    Returns ``(is_bgzf, indexed)``.
    """
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.suffix != ".gz":
        with open(dst, "wt", encoding="utf-8") as ofh:
            ofh.writelines(lines)
        return False, False

    bgzip = shutil.which("bgzip")
    bcftools = shutil.which("bcftools")
    if bgzip:
        with open(dst, "wb") as out_bin:
            proc = subprocess.Popen(
                [bgzip, "-c"],
                stdin=subprocess.PIPE,
                stdout=out_bin,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
            )
            assert proc.stdin is not None
            try:
                for line in lines:
                    proc.stdin.write(line)
            finally:
                proc.stdin.close()
            err = proc.stderr.read() if proc.stderr is not None else ""
            rc = proc.wait()
            if rc != 0:
                dst.unlink(missing_ok=True)
                raise RuntimeError(f"bgzip failed writing {dst} (rc={rc}): {err.strip()}")
        is_bgzf = True
    elif bcftools:
        proc = subprocess.Popen(
            [bcftools, "view", "-Oz", "-o", str(dst), "-"],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        assert proc.stdin is not None
        try:
            for line in lines:
                proc.stdin.write(line)
        finally:
            proc.stdin.close()
        err = proc.stderr.read() if proc.stderr is not None else ""
        rc = proc.wait()
        if rc != 0:
            dst.unlink(missing_ok=True)
            raise RuntimeError(f"bcftools BGZF write failed for {dst} (rc={rc}): {err.strip()}")
        is_bgzf = True
    else:
        if require_bgzf or build_index:
            raise RuntimeError(
                f"BGZF output/indexing requested for {dst}, but neither bgzip nor bcftools is installed."
            )
        with gzip.open(dst, "wt", encoding="utf-8") as ofh:
            for line in lines:
                ofh.write(line)
        is_bgzf = False

    indexed = False
    if is_bgzf:
        tabix = shutil.which("tabix")
        if tabix:
            idx_proc = subprocess.run([tabix, "-f", "-p", "vcf", str(dst)], capture_output=True, text=True, check=False)
            if idx_proc.returncode == 0 and Path(f"{dst}.tbi").is_file():
                # Verify the index is readable with a header/contig lookup (#154)
                chk = subprocess.run([tabix, "-l", str(dst)], capture_output=True, text=True, check=False)
                indexed = chk.returncode == 0
            elif build_index:
                raise RuntimeError(f"tabix indexing failed for {dst}: {idx_proc.stderr.strip()}")
        elif bcftools:
            idx_proc = subprocess.run([bcftools, "index", "-f", "-t", str(dst)], capture_output=True, text=True, check=False)
            if idx_proc.returncode == 0 and Path(f"{dst}.tbi").is_file():
                chk = subprocess.run([bcftools, "index", "-s", str(dst)], capture_output=True, text=True, check=False)
                indexed = chk.returncode == 0
            elif build_index:
                raise RuntimeError(f"bcftools index failed for {dst}: {idx_proc.stderr.strip()}")
        elif build_index:
            raise RuntimeError(f"Index requested for {dst}, but neither tabix nor bcftools is installed.")
    return is_bgzf, indexed


def prefilter_vcf_to_bed(
    vcf_in: str | Path,
    bed_path: str | Path,
    vcf_out: str | Path,
    *,
    backend: str = "auto",
    require_index: bool = False,
) -> tuple[Path, int, int]:
    """Restrict a WGS somatic SNV/indel VCF to half-open BED intervals in ``bed_path``.

    Uses exact 0-based half-open interval overlap (``interval_start < var_end0`` and
    ``interval_end > var_pos0``), matching ``bcftools view -R``. Raises explicitly if
    ``bcftools`` fails rather than silently switching algorithms or writing non-BGZF gzip (#154).
    Returns ``(vcf_out, kept_count, total_count)``.
    """
    src = Path(vcf_in).expanduser().resolve()
    bed = Path(bed_path).expanduser().resolve()
    dst = Path(vcf_out).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if backend not in ("auto", "bcftools", "python"):
        raise ValueError(f"Invalid backend {backend!r}; expected 'auto', 'bcftools', or 'python'")

    intervals_by_chrom: dict[str, tuple[list[int], list[int]]] = {}
    raw_by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with open(bed, encoding="utf-8") as bfh:
        for line in bfh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            s_i, e_i = int(parts[1]), int(parts[2])
            if e_i <= s_i:
                continue
            c = canonical_chrom(parts[0])
            raw_by_chrom[c].append((s_i, e_i))
    for c, ivs in raw_by_chrom.items():
        ivs.sort()
        starts: list[int] = []
        ends: list[int] = []
        for s, e in ivs:
            if starts and s <= ends[-1]:
                ends[-1] = max(ends[-1], e)
            else:
                starts.append(s)
                ends.append(e)
        intervals_by_chrom[c] = (starts, ends)

    total = 0
    kept = 0
    bcftools = shutil.which("bcftools")
    indexed = (src.with_suffix(src.suffix + ".tbi").is_file() or src.with_suffix(src.suffix + ".csi").is_file())
    use_bcftools = backend == "bcftools" or (backend == "auto" and bool(bcftools) and indexed and dst.suffix == ".gz")
    if use_bcftools:
        if not bcftools:
            raise RuntimeError("bcftools backend requested for prefilter_vcf_to_bed, but bcftools is not on PATH.")
        out_flag = "-Oz" if dst.suffix == ".gz" else "-Ov"
        proc = subprocess.run(
            [bcftools, "view", "-R", str(bed), out_flag, "-o", str(dst), str(src)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"bcftools view -R failed for {src} against {bed} (rc={proc.returncode}): {proc.stderr.strip()}"
            )
        if dst.suffix == ".gz":
            tabix = shutil.which("tabix")
            if tabix:
                idx_p = subprocess.run([tabix, "-f", "-p", "vcf", str(dst)], check=False, capture_output=True, text=True)
                if idx_p.returncode != 0 and require_index:
                    raise RuntimeError(f"tabix failed on {dst}: {idx_p.stderr.strip()}")
            elif require_index:
                idx_p = subprocess.run([bcftools, "index", "-f", "-t", str(dst)], check=False, capture_output=True, text=True)
                if idx_p.returncode != 0:
                    raise RuntimeError(f"bcftools index failed on {dst}: {idx_p.stderr.strip()}")
            if require_index and not Path(f"{dst}.tbi").is_file():
                raise RuntimeError(f"Expected tabix index missing for {dst}")
        with _open_vcf_text(src) as fh:
            total = sum(1 for ln in fh if ln and not ln.startswith("#"))
        with _open_vcf_text(dst) as fh:
            kept = sum(1 for ln in fh if ln and not ln.startswith("#"))
        return dst, kept, total

    def _filtered_lines():
        nonlocal total, kept
        with _open_vcf_text(src) as ifh:
            for line in ifh:
                if not line or line.startswith("#"):
                    yield line
                    continue
                total += 1
                parts = line.split("\t", 4)
                if len(parts) < 4:
                    continue
                chrom = canonical_chrom(parts[0])
                pair = intervals_by_chrom.get(chrom)
                if pair is None:
                    continue
                starts_p, ends_p = pair
                pos0 = int(parts[1]) - 1
                end0 = pos0 + max(1, len(parts[3]))
                # Exact half-open overlap: starts_p[idx] < end0 and ends_p[idx] > pos0 (#154)
                idx = bisect.bisect_left(starts_p, end0) - 1
                if idx >= 0 and ends_p[idx] > pos0:
                    yield line
                    kept += 1

    _write_vcf_lines(dst, _filtered_lines(), require_bgzf=require_index, build_index=require_index)
    return dst, kept, total


def _parse_vcf_header_numbers(header_lines: Sequence[str]) -> tuple[dict[str, str], dict[str, str]]:
    """Extract Number=A/R/G metadata from ##INFO and ##FORMAT VCF header lines."""
    info_num: dict[str, str] = {"AC": "A", "AF": "A", "MLEAC": "A", "MLEAF": "A"}
    fmt_num: dict[str, str] = {"AD": "R", "ADF": "R", "ADR": "R", "AF": "A", "VAF": "A", "PL": "G", "GL": "G", "GP": "G"}
    id_re = re.compile(r"ID=([^,>]+)")
    num_re = re.compile(r"Number=([^,>]+)")
    for ln in header_lines:
        if ln.startswith("##INFO=<"):
            m_id = id_re.search(ln)
            m_num = num_re.search(ln)
            if m_id and m_num:
                info_num[m_id.group(1)] = m_num.group(1)
        elif ln.startswith("##FORMAT=<"):
            m_id = id_re.search(ln)
            m_num = num_re.search(ln)
            if m_id and m_num:
                fmt_num[m_id.group(1)] = m_num.group(1)
    return info_num, fmt_num


def _remap_multiallelic_germline_record(
    parts: list[str],
    kept_alt_indices: Sequence[int],
    info_numbers: Mapping[str, str],
    format_numbers: Mapping[str, str],
    *,
    strict: bool = False,
) -> str | None:
    """Prune somatic-overlapping ALT allele(s) from a multiallelic germline VCF record (#131).

    Preserves independent germline alleles, remaps ``ALT``, ``INFO`` (``Number=A``/``Number=R``),
    and per-sample ``FORMAT`` (``GT`` preserving phasing ``|`` vs ``/``, ``Number=A``,
    ``Number=R``, and diploid ``Number=G`` fields such as ``PL``/``GL``). Returns ``None`` if
    no sample retains a non-reference germline allele after pruning.
    """
    alts = parts[4].split(",")
    old_to_new: dict[int, int] = {0: 0}
    new_alts: list[str] = []
    for new_i, old_alt_1based in enumerate(kept_alt_indices, start=1):
        old_to_new[old_alt_1based] = new_i
        new_alts.append(alts[old_alt_1based - 1])

    kept_r_indices = [0, *kept_alt_indices]
    kept_a_indices = [idx - 1 for idx in kept_alt_indices]
    # Diploid genotype index mapping for Number=G: GL/PL index for (a, b) with a <= b is b*(b+1)//2 + a
    kept_g_indices: list[int] = []
    for b_pos, old_b in enumerate(kept_r_indices):
        for a_pos in range(b_pos + 1):
            old_a = kept_r_indices[a_pos]
            lo, hi = (old_a, old_b) if old_a <= old_b else (old_b, old_a)
            kept_g_indices.append(hi * (hi + 1) // 2 + lo)

    def _subset_csv(raw_val: str, indices: Sequence[int], tag: str) -> str:
        if raw_val == ".":
            return "."
        items = raw_val.split(",")
        if any(i >= len(items) for i in indices):
            if strict:
                raise ValueError(f"Cannot remap VCF tag {tag} with value {raw_val!r} for indices {indices}")
            return "."
        return ",".join(items[i] for i in indices)

    # Remap INFO column
    info_raw = parts[7]
    if info_raw and info_raw != ".":
        new_info_toks: list[str] = []
        for tok in info_raw.split(";"):
            if "=" not in tok:
                new_info_toks.append(tok)
                continue
            k, v = tok.split("=", 1)
            num_kind = info_numbers.get(k)
            if num_kind == "A":
                new_info_toks.append(f"{k}={_subset_csv(v, kept_a_indices, k)}")
            elif num_kind == "R":
                new_info_toks.append(f"{k}={_subset_csv(v, kept_r_indices, k)}")
            elif num_kind == "G":
                new_info_toks.append(f"{k}={_subset_csv(v, kept_g_indices, k)}")
            else:
                new_info_toks.append(tok)
        parts[7] = ";".join(new_info_toks)

    # Remap FORMAT + sample columns
    has_sample_cols = len(parts) >= 10
    any_sample_has_kept_alt = not has_sample_cols
    if has_sample_cols:
        fmt_keys = parts[8].split(":")
        for s_idx in range(9, len(parts)):
            vals = parts[s_idx].split(":")
            new_vals: list[str] = []
            sample_ploidy = 2
            for f_i, f_key in enumerate(fmt_keys):
                if f_i >= len(vals):
                    break
                val = vals[f_i]
                if f_key == "GT":
                    # Split preserving phasing separators ('|' or '/')
                    tokens = re.split(r"([|/])", val)
                    remapped_toks: list[str] = []
                    alleles_seen = 0
                    for tok in tokens:
                        if tok in ("|", "/"):
                            remapped_toks.append(tok)
                        elif tok == "." or tok == "":
                            remapped_toks.append(tok)
                            if tok == ".":
                                alleles_seen += 1
                        elif tok.isdigit():
                            alleles_seen += 1
                            old_a = int(tok)
                            if old_a in old_to_new:
                                new_a = old_to_new[old_a]
                                if new_a > 0:
                                    any_sample_has_kept_alt = True
                                remapped_toks.append(str(new_a))
                            else:
                                # Somatic-overlapping allele pruned from germline genotype -> reference (0)
                                remapped_toks.append("0")
                        else:
                            if strict:
                                raise ValueError(f"Unparseable GT token {tok!r} in {val!r}")
                            remapped_toks.append(".")
                    sample_ploidy = max(1, alleles_seen)
                    new_vals.append("".join(remapped_toks))
                else:
                    num_kind = format_numbers.get(f_key)
                    if num_kind == "A":
                        new_vals.append(_subset_csv(val, kept_a_indices, f_key))
                    elif num_kind == "R":
                        new_vals.append(_subset_csv(val, kept_r_indices, f_key))
                    elif num_kind == "G":
                        if sample_ploidy != 2:
                            if strict:
                                raise ValueError(
                                    f"Cannot remap non-diploid (ploidy={sample_ploidy}) Number=G tag {f_key!r}"
                                )
                            new_vals.append(".")
                        else:
                            new_vals.append(_subset_csv(val, kept_g_indices, f_key))
                    else:
                        new_vals.append(val)
            parts[s_idx] = ":".join(new_vals)

    if not any_sample_has_kept_alt:
        return None
    parts[4] = ",".join(new_alts)
    return "\t".join(parts) + "\n"


@dataclass(frozen=True)
class GermlinePrefilterResult:
    """Summary of scoping a whole-genome germline VCF to windows near somatic loci."""

    vcf_out: Path
    somatic_loci_count: int
    kept_count: int
    dropped_somatic_overlap_count: int
    trimmed_multiallelic_overlap_count: int = 0
    scope_mode: str = "fixed_window"
    exclusions: dict[str, int] = field(default_factory=dict)
    is_bgzf: bool = False
    indexed: bool = False


def prefilter_germline_near_somatic(
    germline_vcf: str | Path,
    somatic_vcf: str | Path,
    vcf_out: str | Path,
    *,
    coding_bed: str | Path | None = None,
    annotation_gtf: str | Path | None = None,
    pad_bp: int = 10_000,
    pass_only: bool = True,
    drop_somatic_overlaps: bool = True,
    strict_multiallelic: bool = False,
    require_index: bool = False,
) -> GermlinePrefilterResult:
    """Scope a phased germline VCF to windows around somatic calls with allele-specific deduplication.

    When ``annotation_gtf`` is supplied, somatic windows are expanded across the full genomic
    span of every overlapping GTF ``gene`` feature (plus ``±pad_bp``) so adjacent coding exons
    separated by long (>10 kb) introns preserve phased germline context (#131). Without
    ``annotation_gtf``, scoping is restricted to ``±pad_bp`` around each somatic locus (which
    does not cover cis-phased exons separated by introns larger than ``pad_bp``).

    For multiallelic germline sites overlapping a somatic variant, only the matching ALT allele
    is removed while independent germline alleles, phasing separators (``|``/``/``), and
    allele-indexed ``INFO``/``FORMAT`` fields are remapped (#131). Exact 0-based half-open
    coordinates are enforced throughout (#154).
    """
    germ_src = Path(germline_vcf).expanduser().resolve()
    som_src = Path(somatic_vcf).expanduser().resolve()
    dst = Path(vcf_out).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if pad_bp < 0:
        raise ValueError(f"pad_bp must be >= 0; got {pad_bp!r}")

    som_keys: set[tuple[str, int, str, str]] = set()
    raw_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with _open_vcf_text(som_src) as sfh:
        for line in sfh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 6)
            if len(parts) < 5:
                continue
            chrom = canonical_chrom(parts[0])
            pos = int(parts[1])
            ref = parts[3]
            # Exact 0-based half-open coordinates [pos0, end0) (#154)
            pos0 = pos - 1
            end0 = pos0 + max(1, len(ref))
            raw_windows[chrom].append((max(0, pos0 - pad_bp), end0 + pad_bp))
            for alt in parts[4].split(","):
                som_keys.add(_normalize_vcf_allele(chrom, pos, ref, alt))

    # Optionally expand somatic windows to full GTF gene spans so long-intron phased exons are kept (#131).
    scope_mode = "fixed_window"
    if annotation_gtf is not None and Path(annotation_gtf).expanduser().is_file():
        scope_mode = "gene_span_plus_pad"
        base_merged: dict[str, tuple[list[int], list[int]]] = {}
        for chrom, ivs in raw_windows.items():
            ivs_s = sorted(ivs)
            st_b: list[int] = []
            en_b: list[int] = []
            for s, e in ivs_s:
                if st_b and s <= en_b[-1]:
                    en_b[-1] = max(en_b[-1], e)
                else:
                    st_b.append(s)
                    en_b.append(e)
            base_merged[chrom] = (st_b, en_b)

        gtf_p = Path(annotation_gtf).expanduser().resolve()
        with _open_vcf_text(gtf_p) as gtf_fh:
            for line in gtf_fh:
                if not line or line.startswith("#"):
                    continue
                cols = line.split("\t", 6)
                if len(cols) < 5 or cols[2] != "gene":
                    continue
                c = canonical_chrom(cols[0])
                pair = base_merged.get(c)
                if pair is None:
                    continue
                g_s = max(0, int(cols[3]) - 1)
                g_e = int(cols[4])
                if g_e <= g_s:
                    continue
                st_b, en_b = pair
                idx = bisect.bisect_left(st_b, g_e) - 1
                if idx >= 0 and en_b[idx] > g_s:
                    raw_windows[c].append((max(0, g_s - pad_bp), g_e + pad_bp))

    merged_windows: dict[str, tuple[list[int], list[int]]] = {}
    for chrom, ivs in raw_windows.items():
        ivs.sort()
        starts: list[int] = []
        ends: list[int] = []
        for s, e in ivs:
            if starts and s <= ends[-1]:
                ends[-1] = max(ends[-1], e)
            else:
                starts.append(s)
                ends.append(e)
        merged_windows[chrom] = (starts, ends)

    coding_intervals: dict[str, tuple[list[int], list[int]]] | None = None
    if coding_bed is not None:
        raw_cod: dict[str, list[tuple[int, int]]] = defaultdict(list)
        with open(Path(coding_bed).expanduser().resolve(), encoding="utf-8") as bfh:
            for line in bfh:
                if not line.strip() or line.startswith(("#", "track", "browser")):
                    continue
                parts = line.split("\t")
                if len(parts) >= 3:
                    s_c, e_c = int(parts[1]), int(parts[2])
                    if e_c > s_c:
                        raw_cod[canonical_chrom(parts[0])].append((s_c, e_c))
        coding_intervals = {}
        for chrom, ivs in raw_cod.items():
            ivs.sort()
            starts_c: list[int] = []
            ends_c: list[int] = []
            for s, e in ivs:
                if starts_c and s <= ends_c[-1]:
                    ends_c[-1] = max(ends_c[-1], e)
                else:
                    starts_c.append(s)
                    ends_c.append(e)
            coding_intervals[chrom] = (starts_c, ends_c)

    def _in_intervals(table: dict[str, tuple[list[int], list[int]]], chrom: str, pos0: int, end0: int) -> bool:
        pair = table.get(chrom)
        if pair is None:
            return False
        starts_t, ends_t = pair
        # Exact half-open overlap: starts_t[idx] < end0 and ends_t[idx] > pos0 (#154)
        idx = bisect.bisect_left(starts_t, end0) - 1
        return idx >= 0 and ends_t[idx] > pos0

    kept = 0
    dropped_overlap = 0
    trimmed_multiallelic = 0
    exclusions: dict[str, int] = {
        "non_pass_filter": 0,
        "outside_somatic_window": 0,
        "outside_coding_bed": 0,
        "somatic_overlap_dropped": 0,
        "somatic_overlap_trimmed_multiallelic": 0,
    }
    header_lines: list[str] = []
    info_numbers: dict[str, str] = {}
    fmt_numbers: dict[str, str] = {}
    header_parsed = False

    def _germline_lines():
        nonlocal kept, dropped_overlap, trimmed_multiallelic, info_numbers, fmt_numbers, header_parsed
        with _open_vcf_text(germ_src) as gfh:
            for line in gfh:
                if not line or line.startswith("#"):
                    header_lines.append(line)
                    yield line
                    continue
                if not header_parsed:
                    info_numbers, fmt_numbers = _parse_vcf_header_numbers(header_lines)
                    header_parsed = True
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) < 8:
                    continue
                if pass_only and parts[6] not in ("PASS", "."):
                    exclusions["non_pass_filter"] += 1
                    continue
                chrom = canonical_chrom(parts[0])
                pos = int(parts[1])
                ref = parts[3]
                pos0 = pos - 1
                end0 = pos0 + max(1, len(ref))
                if not _in_intervals(merged_windows, chrom, pos0, end0):
                    exclusions["outside_somatic_window"] += 1
                    continue
                if coding_intervals is not None and not _in_intervals(coding_intervals, chrom, pos0, end0):
                    exclusions["outside_coding_bed"] += 1
                    continue
                if drop_somatic_overlaps:
                    alts = parts[4].split(",")
                    kept_alt_indices = [
                        idx
                        for idx, alt in enumerate(alts, start=1)
                        if _normalize_vcf_allele(chrom, pos, ref, alt) not in som_keys
                    ]
                    if len(kept_alt_indices) == 0:
                        dropped_overlap += 1
                        exclusions["somatic_overlap_dropped"] += 1
                        continue
                    if len(kept_alt_indices) < len(alts):
                        remapped = _remap_multiallelic_germline_record(
                            list(parts),
                            kept_alt_indices,
                            info_numbers,
                            fmt_numbers,
                            strict=strict_multiallelic,
                        )
                        if remapped is None:
                            dropped_overlap += 1
                            exclusions["somatic_overlap_dropped"] += 1
                            continue
                        trimmed_multiallelic += 1
                        exclusions["somatic_overlap_trimmed_multiallelic"] += 1
                        yield remapped
                        kept += 1
                        continue
                yield line
                kept += 1

    is_bgzf, indexed = _write_vcf_lines(dst, _germline_lines(), require_bgzf=require_index, build_index=require_index)

    return GermlinePrefilterResult(
        vcf_out=dst,
        somatic_loci_count=len(som_keys),
        kept_count=kept,
        dropped_somatic_overlap_count=dropped_overlap,
        trimmed_multiallelic_overlap_count=trimmed_multiallelic,
        scope_mode=scope_mode,
        exclusions=exclusions,
        is_bgzf=is_bgzf,
        indexed=indexed,
    )


def sanitize_sv_vcf_for_varcode(
    sv_vcf_in: str | Path,
    sv_vcf_out: str | Path,
) -> tuple[Path, int, int]:
    """Rewrite ``REF=N`` sequence-resolved ``SVTYPE=INS`` records to symbolic ``ALT=<INS>`` losslessly (#223).

    Long-read SV callers (Severus, Sniffles2, CuteSV) emit resolved insertions with
    ``REF=N`` and an explicit nucleotide sequence in ``ALT`` alongside ``INFO/SVTYPE=INS``.
    ``varcode`` / ``vaxrank`` currently classify records as structural variants only
    from symbolic/breakend ``ALT`` syntax and raise ``Invalid character(s) in
    nucleotide string: N`` on resolved ``REF=N`` insertions.

    Only records explicitly declaring ``SVTYPE=INS`` with a single literal nucleotide ``ALT``
    are rewritten to ``ALT=<INS>``, and the exact original inserted sequence is preserved in
    ``INFO/MAGNETAR_ORIG_ALT=<seq>`` so conversion is reversible and non-INS ``REF=N`` records
    (e.g. ``REF=N ALT=C`` without ``SVTYPE=INS``) are never misclassified as insertions.
    Returns ``(sv_vcf_out, rewritten_count, total_count)``.
    """
    src = Path(sv_vcf_in).expanduser().resolve()
    dst = Path(sv_vcf_out).expanduser().resolve()
    dst.parent.mkdir(parents=True, exist_ok=True)
    rewritten = 0
    total = 0
    orig_alt_header = (
        '##INFO=<ID=MAGNETAR_ORIG_ALT,Number=1,Type=String,'
        'Description="Original sequence-resolved ALT preserved before varcode symbolic <INS> normalization">\n'
    )
    has_orig_alt_header = False
    out_open = gzip.open if dst.suffix == ".gz" else open
    with _open_vcf_text(src) as ih, out_open(dst, "wt", encoding="utf-8") as oh:
        for line in ih:
            if not line:
                continue
            if line.startswith("##"):
                if "ID=MAGNETAR_ORIG_ALT," in line:
                    has_orig_alt_header = True
                oh.write(line)
                continue
            if line.startswith("#CHROM"):
                if not has_orig_alt_header:
                    oh.write(orig_alt_header)
                    has_orig_alt_header = True
                oh.write(line)
                continue
            if line.startswith("#"):
                oh.write(line)
                continue
            total += 1
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 8 and parts[3].upper() == "N":
                alt = parts[4].strip()
                info_tokens = [tok for tok in parts[7].split(";") if tok and tok != "."]
                svtype = ""
                for tok in info_tokens:
                    if tok.startswith("SVTYPE="):
                        svtype = tok.split("=", 1)[1].strip().upper()
                        break
                is_literal_dna = bool(
                    alt
                    and "," not in alt
                    and not alt.startswith("<")
                    and "[" not in alt
                    and "]" not in alt
                    and set(alt.upper()) <= {"A", "C", "G", "T", "N"}
                )
                if svtype == "INS" and is_literal_dna:
                    if not any(tok.startswith("MAGNETAR_ORIG_ALT=") for tok in info_tokens):
                        info_tokens.append(f"MAGNETAR_ORIG_ALT={alt}")
                    parts[4] = "<INS>"
                    parts[7] = ";".join(info_tokens)
                    rewritten += 1
            oh.write("\t".join(parts) + "\n")
    return dst, rewritten, total


@dataclass(frozen=True)
class PostprocessResult:
    """Consolidated receipt from the unified post-NGS -> Isovar/Topiary/Vaxrank chain."""

    schema: str = POSTPROCESS_SUMMARY_SCHEMA
    sample: str = "patient"
    output_dir: str = ""
    assembled: dict[str, Any] = field(default_factory=dict)
    sleuth_verdict: str | None = None
    sleuth_json_path: str | None = None
    sleuth_md_path: str | None = None
    benchmark_reports: dict[str, str] = field(default_factory=dict)
    vaxrank_command: tuple[str, ...] = field(default_factory=tuple)
    vaxrank_executed: bool = False
    isovar_csv_path: str | None = None
    topiary_epitopes_path: str | None = None
    topiary_neoepitopes_path: str | None = None
    vaxrank_output_dir: str | None = None
    summary_path: str | None = None
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            **asdict(self),
            "vaxrank_command": list(self.vaxrank_command),
            "warnings": list(self.warnings),
        }


def evaluate_sample(
    assembled: AssembledVaxrankInputs,
    inputs: PipelineInputs,
    *,
    specimen_type: str = "tissue",
    for_ranking: bool = False,
) -> HolisticSleuthReport:
    """Review one specimen using the same inputs as downstream ranking.

    Parameters
    ----------
    assembled, inputs
        Current artifacts and their selected patient inputs.
    specimen_type
        Tissue or other recorded specimen type.
    for_ranking
        Stop on a QC alert or inconclusive assessment after writing diagnostics.

    Returns
    -------
    HolisticSleuthReport
        Findings, coverage of individual checks and inferred lineage.
    """
    root = Path(assembled.output_dir)
    selected = assembled.discovered_outputs
    # Phasing transforms an existing call set. It does not add a fingerprint.
    germline = [root / path for path in selected.get("germline_vcf", [])]
    originals = [p for p in germline if not any(
        tag in str(p.relative_to(root)).lower() for tag in ("phased", "hiphase", "longphase")
    )]
    fingerprints = originals or germline[:1]
    somatic = [root / p for p in selected.get("somatic_vcf", []) if "consensus" not in Path(p).parts]
    context = selected.get("trufflepig", [])
    if len(context) > 1:
        raise ValueError("Multiple Trufflepig reports. Select one specimen and visit for QC.")
    dest = root / "sleuth"
    report = run_holistic_sleuth(
        sample=assembled.sample,
        annotated_cancer_type=inputs.cancer_type,
        specimen_type=specimen_type,
        germline_vcfs={str(p.relative_to(root)): p for p in fingerprints} or None,
        assay_somatic_vcfs={str(p.relative_to(root)): p for p in somatic} or None,
        gene_expression_tsv=assembled.gene_expression_table_path,
        trufflepig_path=root / context[0] if context else None,
        output_dir=dest,
    )
    measured = assembled.measured_purity
    prior = inputs.suspected_purity
    evidence = {
        "specimen": inputs.specimen_id, "site": inputs.site, "timepoint": inputs.timepoint,
        "purity": {"fixed": inputs.tumor_purity, "suspected": prior, "measured": measured,
                   "selected": assembled.tumor_purity, "sources": assembled.purity_evidence_paths,
                   "difference_from_prior": measured - prior if measured is not None and prior is not None else None},
        "cancer_type": {"annotated": inputs.cancer_type, "suspected": inputs.suspected_cancer_type,
                        "inferred": report.inferred_cancer_type},
        "unresolved_hla": assembled.unresolved_hla_loci,
    }
    dest.mkdir(exist_ok=True, parents=True)
    (dest / f"{assembled.sample}.sleuth.json").write_text(
        json.dumps({**report.to_dict(), "sample_evidence": evidence}, indent=2), encoding="utf-8"
    )
    (dest / f"{assembled.sample}.sleuth.md").write_text(report.render_markdown(), encoding="utf-8")
    if for_ranking and report.verdict in ("ALERT", "INCONCLUSIVE"):
        raise ValueError(f"Cannot rank with QC verdict {report.verdict}. See {dest}.")
    return report


def run_postprocess_pipeline(
    output_dir: str | Path,
    *,
    sample: str | None = None,
    manifest: PatientManifest | str | Path | None = None,
    cancer_type: str | None = None,
    specimen_type: str | None = None,
    mhc_alleles: Sequence[str] = (),
    tumor_purity: float | None = None,
    truth_somatic_vcf: str | Path | None = None,
    truth_sv_vcf: str | Path | None = None,
    truth_regions_bed: str | Path | None = None,
    reconcile_vcfs: bool = True,
    run_sleuth: bool = True,
    execute_vaxrank: bool = False,
    preserve_isovar_topiary: bool = True,
    vaxrank_bin: str | None = None,
    vaxrank_output_dir: str | Path | None = None,
    vaxrank_extra_args: Sequence[str] = (),
    mhc_predictor: str | None = None,
) -> PostprocessResult:
    """Run consensus + sleuth + truth benchmark + assemble + optional Vaxrank in one call."""
    root = Path(output_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    warnings_list: list[str] = []

    pm: PatientManifest | None = None
    if isinstance(manifest, PatientManifest):
        pm = manifest
    elif manifest is not None:
        pm = load_patient_manifest(manifest)

    eff_sample = sample or (pm.patient_id if pm is not None else "patient")
    eff_cancer = cancer_type or (pm.cancer_type if pm is not None else None)
    eff_specimen = specimen_type or (pm.specimen_type if pm is not None else None)
    eff_alleles = tuple(mhc_alleles) or (pm.existing_mhc_alleles if pm is not None else ())
    eff_purity = tumor_purity if tumor_purity is not None else (pm.tumor_purity if pm is not None else None)
    eff_truth_snv = truth_somatic_vcf or (pm.truth_somatic_vcf if pm is not None else None)
    eff_truth_sv = truth_sv_vcf or (pm.truth_sv_vcf if pm is not None else None)
    eff_truth_bed = truth_regions_bed or (pm.truth_regions_bed if pm is not None else None)

    # Preserve full manifest-declared existing inputs & genome_build instead of dropping them (#141).
    if pm is not None:
        base_inputs = pm.to_pipeline_inputs()
        if tumor_purity is None:
            eff_purity = base_inputs.tumor_purity
        eff_cancer = cancer_type or base_inputs.cancer_type
        existing = PipelineInputs(
            sample=eff_sample,
            species=base_inputs.species,
            genome_build=base_inputs.genome_build,
            cancer_type=eff_cancer,
            tumor_purity=eff_purity,
            purity_aliquot_id=base_inputs.purity_aliquot_id,
            suspected_purity=base_inputs.suspected_purity,
            suspected_cancer_type=base_inputs.suspected_cancer_type,
            allow_rna_purity_proxy=base_inputs.allow_rna_purity_proxy,
            reference_fasta=base_inputs.reference_fasta,
            annotation_gtf=base_inputs.annotation_gtf,
            rna_bam=base_inputs.rna_bam,
            existing_vcf=base_inputs.existing_vcf,
            existing_sv_vcf=base_inputs.existing_sv_vcf,
            existing_germline_vcf=base_inputs.existing_germline_vcf,
            existing_rna_bam=base_inputs.existing_rna_bam,
            existing_fusions=base_inputs.existing_fusions,
            existing_mhc_alleles=eff_alleles,
            existing_mhc_status=base_inputs.existing_mhc_status,
            existing_gene_expression=base_inputs.existing_gene_expression,
            existing_clonality_input=base_inputs.existing_clonality_input,
            existing_cn_segments=base_inputs.existing_cn_segments,
            existing_purity_evidence=base_inputs.existing_purity_evidence,
            specimen_id=base_inputs.specimen_id,
            site=base_inputs.site,
            timepoint=base_inputs.timepoint,
        )
    else:
        existing = PipelineInputs(
            sample=eff_sample,
            cancer_type=eff_cancer,
            tumor_purity=eff_purity,
            existing_mhc_alleles=eff_alleles,
        )

    # 1. Assemble + auto-reconcile multi-assay somatic SNVs and SVs when >1 VCF present
    assembled: AssembledVaxrankInputs = assemble_vaxrank_inputs(
        root,
        sample=eff_sample,
        existing_inputs=existing,
        tumor_purity=eff_purity,
        cancer_type=eff_cancer,
        reconcile_multi_assay=reconcile_vcfs,
    )
    warnings_list.extend(assembled.warnings)

    sleuth_verdict: str | None = None
    sleuth_json_path: str | None = None
    sleuth_md_path: str | None = None
    if run_sleuth or execute_vaxrank:
        try:
            report = evaluate_sample(assembled, existing, specimen_type=eff_specimen or "tissue", for_ranking=execute_vaxrank)
            sleuth_verdict = report.verdict
            sleuth_json_path = str(root / "sleuth" / f"{eff_sample}.sleuth.json")
            sleuth_md_path = str(root / "sleuth" / f"{eff_sample}.sleuth.md")
        except (OSError, ValueError) as exc:
            if execute_vaxrank:
                raise
            warnings_list.append(f"Holistic sleuth QC skipped: {exc}")

    # 3. Truth-set benchmarking (exact effective callset, honoring requested BED/truth scopes)
    benchmark_reports: dict[str, str] = {}
    bm_dir = root / "benchmark"
    resolved_truth_bed: Path | None = None
    truth_bed_missing = False
    if eff_truth_bed:
        bed_candidate = Path(str(eff_truth_bed)).expanduser().resolve()
        if bed_candidate.is_file():
            resolved_truth_bed = bed_candidate
        else:
            truth_bed_missing = True
            warnings_list.append(
                f"Requested truth_regions_bed not found ({bed_candidate}); refusing to run unscoped truth benchmark."
            )

    if eff_truth_snv:
        snv_truth_p = Path(str(eff_truth_snv)).expanduser().resolve()
        if not snv_truth_p.is_file():
            warnings_list.append(f"Requested truth_somatic_vcf not found: {snv_truth_p}")
        elif truth_bed_missing:
            warnings_list.append("Somatic SNV truth benchmark skipped because requested truth_regions_bed is unavailable.")
        elif assembled.vcf_paths:
            try:
                effective_vcfs = sorted(str(Path(p).expanduser().resolve()) for p in assembled.vcf_paths)
                bm_snv = benchmark_against_truth(
                    effective_vcfs,
                    snv_truth_p,
                    truth_regions_bed=resolved_truth_bed,
                    is_sv=False,
                    label=f"{eff_sample}_somatic_snv",
                )
                bm_dir.mkdir(parents=True, exist_ok=True)
                snv_json = bm_dir / f"{eff_sample}.benchmark_snv.json"
                snv_md = bm_dir / f"{eff_sample}.benchmark_snv.md"
                snv_json.write_text(json.dumps(bm_snv.to_dict(), indent=2), encoding="utf-8")
                snv_md.write_text(bm_snv.render_markdown(), encoding="utf-8")
                benchmark_reports["somatic_snv"] = str(snv_json)
                if len(effective_vcfs) > 1:
                    for v_idx, vp in enumerate(effective_vcfs, start=1):
                        v_stem = Path(vp).name.split(".")[0]
                        sub_bm = benchmark_against_truth(
                            vp,
                            snv_truth_p,
                            truth_regions_bed=resolved_truth_bed,
                            is_sv=False,
                            label=f"{eff_sample}_somatic_snv_{v_stem}_{v_idx}",
                        )
                        sub_json = bm_dir / f"{eff_sample}.benchmark_snv.{v_idx}_{v_stem}.json"
                        sub_json.write_text(json.dumps(sub_bm.to_dict(), indent=2), encoding="utf-8")
                        benchmark_reports[f"somatic_snv_{v_idx}_{v_stem}"] = str(sub_json)
            except (OSError, ValueError) as exc:
                warnings_list.append(f"Somatic SNV truth benchmark skipped: {exc}")

    if eff_truth_sv:
        sv_truth_p = Path(str(eff_truth_sv)).expanduser().resolve()
        if not sv_truth_p.is_file():
            warnings_list.append(f"Requested truth_sv_vcf not found: {sv_truth_p}")
        elif truth_bed_missing:
            warnings_list.append("Somatic SV truth benchmark skipped because requested truth_regions_bed is unavailable.")
        elif assembled.sv_vcf_path:
            try:
                bm_sv = benchmark_against_truth(
                    assembled.sv_vcf_path,
                    sv_truth_p,
                    truth_regions_bed=resolved_truth_bed,
                    is_sv=True,
                    label=f"{eff_sample}_somatic_sv",
                )
                bm_dir.mkdir(parents=True, exist_ok=True)
                sv_json = bm_dir / f"{eff_sample}.benchmark_sv.json"
                sv_md = bm_dir / f"{eff_sample}.benchmark_sv.md"
                sv_json.write_text(json.dumps(bm_sv.to_dict(), indent=2), encoding="utf-8")
                sv_md.write_text(bm_sv.render_markdown(), encoding="utf-8")
                benchmark_reports["somatic_sv"] = str(sv_json)
            except (OSError, ValueError) as exc:
                warnings_list.append(f"Somatic SV truth benchmark skipped: {exc}")

    # 4. Build unified Vaxrank command that preserves standalone Isovar + Topiary + Vaxrank outputs
    vx_out_dir = Path(vaxrank_output_dir).expanduser().resolve() if vaxrank_output_dir else (root / "vaxrank")
    isovar_csv = root / "isovar" / f"{eff_sample}.isovar.csv"
    topiary_epitopes = root / "topiary" / f"{eff_sample}.epitopes.tsv"
    topiary_neoepitopes = root / "topiary" / f"{eff_sample}.neoepitopes.csv"

    extra_list = [str(tok) for tok in vaxrank_extra_args if str(tok)]
    if mhc_predictor and not any(a.split("=")[0] in ("--predictor", "--mhc-predictor") for a in extra_list):
        extra_list.extend(["--mhc-predictor", mhc_predictor])

    if preserve_isovar_topiary:
        if "--output-isovar-csv" not in extra_list:
            extra_list.extend(["--output-isovar-csv", str(isovar_csv)])
        if "--output-epitopes" not in extra_list and "--no-output-epitopes" not in extra_list:
            extra_list.extend(["--output-epitopes", str(topiary_epitopes)])
        if "--output-neoepitope-report" not in extra_list:
            extra_list.extend(["--output-neoepitope-report", str(topiary_neoepitopes)])
        if "--output-passing-variants-csv" not in extra_list:
            extra_list.extend(["--output-passing-variants-csv", str(vx_out_dir / f"{eff_sample}.passing_variants.csv")])
        if "--output-tumor-board-dossier" not in extra_list:
            extra_list.extend(
                ["--output-tumor-board-dossier", str(vx_out_dir / f"{eff_sample}.tumor_board_dossier.json")]
            )

    vx_cmd: tuple[str, ...] = ()
    vx_executed = False
    if assembled.recommended_vaxrank_flags:
        vx_cmd = build_vaxrank_command(
            assembled,
            vaxrank_bin=vaxrank_bin,
            output_dir=vx_out_dir,
            extra_args=extra_list,
        )
        if execute_vaxrank:
            isovar_csv.parent.mkdir(parents=True, exist_ok=True)
            topiary_epitopes.parent.mkdir(parents=True, exist_ok=True)
            vx_out_dir.mkdir(parents=True, exist_ok=True)
            run_vaxrank(
                assembled,
                vaxrank_bin=vaxrank_bin,
                output_dir=vx_out_dir,
                extra_args=extra_list,
                check=True,
            )
            vx_executed = True

    summary_path = root / f"{eff_sample}.postprocess_summary.json"
    result = PostprocessResult(
        sample=eff_sample,
        output_dir=str(root),
        assembled=assembled.to_dict(),
        sleuth_verdict=sleuth_verdict,
        sleuth_json_path=sleuth_json_path,
        sleuth_md_path=sleuth_md_path,
        benchmark_reports=benchmark_reports,
        vaxrank_command=vx_cmd,
        vaxrank_executed=vx_executed,
        isovar_csv_path=str(isovar_csv) if preserve_isovar_topiary else None,
        topiary_epitopes_path=str(topiary_epitopes) if preserve_isovar_topiary else None,
        topiary_neoepitopes_path=str(topiary_neoepitopes) if preserve_isovar_topiary else None,
        vaxrank_output_dir=str(vx_out_dir),
        summary_path=str(summary_path),
        warnings=tuple(warnings_list),
    )
    summary_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return result


__all__ = [
    "POSTPROCESS_SUMMARY_SCHEMA",
    "GermlinePrefilterResult",
    "PostprocessResult",
    "extract_coding_exons_bed",
    "prefilter_germline_near_somatic",
    "prefilter_vcf_to_bed",
    "run_postprocess_pipeline",
    "sanitize_sv_vcf_for_varcode",
]
