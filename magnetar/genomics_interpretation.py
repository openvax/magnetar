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

"""Genomic & antigenic interpretation: COSMIC v3.4 signatures, TMB, HRD scars, and driver/biallelic calls (#95).

Pure-Python (zero external runtime dependencies; NumPy optional) implementation of:

1. **COSMIC v3.4 Mutational Signatures (SBS96 + UV DBS1):**
   - Canonical 96-channel trinucleotide context enumeration (pyrimidine-normalized ``C>A``,
     ``C>G``, ``C>T``, ``T>A``, ``T>C``, ``T>G`` in 16 flanking 5'/3' contexts).
   - Reference-backed extraction from somatic VCF(.gz) + FASTA (``.fai``) plus UV ``CC>TT`` /
     ``GG>AA`` dinucleotide substitution (DBS1) detection.
   - Active-set Lawson-Hanson Non-Negative Least Squares (NNLS) decomposition against curated
     canonical COSMIC v3.4 signatures (SBS1, SBS2, SBS3, SBS4, SBS5, SBS6, SBS7a, SBS7b,
     SBS10a, SBS11, SBS13, SBS15, SBS17b, SBS18, SBS31, SBS44).
2. **Callable-Territory TMB & Variant QC:**
   - Coding and genome-wide mutations/Mb, Ti/Tv ratio, Indel/SNV ratio, and VAF spectrum summary.
3. **HRD Genomic Scar Scores:**
   - Computes HRD-LOH, Large-Scale State Transitions (LST), Telomeric Allelic Imbalance (TAI),
     and composite HRD score directly from :class:`~magnetar.tumor_profiler.CopyNumberSegment`s.
4. **Canonical Driver & Biallelic Inactivation Annotation:**
   - Links somatic SNVs/indels, segment CN/LOH, CCF, and RNA TPM across canonical cancer
     drivers, tumor suppressors, and APM/immune-escape genes.
"""

from __future__ import annotations

import gzip
import itertools
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .tumor_profiler import CopyNumberSegment

INTERPRETATION_SCHEMA = "magnetar.genomics_interpretation.v1"

# ---------------------------------------------------------------------------
# 1. Canonical 96-channel SBS trinucleotide ordering & COSMIC v3.4 profiles
# ---------------------------------------------------------------------------

SBS_SUBS: tuple[str, ...] = ("C>A", "C>G", "C>T", "T>A", "T>C", "T>G")
DNA_BASES: tuple[str, ...] = ("A", "C", "G", "T")
_COMP = {"A": "T", "C": "G", "G": "C", "T": "A"}

SBS96_CHANNELS: tuple[str, ...] = tuple(
    f"{five}[{sub}]{three}"
    for sub in SBS_SUBS
    for five in DNA_BASES
    for three in DNA_BASES
)
_SBS96_INDEX: dict[str, int] = {ch: i for i, ch in enumerate(SBS96_CHANNELS)}

COSMIC_SIGNATURE_ETIOLOGIES: dict[str, str] = {
    "SBS1": "Clock-like spontaneous 5mC deamination at CpG",
    "SBS2": "APOBEC cytidine deaminase (TCN C>T)",
    "SBS3": "Homologous recombination deficiency (BRCA1/2 / HRD)",
    "SBS4": "Tobacco smoking polycyclic hydrocarbons (C>A)",
    "SBS5": "Clock-like aging (broad spectrum)",
    "SBS6": "Defective DNA mismatch repair (MSI / CpG C>T)",
    "SBS7a": "UV light exposure (T[C>T]N dipyrimidine photoproducts)",
    "SBS7b": "UV light exposure (C[C>T]N dipyrimidine photoproducts)",
    "SBS7c": "UV light exposure (T>A / T>C photoproducts)",
    "SBS7d": "UV light exposure (T>C photoproducts)",
    "SBS10a": "POLE exonuclease domain hypermutation (T[C>A]T)",
    "SBS10b": "POLE exonuclease domain hypermutation (T[C>T]G)",
    "SBS11": "Temozolomide alkylating therapy (C>T)",
    "SBS13": "APOBEC cytidine deaminase (TCN C>G / C>A)",
    "SBS15": "Defective DNA mismatch repair (G[C>T]N)",
    "SBS17b": "5-FU / oxidative damage (N[T>G]T)",
    "SBS18": "Reactive oxygen species / MUTYH (C>A)",
    "SBS26": "Defective DNA mismatch repair (T>C)",
    "SBS30": "Defective base excision repair (NTHL1 deficiency)",
    "SBS31": "Platinum chemotherapy (C[C>T]C / C[C>T]T)",
    "SBS35": "Platinum chemotherapy (C>A / C>T)",
    "SBS36": "Defective base excision repair (MUTYH deficiency)",
    "SBS38": "Indirect UV light exposure in melanoma (C[C>A]A / C[C>A]T)",
    "SBS44": "Defective DNA mismatch repair (broad C>T)",
}

COSMIC_V34_TSV_PATH = Path(__file__).with_name("data") / "cosmic_v34_sbs_grch38.tsv"


def load_cosmic_v34_sbs96(path: str | Path = COSMIC_V34_TSV_PATH) -> dict[str, tuple[float, ...]]:
    """Load exact primary Sanger COSMIC v3.4 GRCh38 96-channel SBS reference profiles.

    Parameters
    ----------
    path : str or Path
        Path to a tab-delimited COSMIC SBS96 matrix whose first column is ``Type``
        (e.g. ``A[C>A]A``) and remaining columns are signature names.

    Returns
    -------
    dict[str, tuple[float, ...]]
        Mapping from signature name (e.g. ``"SBS7a"``) to a normalized 96-element tuple
        aligned with :data:`SBS96_CHANNELS`.
    """
    raw_lines = [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if len(raw_lines) < 2:
        raise ValueError(f"COSMIC SBS96 reference file is empty or malformed: {path}")
    header = raw_lines[0].split("\t")
    sig_names = header[1:]
    by_sig: dict[str, dict[str, float]] = {sig: {} for sig in sig_names}
    for line in raw_lines[1:]:
        parts = line.split("\t")
        if len(parts) < len(header):
            continue
        channel = parts[0]
        for sig, raw_val in zip(sig_names, parts[1:], strict=False):
            by_sig[sig][channel] = float(raw_val)

    profiles: dict[str, tuple[float, ...]] = {}
    for sig, channel_map in by_sig.items():
        vec = [float(channel_map.get(ch, 0.0)) for ch in SBS96_CHANNELS]
        total = sum(vec)
        if total <= 0.0:
            raise ValueError(f"COSMIC SBS96 signature {sig!r} has zero total probability in {path}")
        profiles[sig] = tuple(v / total for v in vec)
    return profiles


COSMIC_V34_SBS96: dict[str, tuple[float, ...]] = load_cosmic_v34_sbs96()


def canonicalize_sbs96_channel(trinuc: str, ref: str, alt: str) -> str | None:
    """Convert a 3-base reference trinucleotide + SNV into its pyrimidine-normalized SBS96 channel."""
    tri = trinuc.upper()
    r = ref.upper()
    a = alt.upper()
    if len(tri) != 3 or len(r) != 1 or len(a) != 1 or r == a:
        return None
    if tri[1] != r or any(b not in _COMP for b in tri) or a not in _COMP:
        return None
    if r in ("C", "T"):
        return f"{tri[0]}[{r}>{a}]{tri[2]}"
    # Reverse complement purine -> pyrimidine context
    five = _COMP[tri[2]]
    mid = _COMP[r]
    alt_c = _COMP[a]
    three = _COMP[tri[0]]
    return f"{five}[{mid}>{alt_c}]{three}"


def _load_fasta_sequences(fasta_path: str | Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    cur: str | None = None
    with Path(fasta_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(">"):
                cur = line[1:].strip().split()[0]
                seqs[cur] = []
            elif cur is not None:
                seqs[cur].append(line.strip().upper())
    return {k: "".join(v) for k, v in seqs.items()}


class _IndexedFastaReader:
    """Contig-cached ``.fai`` FASTA reader (avoids per-SNV 1-byte seek/read syscalls)."""

    def __init__(self, fasta_path: str | Path) -> None:
        self.fasta_path = Path(fasta_path)
        self.fai_path = Path(str(self.fasta_path) + ".fai")
        self._index: dict[str, tuple[int, int, int, int]] = {}
        self._fh: Any = None
        self._mem: dict[str, str] | None = None
        self._cached_chrom: str | None = None
        self._cached_seq: str | None = None
        if self.fai_path.is_file():
            for line in self.fai_path.read_text(encoding="utf-8").splitlines():
                parts = line.split("\t")
                if len(parts) >= 5:
                    self._index[parts[0]] = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
            self._fh = self.fasta_path.open("rb")
        else:
            self._mem = _load_fasta_sequences(self.fasta_path)

    def _load_contig(self, chrom: str) -> str | None:
        if self._cached_chrom == chrom:
            return self._cached_seq
        info = self._index.get(chrom)
        if info is None or self._fh is None:
            return None
        clen, offset, line_blen, line_len = info
        if clen <= 0 or line_blen <= 0:
            return None
        full_lines, rem = divmod(clen, line_blen)
        total_bytes = full_lines * line_len + rem
        self._fh.seek(offset)
        raw = self._fh.read(total_bytes)
        seq = raw.replace(b"\r", b"").replace(b"\n", b"").decode("ascii", errors="ignore").upper()
        self._cached_chrom = chrom
        self._cached_seq = seq
        return seq

    def fetch_trinuc(self, chrom: str, pos1: int) -> str | None:
        pos0 = pos1 - 1
        if pos0 <= 0:
            return None
        if self._mem is not None:
            seq = self._mem.get(chrom)
        else:
            seq = self._load_contig(chrom)
        if seq is None or pos0 + 1 >= len(seq):
            return None
        tri = seq[pos0 - 1 : pos0 + 2]
        return tri if len(tri) == 3 else None

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        self._cached_chrom = None
        self._cached_seq = None


def extract_sbs96_spectrum_from_vcf(
    somatic_vcf: str | Path,
    reference_fasta: str | Path,
) -> tuple[dict[str, int], int, int]:
    """Extract 96-channel SBS counts + DBS1 UV (``CC>TT`` / ``GG>AA``) count from somatic VCF + FASTA.

    Returns ``(counts_96, total_snvs, uv_dbs1_count)``.
    """
    counts = dict.fromkeys(SBS96_CHANNELS, 0)
    total_snvs = 0
    uv_dbs1 = 0
    snvs_by_chrom: dict[str, list[tuple[int, str, str]]] = {}

    p = Path(somatic_vcf)
    opener = gzip.open if p.suffix == ".gz" else open
    reader = _IndexedFastaReader(reference_fasta)
    try:
        with opener(p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line or line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 7:
                    continue
                chrom, pos_s, _, ref, alt, _, filt = cols[:7]
                if filt not in ("PASS", "."):
                    continue
                alt0 = alt.split(",")[0].upper()
                ref_u = ref.upper()
                pos1 = int(pos_s)
                if len(ref_u) == 2 and len(alt0) == 2 and ((ref_u == "CC" and alt0 == "TT") or (ref_u == "GG" and alt0 == "AA")):
                    uv_dbs1 += 1
                    continue
                if len(ref_u) != 1 or len(alt0) != 1 or ref_u == alt0:
                    continue
                tri = reader.fetch_trinuc(chrom, pos1)
                if tri is None:
                    continue
                ch = canonicalize_sbs96_channel(tri, ref_u, alt0)
                if ch is not None:
                    counts[ch] += 1
                    total_snvs += 1
                    snvs_by_chrom.setdefault(chrom, []).append((pos1, ref_u, alt0))
    finally:
        reader.close()

    # Also detect adjacent CC>TT or GG>AA dinucleotide calls stored as 2 consecutive SNV records
    for pts in snvs_by_chrom.values():
        pts.sort()
        i = 0
        while i + 1 < len(pts):
            p1, r1, a1 = pts[i]
            p2, r2, a2 = pts[i + 1]
            if p2 == p1 + 1 and ((r1 == "C" and r2 == "C" and a1 == "T" and a2 == "T") or (r1 == "G" and r2 == "G" and a1 == "A" and a2 == "A")):
                uv_dbs1 += 1
                i += 2
            else:
                i += 1
    return counts, total_snvs, uv_dbs1


# ---------------------------------------------------------------------------
# Pure-Python Lawson-Hanson NNLS solver & signature decomposition
# ---------------------------------------------------------------------------


def _solve_linear_system(a: list[list[float]], b: list[float]) -> list[float]:
    """Gaussian elimination with partial pivoting for small SPD normal-equation systems."""
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[pivot][col]) < 1e-12:
            mat[col][col] += 1e-12
            pivot = col
        if pivot != col:
            mat[col], mat[pivot] = mat[pivot], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r == col:
                continue
            factor = mat[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    mat[r][j] -= factor * mat[col][j]
    return [mat[i][n] for i in range(n)]


def solve_nnls(basis_cols: Sequence[Sequence[float]], target: Sequence[float], *, max_iter: int = 200) -> list[float]:
    """Solve ``min_{x >= 0} ||A x - y||_2^2`` via Lawson-Hanson active-set NNLS (stdlib-only)."""
    k = len(basis_cols)
    m = len(target)
    if k == 0 or m == 0:
        return []
    # Precompute Gram matrix G = A^T A and c = A^T y
    gram = [[sum(basis_cols[i][r] * basis_cols[j][r] for r in range(m)) for j in range(k)] for i in range(k)]
    aty = [sum(basis_cols[i][r] * target[r] for r in range(m)) for i in range(k)]

    x = [0.0] * k
    passive: set[int] = set()
    eps = 1e-10

    for _ in range(max_iter):
        # Gradient w = A^T (y - A x) = aty - G x
        w = [aty[i] - sum(gram[i][j] * x[j] for j in passive) for i in range(k)]
        candidates = [(w[i], i) for i in range(k) if i not in passive]
        if not candidates:
            break
        best_w, best_idx = max(candidates, key=lambda pair: pair[0])
        if best_w <= eps:
            break
        passive.add(best_idx)

        for _inner in range(max_iter):
            p_list = sorted(passive)
            sub_g = [[gram[i][j] + (1e-12 if i == j else 0.0) for j in p_list] for i in p_list]
            sub_b = [aty[i] for i in p_list]
            z_sub = _solve_linear_system(sub_g, sub_b)
            z = [0.0] * k
            for idx_p, val in zip(p_list, z_sub, strict=True):
                z[idx_p] = val
            if all(z[i] > 0.0 for i in p_list):
                x = z
                break
            neg_indices = [i for i in p_list if z[i] <= 0.0]
            alpha = min(x[i] / (x[i] - z[i]) for i in neg_indices if (x[i] - z[i]) > 0.0)
            for i in p_list:
                x[i] = x[i] + alpha * (z[i] - x[i])
                if x[i] <= eps:
                    x[i] = 0.0
                    passive.discard(i)
    return [max(0.0, v) for v in x]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between two non-negative vectors."""
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return round(min(1.0, max(0.0, dot / (na * nb))), 6)


@dataclass(frozen=True)
class SignatureExposure:
    """One decomposed COSMIC v3.4 signature contribution."""

    signature: str
    etiology: str
    estimated_mutations: float
    fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MutationalSignatureReport:
    """COSMIC v3.4 SBS96 + UV DBS1 mutational signature decomposition summary."""

    total_snvs: int
    cosine_similarity: float
    uv_dbs1_cc_to_tt_count: int
    exposures: tuple[SignatureExposure, ...]
    counts_96: dict[str, int]

    @property
    def top_signature(self) -> SignatureExposure | None:
        return self.exposures[0] if self.exposures else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_snvs": self.total_snvs,
            "cosine_similarity": self.cosine_similarity,
            "uv_dbs1_cc_to_tt_count": self.uv_dbs1_cc_to_tt_count,
            "top_signature": self.top_signature.to_dict() if self.top_signature else None,
            "exposures": [e.to_dict() for e in self.exposures],
            "counts_96": dict(self.counts_96),
        }


def decompose_mutational_signatures(
    counts_96: Mapping[str, int],
    *,
    uv_dbs1_count: int = 0,
    reference_signatures: Mapping[str, Sequence[float]] = COSMIC_V34_SBS96,
    min_fraction: float = 0.03,
    cosine_penalty: float = 0.01,
) -> MutationalSignatureReport:
    """Fit COSMIC v3.4 SBS96 mutational signatures to a 96-channel SNV count dict via sparse NNLS.

    Uses Lawson-Hanson NNLS followed by SigProfiler-style backward elimination so correlated
    noise signatures are pruned whenever removing them reduces cosine similarity by less than
    ``cosine_penalty``.
    """
    ordered_counts = {ch: int(counts_96.get(ch, 0)) for ch in SBS96_CHANNELS}
    total = sum(ordered_counts.values())
    if total <= 0:
        return MutationalSignatureReport(
            total_snvs=0,
            cosine_similarity=0.0,
            uv_dbs1_cc_to_tt_count=uv_dbs1_count,
            exposures=(),
            counts_96=ordered_counts,
        )
    y = [float(ordered_counts[ch]) for ch in SBS96_CHANNELS]
    sig_names = list(reference_signatures.keys())
    basis = [list(reference_signatures[name]) for name in sig_names]
    weights = solve_nnls(basis, y)

    def _fit_subset(indices: list[int]) -> tuple[list[float], float]:
        sub_b = [basis[i] for i in indices]
        sub_w = solve_nnls(sub_b, y)
        recon_v = [sum(sub_b[j][r] * sub_w[j] for j in range(len(indices))) for r in range(96)]
        return sub_w, cosine_similarity(y, recon_v)

    # Initial sparsity filter: keep active signatures above min_fraction
    w_sum = sum(weights)
    active = [i for i, w in enumerate(weights) if w_sum > 0 and (w / w_sum) >= min_fraction]
    if not active and sig_names:
        best_single = max(range(len(sig_names)), key=lambda i: cosine_similarity(y, basis[i]))
        active = [best_single]
    weights, cos = _fit_subset(active)

    # Backward elimination (SigProfilerAssignment style) to prevent correlated-signature bleeding
    while len(active) > 1:
        best_drop_pos = -1
        best_drop_cos = -1.0
        best_drop_w: list[float] = []
        for pos in range(len(active)):
            cand = active[:pos] + active[pos + 1 :]
            cand_w, cand_cos = _fit_subset(cand)
            if cand_cos > best_drop_cos:
                best_drop_cos = cand_cos
                best_drop_pos = pos
                best_drop_w = cand_w
        if best_drop_pos >= 0 and (cos - best_drop_cos) <= cosine_penalty:
            active = active[:best_drop_pos] + active[best_drop_pos + 1 :]
            weights = best_drop_w
            cos = best_drop_cos
        else:
            break

    w_sum = sum(weights)
    exposures = sorted(
        (
            SignatureExposure(
                signature=sig_names[idx],
                etiology=COSMIC_SIGNATURE_ETIOLOGIES.get(sig_names[idx], "Canonical COSMIC v3.4 signature"),
                estimated_mutations=round(w, 2),
                fraction=round(w / w_sum, 4) if w_sum > 0 else 0.0,
            )
            for idx, w in zip(active, weights, strict=True)
            if w > 0.0
        ),
        key=lambda e: -e.fraction,
    )
    return MutationalSignatureReport(
        total_snvs=total,
        cosine_similarity=cos,
        uv_dbs1_cc_to_tt_count=uv_dbs1_count,
        exposures=tuple(exposures),
        counts_96=ordered_counts,
    )


# ---------------------------------------------------------------------------
# 2. Callable-Territory TMB & Variant QC
# ---------------------------------------------------------------------------

_TRANSITIONS = {("A", "G"), ("G", "A"), ("C", "T"), ("T", "C")}


@dataclass(frozen=True)
class VariantQcAndTmb:
    """Variant QC metrics and callable-territory TMB summary."""

    total_pass_variants: int
    snv_count: int
    indel_count: int
    coding_variant_count: int
    ti_tv_ratio: float
    indel_to_snv_ratio: float
    callable_genome_mb: float
    callable_coding_mb: float
    genome_tmb_per_mb: float
    coding_tmb_per_mb: float
    median_vaf: float | None
    vaf_histogram: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_variant_qc_and_tmb(
    somatic_vcf: str | Path,
    *,
    callable_genome_bp: int = 2_800_000_000,
    callable_coding_bp: int = 34_000_000,
    coding_vcf: str | Path | None = None,
    tumor_sample: str | None = None,
    normal_sample: str | None = None,
) -> VariantQcAndTmb:
    """Compute Ti/Tv, Indel/SNV, VAF histogram, and callable-territory TMB from a somatic VCF.

    Resolves the tumor FORMAT column by VCF ``#CHROM`` sample identity rather than assuming
    ``cols[-1]``, and evaluates all alternate alleles at multiallelic sites (#136).
    """
    from .tumor_profiler import extract_sample_allele_counts, resolve_vcf_tumor_sample_index

    snv_n = indel_n = ti_n = tv_n = 0
    vafs: list[float] = []
    hist_labels = [f"{i * 10}-{(i + 1) * 10}%" for i in range(10)]
    hist = dict.fromkeys(hist_labels, 0)

    def _iter_pass_with_header(path: Path):
        opener = gzip.open if path.suffix == ".gz" else open
        header_samples: list[str] = []
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line:
                    continue
                if line.startswith("#CHROM"):
                    h_cols = line.rstrip("\r\n").split("\t")
                    if len(h_cols) >= 10:
                        header_samples = h_cols[9:]
                    continue
                if line.startswith("#"):
                    continue
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 7 or cols[6] not in ("PASS", "."):
                    continue
                yield header_samples, cols

    tumor_col_offset: int | None = None
    for hdr_samples, cols in _iter_pass_with_header(Path(somatic_vcf)):
        if len(cols) >= 10 and tumor_col_offset is None:
            if hdr_samples:
                tumor_col_offset, _ = resolve_vcf_tumor_sample_index(
                    hdr_samples,
                    tumor_sample=tumor_sample,
                    normal_sample=normal_sample,
                )
            elif len(cols) == 10:
                tumor_col_offset = 0
            else:
                raise ValueError(
                    f"Multi-sample VCF {somatic_vcf} is missing a #CHROM header row; cannot resolve tumor column."
                )

        ref = cols[3].upper()
        alts = [a.upper() for a in cols[4].split(",")]
        fmt = cols[8].split(":") if len(cols) >= 10 else []
        sample_vals = cols[9 + (tumor_col_offset or 0)].split(":") if len(cols) >= 10 else []

        for alt_i, alt in enumerate(alts, start=1):
            if len(ref) == 1 and len(alt) == 1 and ref != alt:
                snv_n += 1
                if (ref, alt) in _TRANSITIONS:
                    ti_n += 1
                else:
                    tv_n += 1
            elif len(ref) != len(alt):
                indel_n += 1
            if fmt and sample_vals:
                _r, _a, _dp, vaf = extract_sample_allele_counts(fmt, sample_vals, alt_index=alt_i)
                if vaf is not None and 0.0 <= vaf <= 1.0:
                    vafs.append(vaf)
                    b_idx = min(9, int(vaf * 10.0))
                    hist[hist_labels[b_idx]] += 1

    coding_n = 0
    if coding_vcf and Path(coding_vcf).is_file():
        coding_n = sum(len(cols[4].split(",")) for _, cols in _iter_pass_with_header(Path(coding_vcf)))
    else:
        coding_n = snv_n + indel_n

    gen_mb = max(callable_genome_bp / 1e6, 1e-6)
    cod_mb = max(callable_coding_bp / 1e6, 1e-6)
    total = snv_n + indel_n
    return VariantQcAndTmb(
        total_pass_variants=total,
        snv_count=snv_n,
        indel_count=indel_n,
        coding_variant_count=coding_n,
        ti_tv_ratio=round(ti_n / tv_n, 4) if tv_n > 0 else 0.0,
        indel_to_snv_ratio=round(indel_n / snv_n, 4) if snv_n > 0 else 0.0,
        callable_genome_mb=round(gen_mb, 3),
        callable_coding_mb=round(cod_mb, 3),
        genome_tmb_per_mb=round(total / gen_mb, 3),
        coding_tmb_per_mb=round(coding_n / cod_mb, 3),
        median_vaf=round(statistics.median(vafs), 4) if vafs else None,
        vaf_histogram=hist,
    )


# ---------------------------------------------------------------------------
# 3. HRD Genomic Scar Scores (HRD-LOH, LST, TAI)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HrdScarScores:
    """Genomic instability scar scores computed from allele-specific copy-number segments."""

    hrd_loh: int
    lst: int
    tai: int
    hrd_sum: int
    hrd_status: str  # "high" (>= 42) | "intermediate" (25-41) | "low" (< 25)
    loh_genome_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_hrd_scar_scores(
    segments: Sequence[CopyNumberSegment],
    *,
    hrd_high_threshold: int = 42,
) -> HrdScarScores:
    """Compute HRD-LOH, LST, and TAI scar scores directly from :class:`CopyNumberSegment`s."""
    by_chrom: dict[str, list[CopyNumberSegment]] = {}
    total_bp = 0
    loh_bp = 0
    for seg in segments:
        norm_c = seg.chrom.removeprefix("chr").upper()
        if norm_c in ("X", "Y", "M", "MT"):
            continue
        by_chrom.setdefault(seg.chrom, []).append(seg)
        span = seg.end - seg.start
        total_bp += span
        if seg.is_loh:
            loh_bp += span

    hrd_loh = 0
    lst = 0
    tai = 0
    for segs in by_chrom.values():
        segs.sort(key=lambda s: s.start)
        chrom_end = max(s.end for s in segs)
        chrom_span = max(1, chrom_end - min(s.start for s in segs))
        mid_approx = chrom_end // 2

        for idx, s in enumerate(segs):
            length = s.end - s.start
            # HRD-LOH: LOH segment > 15 Mb but < 90% of whole chromosome
            if s.is_loh and length > 15_000_000 and length < 0.90 * chrom_span:
                hrd_loh += 1
            # TAI: allelic imbalance >= 11 Mb touching telomere without crossing midpoint/centromere
            imbalanced = s.major_cn != s.minor_cn
            touches_start = idx == 0 and s.end < mid_approx
            touches_end = idx == len(segs) - 1 and s.start > mid_approx
            if imbalanced and length >= 11_000_000 and (touches_start or touches_end):
                tai += 1

        # LST: adjacent segments >= 10 Mb separated by <= 3 Mb with differing CN state
        large = [s for s in segs if (s.end - s.start) >= 10_000_000]
        for a, b in itertools.pairwise(large):
            if (b.start - a.end) <= 3_000_000 and (a.total_cn != b.total_cn or a.minor_cn != b.minor_cn):
                lst += 1

    hrd_sum = hrd_loh + lst + tai
    status = "high" if hrd_sum >= hrd_high_threshold else ("intermediate" if hrd_sum >= 25 else "low")
    return HrdScarScores(
        hrd_loh=hrd_loh,
        lst=lst,
        tai=tai,
        hrd_sum=hrd_sum,
        hrd_status=status,
        loh_genome_fraction=round(loh_bp / total_bp, 4) if total_bp > 0 else 0.0,
    )


# ---------------------------------------------------------------------------
# 4. Canonical Driver & Biallelic Inactivation Annotation
# ---------------------------------------------------------------------------

CANONICAL_ONCOGENES: frozenset[str] = frozenset(
    {
        "BRAF", "NRAS", "KRAS", "HRAS", "PIK3CA", "EGFR", "ERBB2", "MET", "KIT",
        "ALK", "ROS1", "RET", "FGFR2", "FGFR3", "CTNNB1", "IDH1", "IDH2", "TERT", "MYC",
    }
)
CANONICAL_TUMOR_SUPPRESSORS: frozenset[str] = frozenset(
    {
        "TP53", "CDKN2A", "PTEN", "RB1", "BRCA1", "BRCA2", "PALB2", "ATM", "CHEK2",
        "APC", "STK11", "KEAP1", "NF1", "VHL", "ARID1A", "SMAD4", "FBXW7", "BAP1",
        "B2M", "JAK1", "JAK2", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAP2", "NLRC5", "CIITA",
    }
)
CANONICAL_HOTSPOTS: dict[tuple[str, str], str] = {
    ("BRAF", "p.V600E"): "Canonical MAPK activating hotspot (FDA-actionable)",
    ("BRAF", "V600E"): "Canonical MAPK activating hotspot (FDA-actionable)",
    ("BRAF", "p.V600K"): "Canonical MAPK activating hotspot (FDA-actionable)",
    ("NRAS", "p.Q61R"): "Canonical RAS activating hotspot",
    ("NRAS", "p.Q61K"): "Canonical RAS activating hotspot",
    ("KRAS", "p.G12C"): "Canonical KRAS activating hotspot (FDA-actionable)",
    ("KRAS", "p.G12D"): "Canonical KRAS activating hotspot",
    ("KRAS", "p.G12V"): "Canonical KRAS activating hotspot",
    ("PIK3CA", "p.H1047R"): "Canonical PI3K activating hotspot",
    ("PIK3CA", "p.E545K"): "Canonical PI3K activating hotspot",
    ("EGFR", "p.L858R"): "Canonical EGFR activating hotspot (FDA-actionable)",
}


@dataclass(frozen=True)
class DriverAnnotation:
    """Annotated driver or tumor-suppressor hit linking somatic mutation, CN/LOH, CCF, and RNA."""

    gene: str
    role: str  # "oncogene" | "tumor_suppressor" | "apm_immune_escape"
    chrom: str
    pos: int
    protein_change: str
    consequence: str
    vaf: float | None = None
    ccf: float | None = None
    total_cn: int | None = None
    minor_cn: int | None = None
    is_loh: bool = False
    rna_tpm: float | None = None
    biallelic_inactivation: bool = False
    hotspot_note: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def annotate_drivers_and_biallelic(
    variants: Sequence[Mapping[str, Any]],
    *,
    segments: Sequence[CopyNumberSegment] = (),
    gene_tpm: Mapping[str, float] | None = None,
) -> tuple[DriverAnnotation, ...]:
    """Identify canonical driver/TSG/APM hits and flag biallelic tumor-suppressor inactivation."""
    apm_genes = {"B2M", "JAK1", "JAK2", "HLA-A", "HLA-B", "HLA-C", "TAP1", "TAP2", "NLRC5", "CIITA"}
    segs_by_chrom: dict[str, list[CopyNumberSegment]] = {}
    for seg in segments:
        segs_by_chrom.setdefault(seg.chrom, []).append(seg)

    tpm_map = {k.upper(): float(v) for k, v in (gene_tpm or {}).items()}
    hits: list[DriverAnnotation] = []
    for var in variants:
        gene = str(var.get("gene") or var.get("gene_symbol") or "").strip().upper()
        if not gene or (gene not in CANONICAL_ONCOGENES and gene not in CANONICAL_TUMOR_SUPPRESSORS):
            continue
        if gene in apm_genes:
            role = "apm_immune_escape"
        elif gene in CANONICAL_ONCOGENES:
            role = "oncogene"
        else:
            role = "tumor_suppressor"
        chrom = str(var.get("chrom") or "")
        pos = int(var.get("pos") or 0)
        p_chg = str(var.get("protein_change") or var.get("effect") or "")
        conseq = str(var.get("consequence") or "missense")
        vaf = float(var["vaf"]) if var.get("vaf") is not None else None
        ccf = float(var["ccf"]) if var.get("ccf") is not None else None

        tot_cn = min_cn = None
        is_loh = False
        for seg in segs_by_chrom.get(chrom, ()):
            if seg.start <= max(0, pos - 1) < seg.end:
                tot_cn = seg.total_cn
                min_cn = seg.minor_cn
                is_loh = seg.is_loh
                break

        low_c = conseq.lower()
        truncating = any(tok in low_c for tok in ("nonsense", "stop", "frameshift", "splice", "homdel", "deletion"))
        biallelic = (
            role in ("tumor_suppressor", "apm_immune_escape")
            and (
                (tot_cn == 0)
                or (is_loh and (truncating or (vaf is not None and vaf >= 0.45) or (ccf is not None and ccf >= 0.70)))
            )
        )
        hotspot = CANONICAL_HOTSPOTS.get((gene, p_chg))
        hits.append(
            DriverAnnotation(
                gene=gene,
                role=role,
                chrom=chrom,
                pos=pos,
                protein_change=p_chg,
                consequence=conseq,
                vaf=vaf,
                ccf=ccf,
                total_cn=tot_cn,
                minor_cn=min_cn,
                is_loh=is_loh,
                rna_tpm=tpm_map.get(gene),
                biallelic_inactivation=biallelic,
                hotspot_note=hotspot,
            )
        )
    hits.sort(key=lambda h: (not h.biallelic_inactivation, h.hotspot_note is None, h.gene, h.pos))
    return tuple(hits)
