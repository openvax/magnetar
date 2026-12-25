"""Independent HLA typing and matched-normal evidence reconciliation.

These functions also run in standalone runplz scripts. Keep third-party
imports local so planning does not require HLA dependencies.
"""

import concurrent.futures
import csv
import gzip
import hashlib
import importlib
import json
import math
import shutil
import subprocess
import tarfile
import time
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

T1K_COMMIT = "9f09f4dccee4e7501b98a4e822943c0fb26a4e25"
HLA_RELEASE = "3650"
HLA_SHA256 = "01aa70fed700cd3dc6e59a800ee2479582d0ac35e5e27df39b5db42ae54a1668"


def cached_hla_file(url: str, dest: Path) -> Path:
    """Stage a public versioned HLA resource, never patient data, from DataCache."""
    cache = importlib.import_module("datacache")
    key = hashlib.sha256(url.encode()).hexdigest() + "-" + dest.name
    return Path(shutil.copyfile(cache.fetch_file(url, filename=key, subdir="magnetar"), dest))


def ensure_t1k(work: Path, ncpu: int) -> tuple[Path, Path]:
    """Prepare the same pinned T1K and IPD-IMGT/HLA reference on all workers."""
    t1k = work / "T1K"
    index = work / "hlaidx"
    if not t1k.exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", "v1.0.10", "https://github.com/mourisl/T1K.git", t1k],
            check=True,
        )
    if subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=t1k, text=True).strip() != T1K_COMMIT:
        raise ValueError("Unexpected T1K source revision")
    if not (t1k / "genotyper").is_file():
        subprocess.run(["make", f"-j{ncpu}"], cwd=t1k, check=True)
    if not all((index / f"hlaidx_{kind}_seq.fa").is_file() for kind in ("dna", "rna")):
        index.mkdir(parents=True, exist_ok=True)
        archive = cached_hla_file(
            f"https://raw.githubusercontent.com/ANHIG/IMGTHLA/{HLA_RELEASE}/hla.dat.zip", work / "hla.dat.zip"
        )
        with archive.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != HLA_SHA256:
                raise ValueError("IPD-IMGT/HLA archive checksum mismatch")
        with zipfile.ZipFile(archive) as files:
            data = files.extract("hla.dat", work)
        subprocess.run(
            ["perl", t1k / "t1k-build.pl", "-o", index, "--prefix", "hlaidx", "-d", data], cwd=work, check=True,
        )
    return t1k, index


def protein_allele(name: str) -> str:
    """Resolve an allele at protein resolution without dropping expression annotations."""
    mhc = importlib.import_module("mhcgnomes")
    allele = mhc.parse(name, raise_on_error=False)
    if not isinstance(allele, mhc.Allele):
        raise TypeError(f"Unrecognized MHC allele {name!r}")
    if len(allele.allele_fields) > 2:
        allele = allele.restrict_allele_fields(2)
    return allele.to_string()


def t1k_genotypes(path: Path) -> dict[str, list[str]]:
    """Keep supported primary calls by locus, preserving unresolved alternatives."""
    result: dict[str, list[str]] = {}
    with path.open(encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row or row[0].startswith("#") or row[0].lower() in ("gene", "gene_name"):
                continue
            if len(row) < 5:
                raise ValueError(f"Truncated T1K genotype in {path.name}")
            calls = result.setdefault(row[0], [])
            for i in (2, 5):
                if i >= len(row) or row[i] in ("", "."):
                    continue
                if i + 2 >= len(row):
                    raise ValueError(f"Missing T1K quality in {path.name}")
                quality = float(row[i + 2])
                if not math.isfinite(quality) or quality <= 0:
                    continue
                alternatives = sorted({protein_allele(a.strip()) for a in row[i].split(",") if a.strip()})
                if alternatives:
                    calls.append(",".join(alternatives))
    return result


def parse_t1k_alleles(genotype_tsv: Path) -> list[str]:
    """Return unambiguous alleles with positive per-allele quality."""
    return list(
        dict.fromkeys(call for pair in t1k_genotypes(genotype_tsv).values() for call in pair if "," not in call)
    )


def typing_reads(bam: Path, prefix: Path, threads: int) -> tuple[list[str], int]:
    """Extract complete pairs or a single stream including category zero and singleton reads."""
    sorted_bam = Path(str(prefix) + ".names.bam")
    first, second, unpaired, orphans = [
        Path(str(prefix) + ext) for ext in (".1.fq.gz", ".2.fq.gz", ".unpaired.fq.gz", ".orphans.fq.gz")
    ]
    cpus = str(max(1, threads))
    subprocess.run(["samtools", "sort", "-n", "-@", cpus, "-o", sorted_bam, bam], check=True)
    subprocess.run(
        ["samtools", "fastq", "-@", cpus, "-1", first, "-2", second, "-0", unpaired, "-s", orphans, "-n", sorted_bam],
        check=True,
    )
    counts = []
    for path in (first, second, unpaired, orphans):
        with gzip.open(path, "rb") as handle:
            lines = sum(1 for _ in handle)
        if lines % 4:
            raise ValueError(f"Truncated FASTQ file {path.name}")
        counts.append(lines // 4)
    n = sum(counts)
    if not n or counts[0] != counts[1]:
        raise ValueError(f"Empty or inconsistent HLA read set from {bam.name}")
    if not any(counts[2:]):
        return ["-1", str(first), "-2", str(second)], n
    if not counts[0] and not all(counts[2:]):
        return ["-u", str(unpaired if counts[2] else orphans)], n
    # Distinguish mates in mixed single-end mode. Never let two BGZF writers share a file.
    singles = Path(str(prefix) + ".mixed.fq")
    with singles.open("wb") as output:
        subprocess.run(["samtools", "fastq", "-@", cpus, "-N", sorted_bam], stdout=output, check=True)
    with singles.open("rb") as stream:
        if sum(1 for _ in stream) != n * 4:
            raise ValueError("Read count changed during mixed HLA conversion")
    return ["-u", str(singles)], n


def type_dna_reads(bam: Path, label: str, work: Path, output: Path, cpus: int) -> dict:
    """Run T1K and keep complete but unsupported genotypes as explicit no-calls."""
    t1k, index = ensure_t1k(work, cpus)
    args, count = typing_reads(bam, work / label, cpus)
    output.mkdir(exist_ok=True, parents=True)
    genotype = output / f"{label}_genotype.tsv"
    genotype.unlink(missing_ok=True)
    subprocess.run(
        [t1k / "run-t1k", *args, "--preset", "hla-wgs", "-f", index / "hlaidx_dna_seq.fa",
         "-t", str(cpus), "-o", label, "--od", output], cwd=work, check=True,
    )
    if not genotype.is_file() or not genotype.stat().st_size:
        raise ValueError("T1K did not produce a genotype table")
    calls = parse_t1k_alleles(genotype)
    return {
        "reads": count, "alleles": calls, "status": "called" if calls else "no_call",
        "genotypes": t1k_genotypes(genotype), "t1k_commit": T1K_COMMIT, "ipd_release": HLA_RELEASE,
    }


def run_starphase(bam: Path, reference: Path, output: Path, work: Path, download) -> float:
    """Run a pinned pb-StarPhase on indexed HiFi normal DNA independently of T1K."""
    started = time.monotonic()
    base = "https://github.com/PacificBiosciences/pb-StarPhase"
    archive = "pbstarphase-v2.3.0-x86_64-unknown-linux-gnu.tar.gz"
    database = "pbstarphase_20261030.json.gz"
    work.mkdir(parents=True, exist_ok=True)
    for url, dest, digest in (
        (
            f"{base}/releases/download/v2.3.0/{archive}",
            work / archive,
            "a4cd61130d1bacf3500f3ba66b174d3172b5a55ea3902cc9eb4d3b119f2d250c",
        ),
        (
            f"{base}/raw/v2.3.0/data/v2.3.0/{database}",
            work / database,
            "e36bc04b443ac594fa66b2b2b717fe889f140df1d563e0b52df59e46c0b1e875",
        ),
    ):
        download(url, dest)
        with dest.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"pb-StarPhase checksum mismatch for {dest.name}")
    binary = work / "pbstarphase"
    with tarfile.open(work / archive) as package:
        member = next(m for m in package if m.isfile() and Path(m.name).name == binary.name)
        src = package.extractfile(member)
        if src is None:
            raise ValueError("Missing pb-StarPhase binary")
        with src, binary.open("wb") as target:
            shutil.copyfileobj(src, target)
    binary.chmod(0o755)
    genes = work / "genes.txt"
    genes.write_text("HLA-A\nHLA-B\nHLA-C\nHLA-DQA1\nHLA-DQB1\nHLA-DRB1\n")
    subprocess.run(
        [
            binary,
            "diplotype",
            "--database",
            work / database,
            "--reference",
            reference,
            "--bam",
            bam,
            "--include-set",
            genes,
            "--output-calls",
            output,
        ],
        check=True,
    )
    return time.monotonic() - started


def reconcile_hla(normal: Path, independent: Path) -> dict[str, dict]:
    """Compare independent matched-normal calls without pooling tumor alleles.

    Parameters
    ----------
    normal
        T1K normal DNA genotype TSV.
    independent
        pb-StarPhase calls JSON or LILAC genotype TSV.

    Returns
    -------
    dict
        Per-locus decisions at protein resolution. A single supported T1K
        allele alone cannot distinguish homozygosity from allelic dropout.
    """
    primary = t1k_genotypes(normal)
    second: dict[str, set[tuple[str, ...]]] = {}
    if independent.suffix == ".json":
        details = json.loads(independent.read_text())["gene_details"]
        for locus, record in details.items():
            options = second.setdefault(locus, set())
            for pair in record.get("diplotypes") or ():
                names = (pair.get("hap1"), pair.get("hap2"))
                if all(name and name not in {"NO_MATCH", "NO_CALL", "UNKNOWN"} for name in names):
                    options.add(tuple(sorted(protein_allele(f"{locus}*{name}") for name in names)))
    else:
        by_locus: dict[str, list[str]] = {}
        mhc = importlib.import_module("mhcgnomes")
        with independent.open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                allele = protein_allele(row["Allele"])
                parsed = mhc.parse(allele)
                if not isinstance(parsed, mhc.Allele):
                    raise TypeError(f"Expected an allele, got {allele}")
                locus = parsed.gene.to_string()
                by_locus.setdefault(locus, []).append(allele)
        second = {k: {tuple(sorted(values))} for k, values in by_locus.items()}

    result = {}
    for locus in sorted(set(primary) | set(second) | {"HLA-A", "HLA-B", "HLA-C"}):
        candidates = sorted(second.get(locus, set()))
        calls = sorted(primary.get(locus, []))
        if not calls or not candidates:
            status = "no_call"
        elif len(candidates) != 1 or any("," in a for a in calls):
            status = "ambiguous"
        elif len(calls) != 2 or len(candidates[0]) != 2:
            status = "incomplete"
        elif tuple(calls) != candidates[0]:
            status = "conflict"
        else:
            status = "confirmed"
        result[locus] = {"status": status, "t1k": calls, "independent": candidates}
    return result


def type_matched_normal(
    alignment: str,
    reference: str,
    build: str,
    cpus: str,
    work: str,
    t1k_path: str,
    evidence_path: str,
    independent_path: str | None = None,
) -> None:
    """Type a matched normal on a compiled worker with one copy of the alignment.

    Parameters
    ----------
    alignment, reference
        Indexed normal DNA BAM or CRAM and corresponding FASTA.
    build, cpus, work
        Assembly name, allocated worker threads and attempt-local scratch directory.
    t1k_path, evidence_path
        Output paths for raw calls and evidence including read counts.
    independent_path
        Enable pb-StarPhase on GRCh38 HiFi when an output path is bound.

    Returns
    -------
    None
        The worker stages all requested result files for atomic publication.
    """
    scratch, ref = Path(work), Path(reference)
    threads = max(1, int(cpus) - int(bool(independent_path)))
    header = subprocess.check_output(["samtools", "view", "-H", alignment], text=True)
    contigs = {tag[3:] for row in header.splitlines() if row.startswith("@SQ\t")
               for tag in row.split("\t") if tag.startswith("SN:")}
    chrom = contigs & {"chr6", "6"}
    if len(chrom) != 1:
        raise ValueError("Expected a unique chromosome 6 reference for HLA typing")
    bounds = "28500000-33600000" if build == "GRCh38" else "28000000-34000000"
    region = chrom.pop() + ":" + bounds
    subset = scratch / "normal.mhc.bam"
    subprocess.run(
        ["samtools", "view", "-@", str(threads - 1), "-T", ref, "-bo", subset, alignment, region], check=True,
    )
    genotype = Path(t1k_path)
    label = genotype.name.removesuffix("_genotype.tsv")
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = None
        if independent_path:
            if build != "GRCh38":
                raise ValueError("The pb-StarPhase database requires GRCh38")
            source = Path(alignment)
            if source.suffix.lower() == ".cram":
                subprocess.run(["samtools", "index", subset], check=True)
                source = subset
            future = pool.submit(
                run_starphase, source, ref, Path(independent_path), scratch / "starphase", cached_hla_file
            )
        record = type_dna_reads(subset, label, scratch, scratch, threads)
        shutil.copyfile(scratch / genotype.name, genotype)
        if future and independent_path:
            elapsed = future.result()
            record["pb_starphase"] = {"version": "2.3.0", "database": "20261030", "elapsed_s": round(elapsed, 2)}
            record["concordance"] = reconcile_hla(genotype, Path(independent_path))
    Path(evidence_path).write_text(json.dumps(record, indent=2) + "\n")


def parse_t1k_abundance(genotype_tsv: Path) -> dict[str, dict[str, float]]:
    """Parse quality-filtered per-locus allele abundances from a T1K genotype TSV.

    Follows T1K guidance by rejecting any allele call whose quality is
    nonpositive or non-finite. Returns ``{locus: {protein_allele: abundance}}``.
    """
    by_locus: dict[str, dict[str, float]] = {}
    with genotype_tsv.open(encoding="utf-8") as stream:
        for row in csv.reader(stream, delimiter="\t"):
            if not row or row[0].startswith("#") or row[0].lower() in ("gene", "gene_name"):
                continue
            if len(row) < 5:
                raise ValueError(f"Truncated T1K genotype in {genotype_tsv.name}")
            locus = row[0].strip()
            locus_map = by_locus.setdefault(locus, {})
            for idx in (2, 5):
                if idx >= len(row) or row[idx] in ("", "."):
                    continue
                if idx + 2 >= len(row):
                    raise ValueError(f"Missing T1K quality in {genotype_tsv.name}")
                abund = float(row[idx + 1])
                qual = float(row[idx + 2])
                if not math.isfinite(qual) or qual <= 0 or not math.isfinite(abund):
                    continue
                alts = sorted({protein_allele(a.strip()) for a in row[idx].split(",") if a.strip()})
                if len(alts) == 1:
                    allele = alts[0]
                    locus_map[allele] = max(locus_map.get(allele, 0.0), max(0.0, abund))
    return by_locus


def _parse_lilac_allele_evidence(lilac_path: Path) -> dict[str, dict[str, Any]]:
    """Extract allele-specific tumor DNA copy number, LOH, and somatic hits from LILAC TSV."""
    evidence: dict[str, dict[str, Any]] = {}
    with lilac_path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            raw = (row.get("Allele") or "").strip()
            if not raw:
                continue
            allele = protein_allele(raw)
            cn_raw = row.get("TumorCopyNumber")
            cn_val: float | None = None
            if cn_raw not in (None, "", ".", "NA"):
                try:
                    parsed = float(cn_raw)
                    if math.isfinite(parsed):
                        cn_val = parsed
                except ValueError:
                    cn_val = None
            somatic_hits = 0
            for col in ("SomaticMissense", "SomaticNonsenseOrFrameshift", "SomaticSplice", "SomaticInframeIndel"):
                raw_cnt = row.get(col)
                if raw_cnt not in (None, "", ".", "NA"):
                    try:
                        somatic_hits += int(float(raw_cnt))
                    except ValueError:
                        pass
            evidence[allele] = {
                "dna_copy_number": cn_val,
                "dna_loh": (cn_val < 0.5) if cn_val is not None else None,
                "somatic_hits": somatic_hits,
                "source": "LILAC",
            }
    return evidence


def _parse_lohhla_allele_evidence(lohhla_path: Path) -> dict[str, dict[str, Any]]:
    """Extract allele-specific DNA LOH calls from a LOHHLA prediction table."""
    evidence: dict[str, dict[str, Any]] = {}
    with lohhla_path.open(encoding="utf-8") as stream:
        first = stream.readline()
        if not first:
            return evidence
        delim = "\t" if "\t" in first else ("," if "," in first else None)
        stream.seek(0)
        reader = csv.DictReader(stream, delimiter=delim or "\t")
        for row in reader:
            pval_raw = row.get("PVal_unique") or row.get("LossAllele_PVal")
            pval: float | None = None
            if pval_raw not in (None, "", ".", "NA"):
                try:
                    parsed = float(pval_raw)
                    if math.isfinite(parsed):
                        pval = parsed
                except ValueError:
                    pval = None
            for idx in ("1", "2"):
                raw_a = (row.get(f"HLA_A_type{idx}") or row.get(f"HLA_type{idx}") or "").strip()
                if not raw_a or raw_a in (".", "NA"):
                    continue
                try:
                    allele = protein_allele(raw_a)
                except TypeError:
                    continue
                cn_raw = row.get(f"HLA_type{idx}copyNum_withBAFBin") or row.get(f"HLA_type{idx}copyNum")
                cn_val: float | None = None
                if cn_raw not in (None, "", ".", "NA"):
                    try:
                        parsed = float(cn_raw)
                        if math.isfinite(parsed):
                            cn_val = parsed
                    except ValueError:
                        cn_val = None
                is_lost = bool(cn_val is not None and cn_val < 0.5 and (pval is None or pval < 0.05))
                evidence[allele] = {
                    "dna_copy_number": cn_val,
                    "dna_loh": is_lost if cn_val is not None else None,
                    "dna_loh_pvalue": pval,
                    "source": "LOHHLA",
                }
    return evidence


def _allele_locus(allele: str) -> str:
    mhc = importlib.import_module("mhcgnomes")
    parsed = mhc.parse(allele, raise_on_error=False)
    if isinstance(parsed, mhc.Allele):
        return parsed.gene.to_string()
    return allele.split("*", 1)[0]


def build_hla_allele_status_bundle(
    inherited_alleles: Sequence[str],
    *,
    normal_source: str = "T1K_DNA",
    tumor_dna_t1k_paths: Sequence[Path] = (),
    lilac_paths: Sequence[Path] = (),
    lohhla_paths: Sequence[Path] = (),
    t1k_rna_paths: Sequence[Path] = (),
    mhc_baf_path: Path | None = None,
    tumor_purity: float | None = None,
    concordance: dict[str, dict] | None = None,
) -> dict[str, Any]:
    """Assemble a Vaxrank-compatible MHC allele status bundle from verified normal + tumor evidence.

    Preserves every inherited matched-normal allele, evaluates allele-specific
    DNA copy number/LOH (LILAC/LOHHLA) and RNA expression (T1K RNA) separately
    from locus-level MHC BAF imbalance, and keeps status ``unknown`` whenever
    tumor retention/loss is unassessed (including absence from tumor T1K alone).

    Parameters
    ----------
    inherited_alleles : sequence of str
        Verified matched-normal alleles at protein resolution.
    normal_source : str, default "T1K_DNA"
        Source label for matched-normal genotyping.
    tumor_dna_t1k_paths : sequence of Path, optional
        Tumor DNA T1K genotype TSVs (recorded as observational notes only; never
        drop inherited alleles or establish LOH without copy-number evidence).
    lilac_paths, lohhla_paths : sequence of Path, optional
        Allele-specific tumor DNA copy-number/LOH tables.
    t1k_rna_paths : sequence of Path, optional
        Quality-filtered tumor RNA T1K genotype TSVs for allele-specific expression.
    mhc_baf_path : Path, optional
        Locus-level MHC BAF audit JSON (recorded as locus-level imbalance only,
        never fabricated into allele-specific LOH).
    tumor_purity : float, optional
        Specimen tumor purity carried on allele records.
    concordance : dict, optional
        Optional per-locus normal typing reconciliation from :func:`reconcile_hla`.

    Returns
    -------
    dict
        JSON payload loadable directly by ``vaxrank.mhc_allele_status.load_mhc_allele_status``.
    """
    canonical_inherited = sorted({protein_allele(a) for a in inherited_alleles})
    lilac_ev: dict[str, dict[str, Any]] = {}
    for lp in lilac_paths:
        if lp.is_file():
            lilac_ev.update(_parse_lilac_allele_evidence(lp))
    lohhla_ev: dict[str, dict[str, Any]] = {}
    for lh in lohhla_paths:
        if lh.is_file():
            lohhla_ev.update(_parse_lohhla_allele_evidence(lh))

    tumor_dna_seen: set[str] = set()
    has_tumor_dna_t1k = False
    for tp in tumor_dna_t1k_paths:
        if tp.is_file():
            has_tumor_dna_t1k = True
            tumor_dna_seen.update(parse_t1k_alleles(tp))

    rna_abund_by_locus: dict[str, dict[str, float]] = {}
    has_t1k_rna = False
    for rp in t1k_rna_paths:
        if rp.is_file():
            has_t1k_rna = True
            parsed_rna = parse_t1k_abundance(rp)
            for loc, amap in parsed_rna.items():
                dest = rna_abund_by_locus.setdefault(loc, {})
                for allele, ab in amap.items():
                    dest[allele] = max(dest.get(allele, 0.0), ab)

    locus_imbalance_flag: bool | None = None
    if mhc_baf_path is not None and mhc_baf_path.is_file():
        try:
            baf_doc = json.loads(mhc_baf_path.read_text(encoding="utf-8"))
            if isinstance(baf_doc, dict):
                if "chr6p_imbalance" in baf_doc:
                    locus_imbalance_flag = bool(baf_doc["chr6p_imbalance"])
                elif "mhc_loh_detected" in baf_doc:
                    locus_imbalance_flag = bool(baf_doc["mhc_loh_detected"])
                elif isinstance(baf_doc.get("mean_minor_baf"), (int, float)):
                    locus_imbalance_flag = float(baf_doc["mean_minor_baf"]) < 0.25
        except (OSError, json.JSONDecodeError, ValueError):
            locus_imbalance_flag = None

    # Group inherited alleles by locus for sister-allele RNA silencing comparison.
    inherited_by_locus: dict[str, list[str]] = {}
    for allele in canonical_inherited:
        inherited_by_locus.setdefault(_allele_locus(allele), []).append(allele)

    records: list[dict[str, Any]] = []
    for allele in canonical_inherited:
        locus = _allele_locus(allele)
        notes: list[str] = [f"inherited_from={normal_source}"]
        sources: list[str] = [normal_source]

        dna_cn: float | None = None
        dna_loh: bool | None = None
        dna_loh_pval: float | None = None
        status = "unknown"

        ev_dna = lilac_ev.get(allele) or lohhla_ev.get(allele)
        if ev_dna is not None:
            dna_cn = ev_dna.get("dna_copy_number")
            dna_loh = ev_dna.get("dna_loh")
            dna_loh_pval = ev_dna.get("dna_loh_pvalue")
            sources.append(str(ev_dna.get("source") or "DNA_CN"))
            if dna_loh is True:
                status = "lost"
                notes.append(f"allele_specific_dna_loss(cn={dna_cn})")
            elif dna_loh is False:
                status = "retained"
                notes.append(f"allele_specific_dna_retained(cn={dna_cn})")

        if has_tumor_dna_t1k:
            if allele in tumor_dna_seen:
                notes.append("observed_in_tumor_t1k_dna")
            else:
                notes.append("omitted_in_tumor_t1k_dna(unassessed_without_cn_loh)")

        rna_ratio: float | None = None
        rna_abund: float | None = None
        if has_t1k_rna:
            loc_map = rna_abund_by_locus.get(locus, {})
            inherited_abunds = {a: loc_map.get(a, 0.0) for a in inherited_by_locus.get(locus, [allele])}
            locus_total = sum(inherited_abunds.values())
            rna_abund = inherited_abunds.get(allele, 0.0)
            sister_max = max((v for a, v in inherited_abunds.items() if a != allele), default=0.0)
            if locus_total > 0:
                rna_ratio = round(rna_abund / locus_total, 4)
            elif rna_abund == 0.0 and loc_map:
                rna_ratio = 0.0
            sources.append("T1K_RNA")
            if dna_loh is not True:
                if sister_max >= 10.0 and (rna_abund == 0.0 or (rna_ratio is not None and rna_ratio < 0.05)):
                    status = "silenced"
                    notes.append(f"allele_specific_rna_silenced(abund={rna_abund:.1f},sister_max={sister_max:.1f})")
                elif rna_abund >= 10.0 and (rna_ratio is None or rna_ratio >= 0.15):
                    if status == "unknown":
                        status = "retained"
                    notes.append(f"expressed_in_tumor_rna(abund={rna_abund:.1f})")
                else:
                    notes.append(f"rna_expression_inconclusive(abund={rna_abund:.1f})")

        if locus_imbalance_flag is True:
            notes.append("chr6p_locus_level_imbalance_observed(not_allele_specific_alone)")
        elif locus_imbalance_flag is False:
            notes.append("chr6p_locus_level_balanced")

        rec: dict[str, Any] = {
            "allele": allele,
            "status": status,
            "assay_source": "+".join(dict.fromkeys(sources)),
            "notes": "; ".join(notes),
        }
        if dna_cn is not None:
            rec["dna_copy_number"] = dna_cn
        if dna_loh is not None:
            rec["dna_loh"] = dna_loh
        if dna_loh_pval is not None:
            rec["dna_loh_pvalue"] = dna_loh_pval
        if rna_abund is not None:
            rec["bulk_rna_tpm"] = round(rna_abund, 4)
        if rna_ratio is not None:
            rec["bulk_rna_allele_ratio"] = rna_ratio
        if tumor_purity is not None:
            rec["tumor_purity"] = float(tumor_purity)
        records.append(rec)

    payload: dict[str, Any] = {"alleles": records}
    if concordance is not None:
        payload["concordance"] = concordance
    if locus_imbalance_flag is not None:
        payload["chr6p_locus_imbalance"] = locus_imbalance_flag
    return payload
