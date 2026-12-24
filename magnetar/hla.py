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
from pathlib import Path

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
