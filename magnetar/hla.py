"""Independent HLA typing and matched-normal evidence reconciliation.

These functions also run in standalone runplz scripts. Keep third-party
imports local so planning does not require HLA dependencies.
"""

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
from pathlib import Path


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
    """Return only unambiguous supported alleles for RNA reference selection."""
    return list(
        dict.fromkeys(call for pair in t1k_genotypes(genotype_tsv).values() for call in pair if "," not in call)
    )


def typing_reads(bam: Path, prefix: Path, threads: int) -> tuple[list[str], int]:
    """Extract complete pairs or a single stream including category zero and singleton reads."""
    sorted_bam = Path(str(prefix) + ".names.bam")
    first, second, singles = [Path(str(prefix) + ext) for ext in (".1.fq.gz", ".2.fq.gz", ".single.fq.gz")]
    cpus = str(max(1, threads))
    subprocess.run(["samtools", "sort", "-n", "-@", cpus, "-o", sorted_bam, bam], check=True)
    subprocess.run(
        ["samtools", "fastq", "-@", cpus, "-1", first, "-2", second, "-0", singles, "-s", singles, "-n", sorted_bam],
        check=True,
    )
    counts = []
    for path in (first, second, singles):
        with gzip.open(path, "rb") as handle:
            counts.append(sum(1 for _ in handle) // 4)
    n = sum(counts)
    if not n or counts[0] != counts[1]:
        raise ValueError(f"Empty or inconsistent HLA read set from {bam.name}")
    if not counts[2]:
        return ["-1", str(first), "-2", str(second)], n
    if counts[0]:
        # T1K cannot mix -u with -1/-2. Keep every record, distinguishing mates.
        singles = Path(str(prefix) + ".mixed.fq")
        with singles.open("wb") as output:
            subprocess.run(["samtools", "fastq", "-@", cpus, "-N", sorted_bam], stdout=output, check=True)
    return ["-u", str(singles)], n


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
