"""Prepare each selected sequencing library exactly once for the preset worker."""

import concurrent.futures
import gzip
import hashlib
import shutil
import subprocess
from pathlib import Path


def prepare_libraries(inputs: dict, work: Path, cpus: int, fetch, reference) -> dict:
    """Materialize split libraries in declaration order and honor explicit realignment."""
    prepared = inputs.copy()
    for library in ("tumor_dna", "normal_dna", "rna"):
        for kind in ("fastq_1", "fastq_2", "ubam", "bam"):
            key = f"{library}_{kind}"
            paths = inputs.get(key + ("_lanes" if kind.startswith("fastq") else "s")) or ()
            if not paths:
                continue
            if len(paths) == 1:
                prepared[key] = paths[0]
                continue
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, cpus)) as pool:
                files = list(pool.map(lambda path: fetch(path, work), paths))
            if kind.startswith("fastq"):
                merged = work / f"{key}.fastq.gz"
                with merged.open("wb") as out:
                    for path in files:
                        with path.open("rb") as src:
                            if src.peek(2)[:2] == b"\x1f\x8b":
                                shutil.copyfileobj(src, out)
                            else:
                                with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=1) as compressed:
                                    shutil.copyfileobj(src, compressed)
            else:
                merged = work / f"{key}.bam"
                if kind == "ubam":
                    subprocess.run(["samtools", "cat", "-o", merged, *files], check=True)
                else:
                    ref = ["--reference", reference()] if any(p.suffix == ".cram" for p in files) else []
                    subprocess.run(["samtools", "merge", "-f", "-@", str(cpus), *ref, merged, *files], check=True)
                    subprocess.run(["samtools", "index", merged], check=True)
            prepared[key] = str(merged)

        if not inputs.get(f"realign_{library}"):
            continue
        source = prepared.get(f"{library}_bam")
        if not source:
            raise ValueError(f"Realignment requires a BAM or CRAM for {library}")
        if prepared.get(f"{library}_fastq_1") or prepared.get(f"{library}_ubam"):
            raise ValueError(f"Choose either raw reads or realignment for {library}")
        bam = fetch(source, work)
        ref_args = ["--reference", reference()] if bam.suffix == ".cram" else []
        collated = work / f"{library}.names.bam"
        subprocess.run(["samtools", "sort", "-n", "-@", str(cpus), *ref_args, "-o", collated, bam], check=True)
        platform = inputs.get("rna_platform" if library == "rna" else "dna_platform")
        if platform in ("pacbio_hifi", "ont"):
            out = work / f"{library}.reset.fastq.gz"
            paired = work / f"{library}.unexpected.fq.gz"
            subprocess.run(
                ["samtools", "fastq", "-T", "MM,ML,Mm,Ml", "-0", out, "-1", paired, "-2", paired, collated], check=True
            )
            with gzip.open(paired) as stream:
                if stream.read(1):
                    raise ValueError(f"Paired records found in long reads for {library}")
            prepared[f"{library}_fastq_1"] = str(out)
        else:
            one, two, orphan = (work / f"{library}.{part}.fastq.gz" for part in ("1", "2", "orphan"))
            subprocess.run(
                ["samtools", "fastq", "-1", one, "-2", two, "-s", orphan, "-0", orphan, collated], check=True
            )
            with gzip.open(orphan) as stream:
                if stream.read(1):
                    raise ValueError(f"Unpaired reads in paired-end realignment for {library}")
            prepared[f"{library}_fastq_1"] = str(one)
            prepared[f"{library}_fastq_2"] = str(two)
        prepared[f"{library}_bam"] = None
    return prepared


def file_identity(path: Path) -> str:
    """Hash file contents for reuse checks, including index side effects."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt_files(root: Path, outputs: list[str]) -> dict[str, str]:
    """Identify non-empty stage outputs and their companion indexes for reuse."""
    result = {}
    for relative in outputs:
        path = (root / relative).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file() or not path.stat().st_size:
            return {}
        result[relative] = file_identity(path)
        for suffix, extensions in ((".bam", (".bai", ".csi")), (".cram", (".crai",)), (".vcf.gz", (".tbi", ".csi"))):
            if path.name.endswith(suffix):
                indexes = [Path(str(path) + ext) for ext in extensions]
                index = next(
                    (
                        p
                        for p in indexes
                        if p.is_file() and p.stat().st_size and p.stat().st_mtime_ns >= path.stat().st_mtime_ns
                    ),
                    None,
                )
                if index is None:
                    return {}
                result[str(index.relative_to(root.resolve()))] = file_identity(index)
    return result
