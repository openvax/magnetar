"""Prepare each selected sequencing library exactly once for the preset worker."""

import concurrent.futures
import gzip
import hashlib
import shutil
import subprocess
import tempfile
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


def alignment_summary(path: Path) -> dict:
    """Check file boundaries and read segment counts without rescanning a whole CRAM."""
    subprocess.run(["samtools", "quickcheck", "-v", path], check=True)
    header = subprocess.check_output(["samtools", "view", "-H", path], text=True)
    lengths, names = {}, set()
    for row in header.splitlines():
        fields = row.split("\t")
        tags = dict(field.split(":", 1) for field in fields[1:] if ":" in field)
        if fields[0] == "@SQ":
            lengths[tags["SN"]] = int(tags["LN"])
        if fields[0] == "@RG" and "SM" in tags:
            names.add(tags["SM"])
    if len(names) > 1:
        raise ValueError(f"Multiple sample names in {path.name}")
    result = {"samples": sorted(names), "lengths": lengths, "mapped_segments": None}
    if path.suffix.lower() == ".bam" and any(
        index.exists() for ext in (".bai", ".csi") for index in (Path(str(path) + ext), path.with_suffix(ext))
    ):
        stats = subprocess.check_output(["samtools", "idxstats", path], text=True)
        counts = [row.split("\t") for row in stats.splitlines()]
        mapped = sum(int(row[2]) for row in counts)
        result.update(mapped_segments=mapped, unmapped_segments=sum(int(row[3]) for row in counts))
        if not mapped:
            raise ValueError(f"No mapped segments in {path.name}")
    return result


def fingerprint_status(shared: int, matches: int) -> str:
    """Apply the same concordance bands in early screening and final Sleuth reports."""
    if shared < 5:
        return "LOW_OVERLAP"
    if matches / shared < 0.75:
        return "POSSIBLE_SAMPLE_SWAP"
    if matches / shared < 0.90:
        return "BORDERLINE"
    return "MATCH"


def panel_concordance(path: Path) -> dict:
    """Compare called diploid genotypes from a single joint, biallelic SNP panel VCF."""
    shared = matches = 0
    seen = set()
    with path.open() as stream:
        for line in stream:
            if line.startswith("#"):
                continue
            fields = line.rstrip().split("\t")
            if len(fields) != 11:
                raise ValueError("Expected two samples in the joint fingerprint VCF")
            if fields[6] not in ("PASS", ".") or any(a not in {"A", "C", "G", "T"} for a in fields[3:5]):
                continue
            key = tuple(fields[:2])
            if key in seen:
                raise ValueError("Repeated locus in the SNP fingerprint")
            seen.add(key)
            gt = fields[8].split(":").index("GT")
            pair = [sorted(value.split(":")[gt].replace("|", "/").split("/")) for value in fields[9:]]
            if any(len(call) != 2 or set(call) - {"0", "1"} for call in pair):
                continue
            shared += 1
            matches += pair[0] == pair[1]
    return {
        "shared_snps": shared,
        "matching_snps": matches,
        "concordance": matches / shared if shared else None,
        "status": fingerprint_status(shared, matches),
    }


def check_alignments(
    files: dict[str, Path], report_path: Path, panel: Path | None = None, reference: Path | None = None
) -> dict:
    """Check aligned libraries before expensive calling and retain diagnostics on failure."""
    import json

    report = {"status": "failed", "alignments": {}, "dna_pair": {"status": "not_assessed"}}
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(3, max(1, len(files)))) as pool:
            summaries = dict(zip(files, pool.map(alignment_summary, files.values())))
        for label, summary in summaries.items():
            report["alignments"][label] = {k: v for k, v in summary.items() if k != "lengths"}
        if summaries:
            reference_lengths = next(iter(summaries.values()))["lengths"]
            for label, summary in summaries.items():
                current = summary["lengths"]
                shared = reference_lengths.keys() & current.keys()
                if not shared or any(current[name] != reference_lengths[name] for name in shared):
                    raise ValueError(f"Incompatible alignment references for {label}")
        if panel is not None:
            if reference is None or not {"normal", "tumor"} <= files.keys():
                raise ValueError("A DNA fingerprint panel requires a reference and both aligned DNA samples")
            with tempfile.TemporaryDirectory(dir=report_path.parent) as work:
                pileup = Path(work) / "pair.bcf"
                genotypes = Path(work) / "pair.vcf"
                subprocess.run(
                    [
                        "bcftools",
                        "mpileup",
                        "--ignore-RG",
                        "-f",
                        reference,
                        "-R",
                        panel,
                        "-Ob",
                        "-o",
                        pileup,
                        files["normal"],
                        files["tumor"],
                    ],
                    check=True,
                )
                subprocess.run(["bcftools", "call", "-mv", "-Ov", "-o", genotypes, pileup], check=True)
                report["dna_pair"] = panel_concordance(genotypes)
            if report["dna_pair"]["status"] in ("LOW_OVERLAP", "POSSIBLE_SAMPLE_SWAP"):
                raise ValueError(f"Review DNA fingerprint before continuing: {report['dna_pair']['status']}")
        report["status"] = "ok"
        return report
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        report["error"] = str(exc)
        raise
    finally:
        report_path.write_text(json.dumps(report, indent=2) + "\n")
