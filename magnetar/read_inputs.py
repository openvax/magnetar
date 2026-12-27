"""Prepare each selected sequencing library exactly once for the preset worker."""

import concurrent.futures
import gzip
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path


def gzip_has_reads(path: Path) -> bool:
    """Return True if a gzipped FASTQ file contains at least one decompressed byte."""
    if not path.is_file() or not path.stat().st_size:
        return False
    with gzip.open(path, "rb") as stream:
        return bool(stream.read(1))


def count_fastq_reads(path: Path) -> int:
    """Count FASTQ records in a plain or gzipped FASTQ file."""
    with path.open("rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    opener = gzip.open if is_gz else open
    lines = 0
    with opener(path, "rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            lines += chunk.count(b"\n")
    return lines // 4


def merge_fastq_lanes(files: list[Path], dest: Path) -> list[int]:
    """Concatenate plain or gzipped FASTQ lanes into a valid gzipped file and return per-lane read counts."""
    lane_counts: list[int] = []
    with dest.open("wb") as out:
        for path in files:
            with path.open("rb") as probe:
                is_gz = probe.read(2) == b"\x1f\x8b"
            lane_counts.append(count_fastq_reads(path))
            with path.open("rb") as src:
                if is_gz:
                    shutil.copyfileobj(src, out)
                else:
                    with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=1) as compressed:
                        shutil.copyfileobj(src, compressed)
    return lane_counts


def prepare_libraries(inputs: dict, work: Path, cpus: int, fetch, reference) -> dict:
    """Materialize split libraries in declaration order, honor explicit realignment, and record library inventory."""
    work.mkdir(parents=True, exist_ok=True)
    prepared = inputs.copy()
    inventory: dict[str, dict] = {}
    for library in ("tumor_dna", "normal_dna", "rna"):
        lib_info: dict = {"realigned": False, "sources": {}}
        for kind in ("fastq_1", "fastq_2", "ubam", "bam"):
            key = f"{library}_{kind}"
            paths = inputs.get(key + ("_lanes" if kind.startswith("fastq") else "s")) or ()
            if not paths:
                scalar = inputs.get(key)
                if scalar:
                    entry: dict = {"paths": [scalar], "merged": False}
                    local_p = Path(scalar)
                    if kind.startswith("fastq") and local_p.is_file():
                        cnt = count_fastq_reads(local_p)
                        entry["lane_read_counts"] = [cnt]
                        entry["total_reads"] = cnt
                    lib_info["sources"][kind] = entry
                continue
            if len(paths) == 1:
                prepared[key] = paths[0]
                entry = {"paths": list(paths), "merged": False}
                local_p = Path(paths[0])
                if kind.startswith("fastq") and local_p.is_file():
                    cnt = count_fastq_reads(local_p)
                    entry["lane_read_counts"] = [cnt]
                    entry["total_reads"] = cnt
                lib_info["sources"][kind] = entry
                continue
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, cpus)) as pool:
                files = list(pool.map(lambda path: fetch(path, work), paths))
            if kind.startswith("fastq"):
                merged = work / f"{key}.fastq.gz"
                lane_counts = merge_fastq_lanes(files, merged)
                lib_info["sources"][kind] = {
                    "paths": list(paths),
                    "merged": True,
                    "output": str(merged),
                    "lane_read_counts": lane_counts,
                    "total_reads": sum(lane_counts),
                }
            else:
                merged = work / f"{key}.bam"
                if kind == "ubam":
                    subprocess.run(["samtools", "cat", "-o", merged, *files], check=True)
                else:
                    ref = ["--reference", reference()] if any(p.suffix == ".cram" for p in files) else []
                    subprocess.run(["samtools", "merge", "-f", "-@", str(cpus), *ref, merged, *files], check=True)
                    subprocess.run(["samtools", "index", merged], check=True)
                lib_info["sources"][kind] = {"paths": list(paths), "merged": True, "output": str(merged)}
            prepared[key] = str(merged)

        if inputs.get(f"realign_{library}"):
            source = prepared.get(f"{library}_bam")
            if not source:
                raise ValueError(f"Realignment requires a BAM or CRAM for {library}")
            if prepared.get(f"{library}_fastq_1") or prepared.get(f"{library}_ubam"):
                raise ValueError(f"Choose either raw reads or realignment for {library}")
            bam = fetch(source, work)
            ref_args = ["--reference", reference()] if bam.suffix == ".cram" else []
            platform = inputs.get("rna_platform" if library == "rna" else "dna_platform")
            lib_info["realigned"] = True
            lib_info["realign_source"] = str(source)
            if platform in ("pacbio_hifi", "ont"):
                reset_bam = work / f"{library}.reset.bam"
                subprocess.run(
                    ["samtools", "reset", "-@", str(cpus), "--no-PG", *ref_args, "-o", reset_bam, bam],
                    check=True,
                )
                out = work / f"{library}.reset.fastq.gz"
                paired_1 = work / f"{library}.unexpected.1.fq.gz"
                paired_2 = work / f"{library}.unexpected.2.fq.gz"
                subprocess.run(
                    [
                        "samtools", "fastq", "-@", str(cpus), "-F", "0x900",
                        "-T", "MM,ML,Mm,Ml", "-0", out, "-1", paired_1, "-2", paired_2, reset_bam,
                    ],
                    check=True,
                )
                if gzip_has_reads(paired_1) or gzip_has_reads(paired_2):
                    raise ValueError(f"Paired records found in long reads for {library}")
                out_reads = count_fastq_reads(out)
                if out_reads == 0:
                    raise ValueError(f"Realignment extracted zero long reads for {library}")
                prepared[f"{library}_fastq_1"] = str(out)
                lib_info["layout"] = "single_end_long_read"
                lib_info["extracted_reads"] = out_reads
            else:
                collated = work / f"{library}.names.bam"
                subprocess.run(
                    ["samtools", "sort", "-n", "-@", str(cpus), *ref_args, "-o", collated, bam],
                    check=True,
                )
                one = work / f"{library}.1.fastq.gz"
                two = work / f"{library}.2.fastq.gz"
                singleton = work / f"{library}.singleton.fastq.gz"
                unpaired = work / f"{library}.unpaired.fastq.gz"
                subprocess.run(
                    [
                        "samtools", "fastq", "-@", str(cpus), "-F", "0x900",
                        "-1", one, "-2", two, "-s", singleton, "-0", unpaired, collated,
                    ],
                    check=True,
                )
                has_1 = gzip_has_reads(one)
                has_2 = gzip_has_reads(two)
                has_s = gzip_has_reads(singleton)
                has_0 = gzip_has_reads(unpaired)
                if has_1 or has_2:
                    if not (has_1 and has_2) or has_s or has_0:
                        raise ValueError(f"Unpaired reads in paired-end realignment for {library}")
                    prepared[f"{library}_fastq_1"] = str(one)
                    prepared[f"{library}_fastq_2"] = str(two)
                    lib_info["layout"] = "paired_end"
                    lib_info["extracted_reads_r1"] = count_fastq_reads(one)
                    lib_info["extracted_reads_r2"] = count_fastq_reads(two)
                elif library == "rna" and has_0 and not has_s:
                    prepared[f"{library}_fastq_1"] = str(unpaired)
                    prepared[f"{library}_fastq_2"] = None
                    lib_info["layout"] = "single_end"
                    lib_info["extracted_reads_r1"] = count_fastq_reads(unpaired)
                else:
                    raise ValueError(f"Unpaired or empty reads in realignment for {library}")
            prepared[f"{library}_bam"] = None
        if lib_info["sources"] or lib_info["realigned"]:
            inventory[library] = lib_info
    prepared["library_inventory"] = inventory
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
        if path.name.lower().endswith((".ubam", ".segmented.bam", ".dedup.bam")):
            continue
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
    total_ref_bp = sum(lengths.values())
    result = {
        "samples": sorted(names),
        "lengths": lengths,
        "total_reference_bp": total_ref_bp,
        "mapped_segments": None,
        "unmapped_segments": None,
        "mapped_fraction": None,
    }
    ext_lower = path.suffix.lower()
    has_bam_idx = ext_lower == ".bam" and any(
        index.exists() for ext in (".bai", ".csi") for index in (Path(str(path) + ext), path.with_suffix(ext))
    )
    has_cram_idx = ext_lower == ".cram" and any(
        index.exists() for index in (Path(str(path) + ".crai"), path.with_suffix(".crai"))
    )
    if has_bam_idx or has_cram_idx:
        stats = subprocess.check_output(["samtools", "idxstats", path], text=True)
        counts = [row.split("\t") for row in stats.splitlines() if len(row.split("\t")) >= 4]
        if counts:
            mapped = sum(int(row[2]) for row in counts)
            unmapped = sum(int(row[3]) for row in counts)
            total_segs = mapped + unmapped
            result.update(
                mapped_segments=mapped,
                unmapped_segments=unmapped,
                mapped_fraction=round(mapped / total_segs, 4) if total_segs else 0.0,
            )
            if not mapped:
                raise ValueError(f"No mapped segments in {path.name}")
    elif ext_lower in (".bam", ".cram"):
        flagstat = subprocess.run(["samtools", "flagstat", path], capture_output=True, text=True, check=False)
        if flagstat.returncode == 0 and flagstat.stdout.strip():
            total_segs = None
            mapped = None
            for line in flagstat.stdout.splitlines():
                toks = line.split()
                if len(toks) >= 4 and toks[0].isdigit():
                    if "in total" in line:
                        total_segs = int(toks[0])
                    elif "mapped (" in line and "primary mapped" not in line and "mate mapped" not in line:
                        mapped = int(toks[0])
            if mapped is not None:
                unmapped = max(0, (total_segs or mapped) - mapped)
                result.update(
                    mapped_segments=mapped,
                    unmapped_segments=unmapped,
                    mapped_fraction=round(mapped / total_segs, 4) if total_segs else 0.0,
                )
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
