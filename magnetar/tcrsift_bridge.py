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

"""Zero-dependency bridge from 10x V(D)J + GEX TIL/T-cell outputs to ``pirl-unc/tcrsift``."""

from __future__ import annotations

import gzip
import json
import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_TCRSIFT_CONTEXTS: tuple[str, ...] = (
    "solid-tumor",
    "blood",
    "mpe",
    "marrow",
    "stimulated",
)

_CONTEXT_ALIASES: dict[str, str] = {
    "solid-tumor": "solid-tumor",
    "solid_tumor": "solid-tumor",
    "til": "solid-tumor",
    "tumor": "solid-tumor",
    "blood": "blood",
    "pbmc": "blood",
    "mpe": "mpe",
    "marrow": "marrow",
    "bone_marrow": "marrow",
    "stimulated": "stimulated",
    "culture": "stimulated",
}


def normalize_tcrsift_context(raw: str | None) -> str:
    """Normalize a ``tcrsift`` biological context label."""
    if raw is None or not str(raw).strip():
        return "solid-tumor"
    key = str(raw).strip().lower().replace(" ", "_")
    if key in _CONTEXT_ALIASES:
        return _CONTEXT_ALIASES[key]
    raise ValueError(
        f"Unknown tcrsift context {raw!r}; choose from: {', '.join(VALID_TCRSIFT_CONTEXTS)}"
    )


@dataclass(frozen=True)
class TcrSiftSampleEntry:
    """One 10x V(D)J (+ optional paired GEX) sample row for ``tcrsift`` ``samples.yaml``."""

    sample: str
    vdj_dir: str
    gex_dir: str | None = None
    source: str | None = None
    antigen_type: str | None = None
    condition: str | None = None

    def __post_init__(self) -> None:
        if not str(self.sample or "").strip():
            raise ValueError("TcrSiftSampleEntry.sample must be non-empty")
        if not str(self.vdj_dir or "").strip():
            raise ValueError(f"TcrSiftSampleEntry {self.sample!r} requires a non-empty vdj_dir")

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def render_tcrsift_samples_yaml(entries: Sequence[TcrSiftSampleEntry]) -> str:
    """Render a deterministic ``samples.yaml`` matching ``pirl-unc/tcrsift`` schema (pure stdlib)."""
    if not entries:
        raise ValueError("At least one TcrSiftSampleEntry is required to build a tcrsift sample sheet.")
    lines = ["samples:"]
    for entry in entries:
        lines.append(f"  - sample: {json.dumps(entry.sample)}")
        lines.append(f"    vdj_dir: {json.dumps(entry.vdj_dir)}")
        if entry.gex_dir:
            lines.append(f"    gex_dir: {json.dumps(entry.gex_dir)}")
        if entry.source:
            lines.append(f"    source: {json.dumps(entry.source)}")
        if entry.antigen_type:
            lines.append(f"    antigen_type: {json.dumps(entry.antigen_type)}")
        if entry.condition:
            lines.append(f"    condition: {json.dumps(entry.condition)}")
    return "\n".join(lines) + "\n"


def write_tcrsift_sample_sheet(
    entries: Sequence[TcrSiftSampleEntry],
    path: str | Path,
) -> Path:
    """Write a ``tcrsift`` ``samples.yaml`` file and return its resolved path."""
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_tcrsift_samples_yaml(entries), encoding="utf-8")
    return out


def build_tcrsift_command(
    sample_sheet: str | Path,
    output_dir: str | Path,
    *,
    context: str = "solid-tumor",
    species: str = "human",
    assemble: bool = True,
    tcrsift_bin: str | None = None,
    extra_args: Sequence[str] = (),
) -> tuple[str, ...]:
    """Build the ``tcrsift`` CLI invocation for ex vivo TIL prioritization or stimulated cultures.

    - Ex vivo TIL / blood / MPE / marrow:
      ``tcrsift prioritize <samples.yaml> -o <output_dir> --context <context> --species <species> [--assemble]``
    - Antigen-stimulated culture:
      ``tcrsift run --sample-sheet <samples.yaml> --output-dir <output_dir>``
    """
    ctx = normalize_tcrsift_context(context)
    exe = tcrsift_bin or shutil.which("tcrsift") or "tcrsift"
    sheet_s = str(sample_sheet)
    out_s = str(output_dir)
    if ctx == "stimulated":
        cmd = [exe, "run", "--sample-sheet", sheet_s, "--output-dir", out_s]
    else:
        if ctx == "marrow":
            ctx = "blood"
        sp = "mouse" if str(species or "human").strip().lower() in ("mouse", "mus_musculus", "mm10", "mm39") else "human"
        cmd = [exe, "prioritize", sheet_s, "-o", out_s, "--context", ctx, "--species", sp]
        if assemble:
            cmd.append("--assemble")
    cmd.extend(str(a) for a in extra_args if str(a).strip())
    return tuple(cmd)


def cellranger_vdj(
    reference: Path, pairs: Sequence[tuple[Path, Path]], work: Path, cpus: int,
) -> Path:
    """Run Cell Ranger on just the selected paired FASTQs using its lane naming convention."""
    if not reference.is_dir() or not pairs:
        raise ValueError("Cell Ranger V(D)J needs a reference directory and paired reads")
    fastqs = work / "fastqs"
    fastqs.mkdir(parents=True)
    for lane, pair in enumerate(pairs, 1):
        if pair[0].samefile(pair[1]):
            raise ValueError("V(D)J mates must be distinct")
        for mate, source in enumerate(pair, 1):
            dest = fastqs / f"selected_S1_L{lane:03}_R{mate}_001.fastq.gz"
            if source.suffix == ".gz":
                dest.symlink_to(source.resolve())
            else:
                with source.open("rb") as inp, gzip.open(dest, "wb", compresslevel=1) as stream:
                    shutil.copyfileobj(inp, stream)
    subprocess.run(
        ["cellranger", "vdj", "--id=selected", "--sample=selected", f"--reference={reference.resolve()}",
         f"--fastqs={fastqs.resolve()}", f"--localcores={cpus}"], cwd=work, check=True,
    )
    outs = work / "selected" / "outs"
    for name in ("filtered_contig_annotations.csv", "filtered_contig.fasta"):
        if not (outs / name).is_file() or not (outs / name).stat().st_size:
            raise ValueError(f"Missing Cell Ranger V(D)J result {name}")
    return outs


def simpleaf_expression(matrix: Path, barcodes: Path, genes: Path, output: Path) -> Path:
    """Transpose a two-column-map alevin-fry cell-by-gene matrix for a 10x GEX reader.

    Parameters
    ----------
    matrix, barcodes, genes
        Native Matrix Market, row labels and column labels from alevin-fry.
    output
        Fresh directory for the 10x Matrix Market files.

    Returns
    -------
    Path
        A 10x feature-by-cell directory. Multi-state USA matrices require
        a separately specified biological aggregation and are rejected.
    """
    rows = barcodes.read_text().splitlines()
    columns = genes.read_text().splitlines()
    for ids in (rows, columns):
        if not ids or len(set(ids)) != len(ids) or any(not label or "\t" in label for label in ids):
            raise ValueError("Expected nonempty unique cell and gene identifiers")
    output.mkdir(exist_ok=False, parents=True)
    with matrix.open() as src, gzip.open(output / "matrix.mtx.gz", "wt") as dst:
        header = src.readline()
        if header.split() not in (
            ["%%MatrixMarket", "matrix", "coordinate", "real", "general"],
            ["%%MatrixMarket", "matrix", "coordinate", "integer", "general"],
        ):
            raise ValueError("Expected an alevin-fry coordinate matrix")
        dst.write(header)
        records = (line for line in src if line.strip() and not line.startswith("%"))
        cells, features, nnz = map(int, next(records, "").split())
        if (cells, features) != (len(rows), len(columns)):
            raise ValueError("GEX dimensions do not match labels. Supply gene-level counts from a two-column map.")
        dst.write(f"{features} {cells} {nnz}\n")
        count = 0
        for line in records:
            row, col, value = line.split()
            if not 1 <= int(row) <= cells or not 1 <= int(col) <= features:
                raise ValueError("GEX matrix index outside cell or gene labels")
            if not math.isfinite(float(value)) or float(value) < 0:
                raise ValueError("Expected a nonnegative cell count")
            dst.write(f"{col} {row} {value}\n")
            count += 1
        if count != nnz:
            raise ValueError("GEX matrix entry count mismatch")
    with gzip.open(output / "features.tsv.gz", "wt") as stream:
        for gene in columns:
            stream.write(f"{gene}\t{gene}\tGene Expression\n")
    with gzip.open(output / "barcodes.tsv.gz", "wt") as stream:
        stream.write("\n".join(rows) + "\n")
    return output


def starsolo(
    work: Path, index: str, chemistry: str, cpus: str, whitelist: str, reads: Sequence[str],
) -> tuple[Path, ...]:
    """Align a paired 10x library, returning the indexed alignment and filtered counts."""
    if not Path(index).is_dir() or not Path(whitelist).is_file():
        raise ValueError("STARsolo needs a mounted genome index and a barcode whitelist")
    if not reads or len(reads) % 2 or any("," in item for item in reads):
        raise ValueError("STARsolo expects paired FASTQs with no commas in their paths")
    if chemistry not in {"10xv2", "10xv3", "5prime"}:
        raise ValueError(f"Unsupported STARsolo chemistry {chemistry!r}")
    compressed = {path.endswith(".gz") for path in reads}
    if len(compressed) > 1:
        raise ValueError("STARsolo needs consistently compressed or plain FASTQs")
    if whitelist.endswith(".gz"):
        target = work / "barcodes.txt"
        with gzip.open(whitelist, "rb") as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst)
        whitelist = str(target)
    r1, r2 = (",".join(reads[mate::2]) for mate in range(2))
    # The 5-prime option is for paired cDNA with R1 extending past the adapter.
    mates = [r2, r1]
    if chemistry == "5prime":
        mates = [r1, r2, "--soloBarcodeMate", "1", "--clip5pNbases", "39", "0"]
    prefix = str(work / "solo.")
    subprocess.run([
        "STAR", "--runThreadN", cpus, "--genomeDir", index, "--readFilesIn", *mates,
        *(["--readFilesCommand", "gunzip", "-c"] if True in compressed else []),
        "--soloType", "CB_UMI_Simple", "--soloCBwhitelist", whitelist,
        "--soloUMIlen", "12" if chemistry == "10xv3" else "10",
        "--outSAMtype", "BAM", "SortedByCoordinate", "--outSAMattributes", "NH", "HI", "nM", "AS", "CR", "UR", "CB", "UB",
        "--outFileNamePrefix", prefix,
    ], check=True)
    bam = Path(prefix + "Aligned.sortedByCoord.out.bam")
    subprocess.run(["samtools", "index", "-@", cpus, str(bam)], check=True)
    mex = Path(prefix + "Solo.out") / "Gene" / "filtered"
    return bam, Path(str(bam) + ".bai"), mex / "matrix.mtx", mex / "barcodes.tsv", mex / "features.tsv"


def single_cell_worker(tool: str, work_dir: str, *args: str) -> None:
    """Bind staged, worker-local paths for V(D)J, GEX conversion and TCR prioritization."""
    work = Path(work_dir)
    if tool == "starsolo":
        index, chemistry, cpus, whitelist, *reads = args[5:]
        sources = starsolo(work, index, chemistry, cpus, whitelist, reads)
        for src, dest in zip(sources, args[:5], strict=True):
            if not src.is_file() or not src.stat().st_size:
                raise ValueError(f"Missing STARsolo output {src.name}")
            shutil.move(src, dest)
    elif tool == "cellsnp-lite":
        bam, barcodes, variants, cpus, dest = args
        output = work / "cellsnp"
        subprocess.run([
            "cellsnp-lite", "-s", bam, "-b", barcodes, "-R", variants, "-O", str(output),
            "-p", cpus, "--genotype", "--gzip",
        ], check=True)
        result = output / "cellSNP.cells.vcf.gz"
        with gzip.open(result, "rt") as stream:
            if not any(line.startswith("#CHROM\t") and len(line.rstrip().split("\t")) > 9 for line in stream):
                raise ValueError("cellsnp-lite produced no per-cell genotype columns")
        shutil.move(result, dest)
    elif tool == "cellranger-vdj":
        ref, cpus, annotations, fasta, *reads = args
        sources = iter(map(Path, reads))
        result = cellranger_vdj(Path(ref), list(zip(sources, sources, strict=True)), work, int(cpus))
        shutil.copyfile(result / "filtered_contig_annotations.csv", annotations)
        shutil.copyfile(result / "filtered_contig.fasta", fasta)
    elif tool == "simpleaf":
        matrix, barcodes, genes, index, chemistry, cpus, whitelist, *reads = args
        if not Path(index).is_dir() or not reads or len(reads) % 2:
            raise ValueError("simpleaf requires a mounted index directory and paired FASTQs")
        if any("," in name for name in reads):
            raise ValueError("simpleaf uses commas between lane paths. Rename files containing commas.")
        cmd = [
            "simpleaf", "quant", "-i", index, "-c", chemistry, "-t", cpus,
            "-1", ",".join(reads[::2]), "-2", ",".join(reads[1::2]),
            "-r", "cr-like", "-o", str(work / "quant"), "-u",
        ]
        if whitelist:
            cmd.append(whitelist)
        subprocess.run(cmd, check=True)
        native = work / "quant" / "af_quant" / "alevin"
        mex = simpleaf_expression(
            native / "quants_mat.mtx", native / "quants_mat_rows.txt", native / "quants_mat_cols.txt", work / "mex",
        )
        for dest in (matrix, barcodes, genes):
            shutil.copyfile(mex / Path(dest).name, dest)
    elif tool == "tcrsift":
        context, species, candidates, constructs, *records = args
        entries = []
        fields = iter(records)
        for sample, vdj, gex in zip(fields, fields, fields, strict=True):
            v = Path(vdj)
            g = Path(gex) if gex else None
            entries.append(TcrSiftSampleEntry(
                sample=sample, vdj_dir=str(v.parent if v.is_file() else v),
                gex_dir=str(g.parent if g.is_file() else g) if g else None,
            ))
        sheet = write_tcrsift_sample_sheet(entries, work / "samples.yaml")
        output = work / "prioritized"
        subprocess.run(build_tcrsift_command(sheet, output, context=context, species=species), check=True)
        clones = "data/clonotypes.csv" if context == "stimulated" else "candidate_clones.csv"
        shutil.copyfile(output / clones, candidates)
        table = output / ("data/full_sequences.csv" if context == "stimulated" else "candidate_constructs.csv")
        shutil.copyfile(table, constructs)
    else:
        raise ValueError(f"Unrecognized single-cell stage {tool}")
