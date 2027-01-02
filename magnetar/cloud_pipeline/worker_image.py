"""Build the same annotation cache and provenance record on new and refreshed images.

The builder runs from a staged directory before Magnetar is installed.
Only Python's standard library and the adjacent pins module are available.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
from collections import defaultdict
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING or __package__:
    from . import pins
else:
    import pins


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


def build_annotation_cache(out_dir: Path) -> None:
    """Write coordinate, transcript and cache identity files for the staged GTF."""
    gtf_p, ref_p, fai_p = out_dir / "genes.gtf", out_dir / "ref.fa", out_dir / "ref.fa.fai"
    bed_p = out_dir / "coding.bed"
    meta_p = out_dir / "coding-bed-identity.json"
    junc_p = out_dir / "junctions.bed"
    t2g_p = out_dir / "transcript_to_gene.tsv"
    gspans_p = out_dir / "genes_spans.bed"
    ann_meta_p = out_dir / "annotation-cache-identity.json"
    attributes = re.compile(r'(\w+) "([^"]*)"')
    ref_contigs = {ln.split()[0] for ln in fai_p.read_text(encoding="utf-8").splitlines() if ln.strip()}
    coding = defaultdict(list)
    exons = defaultdict(list)
    genes = {}
    gene_spans = {}
    pad_bp = 25
    with gtf_p.open("r", encoding="utf-8") as fh:
        for line_number, row in enumerate(fh, 1):
            if row.startswith("#"):
                continue
            fields = row.rstrip("\r\n").split("\t")
            if len(fields) != 9:
                raise ValueError(f"Expected nine GTF fields at line {line_number}")
            chrom, _, kind, start_s, end_s, _, strand, _, tags = fields
            if chrom not in ref_contigs:
                raise ValueError(f"GTF contig {chrom!r} missing from ref.fa.fai")
            if kind in ("CDS", "start_codon", "stop_codon"):
                coding[chrom].append((max(0, int(start_s) - 1 - pad_bp), int(end_s) + pad_bp))
            elif kind == "gene":
                s0, e0 = max(0, int(start_s) - 1), int(end_s)
                attrs = dict(attributes.findall(tags))
                gid = attrs.get("gene_id", "")
                if gid:
                    prev = gene_spans.get(gid)
                    gene_spans[gid] = (chrom, min(prev[1], s0), max(prev[2], e0)) if prev else (chrom, s0, e0)
            elif kind in ("exon", "transcript"):
                attrs = dict(attributes.findall(tags))
                tx = attrs.get("transcript_id")
                if not tx:
                    continue
                if kind == "exon":
                    exons[(chrom, strand, tx)].append((int(start_s) - 1, int(end_s)))
                else:
                    raw_gid = attrs.get("gene_id", "")
                    gid_norm = raw_gid.split(".")[0] if ("." in raw_gid and "_PAR_Y" not in raw_gid) else raw_gid
                    genes[tx] = (gid_norm, attrs.get("gene_name", ""))

    intervals = 0
    with bed_p.open("w", encoding="utf-8") as out:
        for chrom in sorted(coding):
            spans = sorted(coding[chrom])
            a, b = spans[0]
            for s, e in spans[1:]:
                if s > b:
                    out.write(f"{chrom}\t{a}\t{b}\n")
                    intervals += 1
                    a, b = s, e
                elif e > b:
                    b = e
            out.write(f"{chrom}\t{a}\t{b}\n")
            intervals += 1

    junctions = set()
    for (chrom, strand, _), spans in exons.items():
        spans.sort()
        for (_, left), (right, _) in itertools.pairwise(spans):
            if right > left:
                junctions.add((chrom, left, right, strand))
    with junc_p.open("w", encoding="utf-8") as out:
        for i, (chrom, start, end, strand) in enumerate(sorted(junctions)):
            a, b = max(0, start - 1), end + 1
            out.write(f"{chrom}\t{a}\t{b}\tj{i}\t0\t{strand}\t{a}\t{b}\t0\t2\t1,1\t0,{b - a - 1}\n")

    with t2g_p.open("w", encoding="utf-8") as out:
        for tx in sorted(genes):
            gid, gname = genes[tx]
            out.write(f"{tx}\t{gid}\t{gname}\n")

    with gspans_p.open("w", encoding="utf-8") as out:
        for gid, (chrom, s0, e0) in sorted(gene_spans.items(), key=lambda kv: (kv[1][0], kv[1][1], kv[1][2])):
            out.write(f"{chrom}\t{s0}\t{e0}\t{gid}\n")

    ref_sha = sha256_file(ref_p)
    gtf_sha = sha256_file(gtf_p)
    meta_p.write_text(
        json.dumps(
            {
                "schema": "magnetar.coding_bed.v1",
                "ref_sha256": ref_sha,
                "gtf_sha256": gtf_sha,
                "bed_sha256": sha256_file(bed_p),
                "pad_bp": pad_bp,
                "intervals": intervals,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    ann_meta_p.write_text(
        json.dumps(
            {
                "schema": "magnetar.annotation_cache.v1",
                "ref_sha256": ref_sha,
                "gtf_sha256": gtf_sha,
                "junctions_sha256": sha256_file(junc_p),
                "transcript_to_gene_sha256": sha256_file(t2g_p),
                "genes_spans_sha256": sha256_file(gspans_p),
                "junctions": len(junctions),
                "transcripts": len(genes),
                "genes": len(gene_spans),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def gcs_generation(uri: str, explicit: str) -> str | None:
    if explicit:
        return explicit
    if not uri.startswith("gs://"):
        return None
    out = subprocess.check_output(
        ["gcloud", "storage", "objects", "describe", uri, "--format=value(generation)"],
        text=True,
        timeout=20,
    ).strip()
    if not out:
        raise RuntimeError(f"Empty GCS object generation for {uri}")
    return out


def tool_version(argv: list[str]) -> str | None:
    try:
        out = subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT, timeout=10).strip()
        return out.splitlines()[0] if out else None
    except (OSError, subprocess.SubprocessError):
        return None


def source_metadata(
    key: str, path: Path, uri: str, generation: str, previous: dict[str, Any] | None,
) -> dict[str, Any]:
    """Bind local bytes to a source once. A refresh never re-downloads these inputs."""
    digest = sha256_file(path)
    if previous is None:
        record: dict[str, Any] = {"uri": uri or None, "size": path.stat().st_size, "sha256": digest}
        if key != "transcriptome":
            record["version"] = gcs_generation(uri, generation)
        return record
    source = previous.get(key)
    if not isinstance(source, dict) or source.get("sha256") != digest or source.get("size") != path.stat().st_size:
        raise ValueError(f"Missing or inconsistent {key} metadata. Rebuild the image from source.")
    if uri and source.get("uri") != uri:
        raise ValueError(f"Cannot change the {key} URI without rebuilding the image")
    if key != "transcriptome" and generation and str(source.get("version")) != generation:
        raise ValueError(f"Cannot change the {key} generation without rebuilding the image")
    return dict(source)


def bundle_identity(
    prebaked: Path,
    tools_dir: Path,
    parabricks: str,
    *,
    refresh: bool,
    packages: dict[str, str],
) -> dict[str, Any]:
    """Describe the image contents using original source metadata for reused inputs."""
    previous = None
    schema = "magnetar.prebaked_bundle.v1"
    if refresh:
        previous = json.loads((prebaked / "bundle-identity.json").read_text(encoding="utf-8"))
        if not isinstance(previous, dict) or previous.get("schema") != schema:
            raise ValueError("Invalid worker image manifest. Rebuild the image from source.")

    env_bin = tools_dir / "tools" / "bin"

    def installed_tool(name: str) -> str | None:
        return tool_version([str(env_bin / name), "--version"]) or tool_version([name, "--version"])

    identity: dict[str, Any] = {
        "schema": schema,
        "image_name": os.environ.get("PREBAKE_IMAGE_NAME") or None,
        "parabricks_image": parabricks,
        "longphase_version": tool_version([str(env_bin / "longphase"), "--version"])
        or ("2.1.2" if (env_bin / "longphase").is_file() else None),
        "ranking_packages": packages,
    }
    ref, fai = prebaked / "ref.fa", prebaked / "ref.fa.fai"
    gtf, tx = prebaked / "genes.gtf", prebaked / "transcripts.fa"
    for key, path, env in (("ref", ref, "REF"), ("gtf", gtf, "GTF"), ("transcriptome", tx, "TRANSCRIPTS")):
        uri = os.environ.get(f"{env}_GCS_URI", "")
        if path.is_file():
            identity[key] = source_metadata(key, path, uri, os.environ.get(f"{env}_GCS_VERSION", ""), previous)
        elif uri or (previous and key in previous):
            raise FileNotFoundError(path)

    if ref.is_file():
        rec = identity["ref"]
        fai_sha = sha256_file(fai)
        if previous is None:
            count = sum(bool(line.strip()) for line in fai.read_text(encoding="utf-8").splitlines())
            rec.update(
                source_size=int(os.environ.get("REF_SOURCE_SIZE") or rec["size"]),
                fai_sha256=fai_sha,
                contig_transform="v7_194_subset" if count == 194 else "no_alt_intact",
                contig_count=count,
            )
        elif rec.get("fai_sha256") != fai_sha or not rec.get("source_size"):
            raise ValueError("Missing original reference size or altered FASTA index. Rebuild the image.")
        mm2 = installed_tool("minimap2")
        identity["indexes"] = {}
        for preset, name in (("map-hifi", "ref.map-hifi.mmi"), ("splice:hq", "ref.splice-hq.mmi")):
            path = prebaked / name
            if path.is_file():
                identity["indexes"][preset] = {
                    "file": name, "size": path.stat().st_size, "ref_sha256": rec["sha256"], "minimap2_version": mm2,
                }

    annotation = {"gtf_sha256": identity["gtf"]["sha256"]} if gtf.is_file() else {}
    genes = prebaked / "genes.bin"
    if annotation and genes.is_file():
        identity["pbfusion_cache"] = {
            "file": genes.name, "size": genes.stat().st_size, "pbfusion_version": installed_tool("pbfusion"), **annotation,
        }
    if tx.is_file():
        transcriptome = identity["transcriptome"]
        transcriptome.update(file=tx.name, **annotation)
        index = prebaked / "transcripts.sfi"
        if index.is_file():
            identity["spearfish_index"] = {
                "file": index.name, "size": index.stat().st_size, "transcriptome_sha256": transcriptome["sha256"],
                "spearfish_version": installed_tool("spearfish"), **annotation,
            }
    hla = prebaked / "hla_nuc.fasta"
    if hla.is_file():
        identity["imgthla"] = {
            "release": os.environ["IMGTHLA_RELEASE"], "file": hla.name, "size": hla.stat().st_size,
            "sha256": sha256_file(hla),
        }
    return identity


def main() -> None:
    """Run one of the worker image build steps from a staged asset directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("requirements")
    commands.add_parser("annotations").add_argument("directory", type=Path)
    for action in ("bake", "refresh"):
        cmd = commands.add_parser(action)
        cmd.add_argument("directory", type=Path)
        cmd.add_argument("tools", type=Path)
        cmd.add_argument("parabricks")
    args = parser.parse_args()
    if args.action == "requirements":
        override = os.environ.get("VAXRANK_PIP_SPEC")
        if override and len(override.splitlines()) != 1:
            parser.error("VAXRANK_PIP_SPEC must be a single requirement")
        for spec in pins.worker_pip_specs():
            print(override if override and spec.startswith("vaxrank==") else spec)
    elif args.action == "annotations":
        build_annotation_cache(args.directory)
    else:
        installed = {pkg: version(pkg) for pkg in pins.WORKER_BASE_PINS | pins.LATEST_PINS}
        record = bundle_identity(
            args.directory, args.tools, args.parabricks, refresh=args.action == "refresh", packages=installed,
        )
        print(json.dumps(record, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
