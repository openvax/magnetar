"""General-purpose Magnetar cloud pipeline worker entry points. Invoked once per isolated runplz call."""

from __future__ import annotations

import base64
import csv
import gzip
import hashlib
import importlib
import itertools
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, nullcontext, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

from magnetar.admission import Task, schedule
from magnetar.handoff import combine_handoff_metrics, fetch_handoff
from magnetar.io_architecture import (
    PhasingExecutionPlan,
    advise_path_dontneed,
    build_native_htslib_binary,
    choose_phasing_plan,
    detect_gds_support,
    detect_scratch_storage_profile,
    merge_inline_qc_reports,
    parse_inline_qc_json,
)
from magnetar.manifest import infer_minimap2_preset
from magnetar.ultra_dag import fused_role_key, is_align_chunk_role

PARABRICKS_IMAGE = "nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1"
PARABRICKS_IMAGE_DIGEST = "sha256:44206e2b522e87370c1107c774f52c5859af9b8f3408aa7232de4bbe3c24953c"
BASE = Path(__file__).resolve().parent


def resolve_patient_context(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Extract normalized patient and specimen metadata from a worker config dict."""
    patient = dict((config or {}).get("patient") or {})
    patient_id = str(patient.get("patient_id") or "patient").strip() or "patient"
    specimen_id = str(patient.get("specimen_id") or patient_id).strip() or patient_id
    normal_sample_id = str(patient.get("normal_sample_id") or f"{patient_id}_normal").strip()
    tumor_sample_id = str(patient.get("tumor_sample_id") or patient_id).strip()
    rna_sample_id = str(patient.get("rna_sample_id") or f"{patient_id}_rna").strip()
    genome_build = str(patient.get("genome_build") or "GRCh38").strip() or "GRCh38"
    raw_ct = patient.get("cancer_type")
    cancer_type = str(raw_ct).strip() if raw_ct is not None and str(raw_ct).strip() else None
    specimen_type = str(patient.get("specimen_type") or "tissue").strip() or "tissue"
    raw_nst = patient.get("normal_specimen_type")
    normal_specimen_type = str(raw_nst).strip() if raw_nst is not None and str(raw_nst).strip() else None
    raw_hla = patient.get("hla_alleles")
    if isinstance(raw_hla, str):
        hla_alleles = tuple(tok.strip() for tok in raw_hla.split(",") if tok.strip())
    elif raw_hla:
        hla_alleles = tuple(str(tok).strip() for tok in raw_hla if str(tok).strip())
    else:
        hla_alleles = ()
    hla_typing_source = str(patient.get("hla_typing_source") or "manifest").strip() or "manifest"
    raw_purity = patient.get("tumor_purity")
    tumor_purity = float(raw_purity) if raw_purity is not None else None
    return {
        "patient_id": patient_id,
        "specimen_id": specimen_id,
        "normal_sample_id": normal_sample_id,
        "tumor_sample_id": tumor_sample_id,
        "rna_sample_id": rna_sample_id,
        "genome_build": genome_build,
        "cancer_type": cancer_type,
        "specimen_type": specimen_type,
        "normal_specimen_type": normal_specimen_type,
        "hla_alleles": hla_alleles,
        "hla_typing_source": hla_typing_source,
        "tumor_purity": tumor_purity,
    }


def emit_telemetry(kind, task, *, observed=None, requested=None, reason=None):
    """Best-effort live runplz 5.13+ worker telemetry emission."""
    with suppress(Exception):
        from runplz import telemetry

        telemetry.emit(kind, task, observed=observed, requested=requested, reason=reason)


def run(*argv, **options):
    print(datetime.now(UTC).isoformat(), argv[0], str(argv[1])[:50], flush=True)
    subprocess.run([str(s) for s in argv], check=True, **options)


class StepTimingLog:
    """Durable line-buffered JSONL step timer persisted across worker timeouts/failures (#165, #178)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._timings: dict[str, float] = {}

    def emit(self, event: dict) -> None:
        line = json.dumps(event, sort_keys=True) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            with suppress(OSError):
                os.fsync(fh.fileno())

    def step(self, name: str, *, input_bytes: int | None = None, details: dict | None = None):
        from contextlib import contextmanager

        @contextmanager
        def _ctx():
            t0 = time.monotonic()
            self.emit(
                {
                    "schema": "magnetar.step_timing.v1",
                    "step": name,
                    "phase": "start",
                    "at": time.time(),
                    **({"input_bytes": int(input_bytes)} if input_bytes is not None else {}),
                    **({"details": details} if details else {}),
                }
            )
            state: dict = {}
            try:
                yield state
            except BaseException as exc:
                elapsed = round(time.monotonic() - t0, 3)
                with self._lock:
                    self._timings[name] = elapsed
                self.emit(
                    {
                        "schema": "magnetar.step_timing.v1",
                        "step": name,
                        "phase": "error",
                        "at": time.time(),
                        "elapsed_s": elapsed,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
                raise
            else:
                elapsed = round(time.monotonic() - t0, 3)
                with self._lock:
                    self._timings[name] = elapsed
                self.emit(
                    {
                        "schema": "magnetar.step_timing.v1",
                        "step": name,
                        "phase": "end",
                        "at": time.time(),
                        "elapsed_s": elapsed,
                        **({"output_bytes": int(state["output_bytes"])} if "output_bytes" in state else {}),
                        **({"details": state["details"]} if "details" in state else {}),
                    }
                )

        return _ctx()

    @property
    def timings(self) -> dict[str, float]:
        with self._lock:
            return dict(self._timings)


def parallel(*calls):
    with ThreadPoolExecutor(max_workers=len(calls)) as executor:
        futures = [executor.submit(fn) for fn in calls]
        return [f.result() for f in futures]


def script(command, *args):
    run("bash", "-euo", "pipefail", "-c", command, "magnetar", *args)


def checked_fetch(item, target):
    from runplz import storage

    if "uri" not in item:
        shutil.copyfile(BASE / item["local"], target)
    else:
        remote = storage.ref(item["uri"], version=item["version"], kind="file")
        result = remote.materialize(Path(target))
        if result.version != item["version"]:
            raise ValueError("Input generation changed")
    if Path(target).stat().st_size != item["size"]:
        raise ValueError("Input length mismatch")


PREBAKED_BUNDLE_SCHEMA = "magnetar.prebaked_bundle.v1"
PARABRICKS_48_GDS_TOOLS = frozenset({"minimap2", "fq2bam", "rna_fq2bam"})


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b""):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def load_prebaked_bundle_identity(prebaked_dir: Path | str | None) -> dict | None:
    """Load verified pre-baked bundle identity metadata, or return None if absent/invalid (#142)."""
    if not prebaked_dir:
        return None
    manifest = Path(prebaked_dir) / "bundle-identity.json"
    if not manifest.is_file():
        return None
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    schema = data.get("schema")
    if schema != PREBAKED_BUNDLE_SCHEMA and not (
        isinstance(schema, str) and schema.startswith("magnetar.") and schema.endswith("prebaked_bundle.v1")
    ):
        return None
    return data


def verify_prebaked_reference(prebaked_dir: Path | str | None, ref_item: dict) -> dict | None:
    """Return verified pre-baked reference metadata iff source URI/version/size and digests match (#142)."""
    bundle = load_prebaked_bundle_identity(prebaked_dir)
    if bundle is None or not prebaked_dir:
        return None
    ref_meta = bundle.get("ref")
    if not isinstance(ref_meta, dict):
        return None
    base = Path(prebaked_dir)
    baked_fa = base / "ref.fa"
    baked_fai = base / "ref.fa.fai"
    if not (baked_fa.is_file() and baked_fai.is_file()):
        return None
    expected_uri = ref_item.get("uri")
    if expected_uri and ref_meta.get("uri") != expected_uri:
        return None
    expected_ver = ref_item.get("version")
    if expected_ver and str(ref_meta.get("version") or "") != str(expected_ver):
        return None
    expected_size = ref_item.get("size")
    recorded_src_size = ref_meta.get("source_size", ref_meta.get("size"))
    if expected_size is not None and recorded_src_size != expected_size:
        return None
    if ref_meta.get("size") is not None and baked_fa.stat().st_size != ref_meta["size"]:
        return None
    if not ref_meta.get("sha256") or _file_sha256(baked_fa) != ref_meta["sha256"]:
        return None
    if not ref_meta.get("fai_sha256") or _file_sha256(baked_fai) != ref_meta["fai_sha256"]:
        return None
    expected_sha = ref_item.get("sha256")
    if expected_sha:
        norm_exp = expected_sha if str(expected_sha).startswith("sha256:") else f"sha256:{expected_sha}"
        if ref_meta.get("contig_transform") == "no_alt_intact" and ref_meta["sha256"] != norm_exp:
            return None
    return ref_meta


def verify_prebaked_mmi(
    prebaked_dir: Path | str | None,
    preset: str,
    *,
    active_ref_sha256: str | None = None,
) -> Path | None:
    """Return pre-baked minimap2 ``.mmi`` path iff bound to the active verified reference FASTA (#142)."""
    bundle = load_prebaked_bundle_identity(prebaked_dir)
    if bundle is None or not prebaked_dir:
        return None
    idx_meta = (bundle.get("indexes") or {}).get(preset)
    if not isinstance(idx_meta, dict):
        return None
    fname = idx_meta.get("file") or f"ref.{preset.replace(':', '-')}.mmi"
    mmi_path = Path(prebaked_dir) / str(fname)
    if not mmi_path.is_file():
        return None
    if idx_meta.get("size") is not None and mmi_path.stat().st_size != idx_meta["size"]:
        return None
    ref_sha = active_ref_sha256
    if ref_sha is None:
        ref_id_file = Path(".ref-identity.json")
        if ref_id_file.is_file():
            ref_sha = json.loads(ref_id_file.read_text(encoding="utf-8")).get("sha256")
        elif Path("ref.fa").is_file():
            ref_sha = _file_sha256(Path("ref.fa"))
    if not ref_sha or idx_meta.get("ref_sha256") != ref_sha:
        return None
    return mmi_path


def verify_prebaked_gtf(prebaked_dir: Path | str | None, gtf_item: dict) -> dict | None:
    """Return verified pre-baked GTF metadata iff URI/version/size and SHA-256 match (#142)."""
    bundle = load_prebaked_bundle_identity(prebaked_dir)
    if bundle is None or not prebaked_dir:
        return None
    gtf_meta = bundle.get("gtf")
    if not isinstance(gtf_meta, dict):
        return None
    baked_gtf = Path(prebaked_dir) / "genes.gtf"
    if not baked_gtf.is_file():
        return None
    expected_uri = gtf_item.get("uri")
    if expected_uri and gtf_meta.get("uri") != expected_uri:
        return None
    expected_ver = gtf_item.get("version")
    if expected_ver and str(gtf_meta.get("version") or "") != str(expected_ver):
        return None
    expected_size = gtf_item.get("size")
    if expected_size is not None and (gtf_meta.get("size") != expected_size or baked_gtf.stat().st_size != expected_size):
        return None
    actual_sha = _file_sha256(baked_gtf)
    if not gtf_meta.get("sha256") or actual_sha != gtf_meta["sha256"]:
        return None
    expected_sha = gtf_item.get("sha256")
    if expected_sha:
        norm_exp = expected_sha if str(expected_sha).startswith("sha256:") else f"sha256:{expected_sha}"
        if actual_sha != norm_exp:
            return None
    return gtf_meta


def verify_prebaked_pbfusion_cache(
    prebaked_dir: Path | str | None,
    *,
    active_gtf_sha256: str | None = None,
) -> Path | None:
    """Return pre-baked ``genes.bin`` iff bound to the active ``genes.gtf`` SHA-256 (#142)."""
    bundle = load_prebaked_bundle_identity(prebaked_dir)
    if bundle is None or not prebaked_dir:
        return None
    cache_meta = bundle.get("pbfusion_cache")
    if not isinstance(cache_meta, dict):
        return None
    fname = cache_meta.get("file") or "genes.bin"
    cache_path = Path(prebaked_dir) / str(fname)
    if not cache_path.is_file():
        return None
    if cache_meta.get("size") is not None and cache_path.stat().st_size != cache_meta["size"]:
        return None
    gtf_sha = active_gtf_sha256
    if gtf_sha is None:
        gtf_id_file = Path(".gtf-identity.json")
        if gtf_id_file.is_file():
            gtf_sha = json.loads(gtf_id_file.read_text(encoding="utf-8")).get("sha256")
        elif Path("genes.gtf").is_file():
            gtf_sha = _file_sha256(Path("genes.gtf"))
    if not gtf_sha or cache_meta.get("gtf_sha256") != gtf_sha:
        return None
    return cache_path


def resolve_active_gtf_sha256(active_gtf_sha256: str | None = None) -> str | None:
    """Resolve the active ``genes.gtf`` SHA-256 from an explicit digest, ``.gtf-identity.json``, or ``genes.gtf``."""
    if active_gtf_sha256:
        return active_gtf_sha256
    gtf_id_file = Path(".gtf-identity.json")
    if gtf_id_file.is_file():
        return json.loads(gtf_id_file.read_text(encoding="utf-8")).get("sha256")
    if Path("genes.gtf").is_file():
        return _file_sha256(Path("genes.gtf"))
    return None


def verify_prebaked_spearfish_index(
    prebaked_dir: Path | str | None,
    *,
    active_gtf_sha256: str | None = None,
) -> Path | None:
    """Return pre-baked ``transcripts.sfi`` iff bound to the active ``genes.gtf`` SHA-256."""
    bundle = load_prebaked_bundle_identity(prebaked_dir)
    if bundle is None or not prebaked_dir:
        return None
    idx_meta = bundle.get("spearfish_index")
    if not isinstance(idx_meta, dict):
        return None
    fname = idx_meta.get("file") or "transcripts.sfi"
    idx_path = Path(prebaked_dir) / str(fname)
    if not idx_path.is_file():
        return None
    if idx_meta.get("size") is not None and idx_path.stat().st_size != idx_meta["size"]:
        return None
    gtf_sha = resolve_active_gtf_sha256(active_gtf_sha256)
    expected_gtf_sha = idx_meta.get("gtf_sha256") or (bundle.get("gtf") or {}).get("sha256")
    if not gtf_sha or expected_gtf_sha != gtf_sha:
        return None
    return idx_path


def verify_prebaked_transcriptome(
    prebaked_dir: Path | str | None,
    *,
    active_gtf_sha256: str | None = None,
) -> Path | None:
    """Return pre-baked ``transcripts.fa`` iff bound to the active ``genes.gtf`` SHA-256."""
    bundle = load_prebaked_bundle_identity(prebaked_dir)
    if bundle is None or not prebaked_dir:
        return None
    tx_meta = bundle.get("transcriptome")
    if not isinstance(tx_meta, dict):
        return None
    tx_path = Path(prebaked_dir) / str(tx_meta.get("file") or "transcripts.fa")
    if not tx_path.is_file():
        return None
    if tx_meta.get("size") is not None and tx_path.stat().st_size != tx_meta["size"]:
        return None
    gtf_sha = resolve_active_gtf_sha256(active_gtf_sha256)
    expected_gtf_sha = tx_meta.get("gtf_sha256") or (bundle.get("gtf") or {}).get("sha256")
    if not gtf_sha or expected_gtf_sha != gtf_sha:
        return None
    return tx_path


def resolve_rna_quant_strategy(
    *,
    quant_mode: str | None = None,
    prebaked_dir: Path | str | None = None,
    active_gtf_sha256: str | None = None,
) -> tuple[str, Path | None, Path | None]:
    """Select RNA quantification mode and verified transcriptome index/FASTA for ``oarfish 0.14``."""
    raw_mode = (quant_mode or os.environ.get("MAGNETAR_RNA_QUANT", "auto")).strip().lower()
    if raw_mode not in ("auto", "oarfish", "oarfish-reads"):
        raise ValueError(f"Unsupported RNA quant mode {raw_mode!r}; expected 'auto', 'oarfish', or 'oarfish-reads'")
    eff_prebaked = prebaked_dir if prebaked_dir is not None else os.environ.get("MAGNETAR_PREBAKED_DIR")
    if raw_mode == "oarfish":
        return "oarfish", None, None
    sf_idx = verify_prebaked_spearfish_index(eff_prebaked, active_gtf_sha256=active_gtf_sha256)
    tx_fa = verify_prebaked_transcriptome(eff_prebaked, active_gtf_sha256=active_gtf_sha256)
    if sf_idx is None and tx_fa is None:
        local_sfi = Path("transcripts.sfi")
        local_tx = Path("transcripts.fa")
        if local_sfi.is_file():
            sf_idx = local_sfi
        if local_tx.is_file():
            tx_fa = local_tx
    if sf_idx is not None or tx_fa is not None:
        return "oarfish-reads", sf_idx, tx_fa
    if raw_mode == "oarfish-reads":
        raise FileNotFoundError(
            "MAGNETAR_RNA_QUANT=oarfish-reads requires a verified prebaked transcripts.sfi/transcripts.fa "
            "matching genes.gtf (or local transcripts.sfi/transcripts.fa)."
        )
    return "oarfish", None, None


def verify_installed_ranking_pins(
    expected_pins: dict[str, str],
    *,
    installed_versions: dict[str, str] | None = None,
) -> dict[str, str]:
    """Compare installed ranking package versions against the selected profile contract (#142)."""
    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as pkg_version

    observed: dict[str, str] = {}
    mismatches: list[str] = []
    for pkg, expected in sorted(expected_pins.items()):
        if installed_versions is not None:
            actual = installed_versions.get(pkg)
        else:
            try:
                actual = pkg_version(pkg)
            except PackageNotFoundError:
                actual = None
        if actual != expected:
            mismatches.append(f"{pkg}: expected {expected!r}, found {actual!r}")
        else:
            observed[pkg] = actual
    if mismatches:
        raise ValueError("Pre-baked ranking package pin mismatch: " + "; ".join(mismatches))
    return observed


def reference(inputs, tiny):
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    if not tiny and prebaked:
        verified_ref = verify_prebaked_reference(prebaked, inputs["ref"])
        if verified_ref is not None:
            os.symlink(Path(prebaked) / "ref.fa", "ref.fa")
            os.symlink(Path(prebaked) / "ref.fa.fai", "ref.fa.fai")
            Path(".ref-identity.json").write_text(
                json.dumps({"source": "prebaked", **verified_ref}, indent=2),
                encoding="utf-8",
            )
            return
    checked_fetch(inputs["ref"], "source.fa")
    transform = "tiny" if tiny else "no_alt_intact"
    if tiny:
        Path("source.fa").rename("ref.fa")
    else:
        run("samtools", "faidx", "source.fa")
        contigs = [line.split()[0] for line in Path("source.fa.fai").read_text().splitlines()]
        has_alt = any(c.endswith("_alt") for c in contigs)
        if not has_alt:
            # Modern no-alt genomes (e.g. NCI GDC GRCh38.d1.vd1 with hs38d1 decoys and viruses)
            # are preserved 100% intact across alignment, calling, phasing, RNA quant, and Vaxrank.
            Path("source.fa").rename("ref.fa")
            Path("source.fa.fai").rename("ref.fa.fai")
            Path(".ref-identity.json").write_text(
                json.dumps(
                    {
                        "source": "fetched",
                        "uri": inputs["ref"].get("uri"),
                        "version": inputs["ref"].get("version"),
                        "size": Path("ref.fa").stat().st_size,
                        "sha256": _file_sha256(Path("ref.fa")),
                        "fai_sha256": _file_sha256(Path("ref.fa.fai")),
                        "contig_transform": transform,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            return
        # Legacy ALT-bearing FASTA (e.g. Dec 20 assembly38): keep exact v7 194-contig subset.
        transform = "v7_194_subset"
        selected = [
            c
            for c in contigs
            if re.fullmatch(r"chr([0-9]+|X|Y|M)(_.*_random)?", c)
            or (c.startswith("chrUn_") and not c.endswith("_decoy"))
        ]
        if len(selected) != 194:
            raise ValueError(f"Unexpected GRCh38 contig count {len(selected)}")
        with open("ref.fa", "wb") as handle:
            run("samtools", "faidx", "source.fa", *selected, stdout=handle)
    run("samtools", "faidx", "ref.fa")
    Path(".ref-identity.json").write_text(
        json.dumps(
            {
                "source": "fetched",
                "uri": inputs["ref"].get("uri"),
                "version": inputs["ref"].get("version"),
                "size": Path("ref.fa").stat().st_size,
                "sha256": _file_sha256(Path("ref.fa")),
                "fai_sha256": _file_sha256(Path("ref.fa.fai")),
                "contig_transform": transform,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def prepare_gtf_input(gtf_item: dict, *, prebaked: bool = False) -> dict:
    """Materialize ``genes.gtf``, using pre-baked cache only on verified URI/version/digest match (#142)."""
    baked_dir = os.environ.get("MAGNETAR_PREBAKED_DIR")
    if prebaked and baked_dir:
        verified = verify_prebaked_gtf(baked_dir, gtf_item)
        if verified is not None:
            os.symlink(Path(baked_dir) / "genes.gtf", "genes.gtf")
            meta = {"source": "prebaked", **verified}
            Path(".gtf-identity.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            return meta
    checked_fetch(gtf_item, "genes.gtf")
    meta = {
        "source": "fetched",
        "uri": gtf_item.get("uri"),
        "version": gtf_item.get("version"),
        "size": Path("genes.gtf").stat().st_size,
        "sha256": _file_sha256(Path("genes.gtf")),
    }
    Path(".gtf-identity.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def annotation():
    ref_contigs = (
        {line.split()[0] for line in Path("ref.fa.fai").read_text().splitlines() if line.strip()}
        if Path("ref.fa.fai").is_file()
        else None
    )
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    ref_sha = _active_identity_digest(Path(".ref-identity.json"), Path("ref.fa"))
    gtf_sha = _active_identity_digest(Path(".gtf-identity.json"), Path("genes.gtf"))
    if prebaked and ref_sha and gtf_sha:
        pb_dir = Path(prebaked)
        pb_meta = pb_dir / "annotation-cache-identity.json"
        pb_junc = pb_dir / "junctions.bed"
        pb_t2g = pb_dir / "transcript_to_gene.tsv"
        pb_coding = pb_dir / "coding.bed"
        if pb_meta.is_file() and pb_junc.is_file() and pb_t2g.is_file():
            with suppress(OSError, json.JSONDecodeError):
                meta = json.loads(pb_meta.read_text(encoding="utf-8"))
                if (
                    meta.get("schema") == "magnetar.annotation_cache.v1"
                    and meta.get("ref_sha256") == ref_sha
                    and meta.get("gtf_sha256") == gtf_sha
                    and meta.get("junctions_sha256") == _file_sha256(pb_junc)
                    and meta.get("transcript_to_gene_sha256") == _file_sha256(pb_t2g)
                ):
                    for dst_name, src_p in (("junctions.bed", pb_junc), ("coding.bed", pb_coding)):
                        if src_p.is_file():
                            dst_p = Path(dst_name)
                            if dst_p.exists() or dst_p.is_symlink():
                                dst_p.unlink()
                            os.symlink(src_p, dst_p)
                    genes_cached: dict[str, tuple[str, str]] = {}
                    with pb_t2g.open("r", encoding="utf-8") as fh:
                        for row in fh:
                            parts = row.rstrip("\r\n").split("\t")
                            if len(parts) >= 3 and parts[0]:
                                genes_cached[parts[0]] = (parts[1], parts[2])
                    if not Path("coding.bed").is_file():
                        build_coding_bed_only("genes.gtf", ref_fai="ref.fa.fai", out_bed="coding.bed")
                    return genes_cached
    exons = defaultdict(list)
    coding = defaultdict(list)
    genes = {}
    with open("genes.gtf") as data:
        for row in data:
            if row.startswith("#"):
                continue
            fields = row.rstrip().split("\t")
            if len(fields) != 9:
                continue
            chrom, _, kind, start, end, _, strand, _, tags = fields
            if ref_contigs is not None and chrom not in ref_contigs:
                raise ValueError(f"Annotation GTF contig {chrom!r} is missing from reference FASTA")
            if kind in ("CDS", "start_codon", "stop_codon"):
                coding[chrom].append((max(0, int(start) - 26), int(end) + 25))
            if kind not in ("exon", "transcript"):
                continue
            attrs = dict(re.findall(r'(\w+) "([^"]*)"', tags))
            transcript = attrs["transcript_id"]
            if kind == "exon":
                exons[(chrom, strand, transcript)].append((int(start) - 1, int(end)))
            else:
                from magnetar.assemble import normalize_ensembl_id

                raw_gid = attrs["gene_id"]
                gid_norm = normalize_ensembl_id(raw_gid)
                if gid_norm == raw_gid and "." in raw_gid and "_PAR_Y" not in raw_gid:
                    gid_norm = raw_gid.split(".")[0]
                genes[transcript] = (gid_norm, attrs.get("gene_name", ""))
    junctions = set()
    for (chrom, strand, _), spans in exons.items():
        spans.sort()
        for (_, left), (right, _) in itertools.pairwise(spans):
            if right > left:
                junctions.add((chrom, left, right, strand))
    with open("junctions.bed", "w") as output:
        for i, (chrom, start, end, strand) in enumerate(sorted(junctions)):
            a, b = max(0, start - 1), end + 1
            print(chrom, a, b, f"j{i}", 0, strand, a, b, 0, 2, "1,1", f"0,{b - a - 1}", sep="\t", file=output)
    with open("coding.bed", "w") as output:
        for chrom in sorted(coding):
            spans = sorted(coding[chrom])
            a, b = spans[0]
            for s, e in spans[1:]:
                if s > b:
                    print(chrom, a, b, sep="\t", file=output)
                    a, b = s, e
                else:
                    b = max(b, e)
            print(chrom, a, b, sep="\t", file=output)
    return genes


def _active_identity_digest(id_file: Path, data_file: Path) -> str | None:
    if id_file.is_file():
        with suppress(OSError, json.JSONDecodeError):
            val = json.loads(id_file.read_text(encoding="utf-8")).get("sha256")
            if val:
                return str(val)
    if data_file.is_file():
        return _file_sha256(data_file)
    return None


def build_coding_bed_only(
    gtf_path: str | Path = "genes.gtf",
    *,
    ref_fai: str | Path = "ref.fa.fai",
    out_bed: str | Path = "coding.bed",
    pad_bp: int = 25,
) -> dict:
    """Build or reuse validated ``coding.bed`` without parsing exons/transcripts/junctions (#163).

    Checks pre-baked ``$MAGNETAR_PREBAKED_DIR/coding.bed`` + ``coding-bed-identity.json``
    against the active reference and GTF SHA-256 digests and padding policy first.
    """
    t0 = time.monotonic()
    gtf_p = Path(gtf_path)
    fai_p = Path(ref_fai)
    bed_p = Path(out_bed)
    ref_sha = _active_identity_digest(Path(".ref-identity.json"), Path("ref.fa"))
    gtf_sha = _active_identity_digest(Path(".gtf-identity.json"), gtf_p)

    # 1. Reuse verified pre-baked coding.bed when ref + GTF + policy digests match exactly.
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    if prebaked and ref_sha and gtf_sha:
        pb_dir = Path(prebaked)
        pb_bed = pb_dir / "coding.bed"
        pb_meta = pb_dir / "coding-bed-identity.json"
        if pb_bed.is_file() and pb_meta.is_file():
            with suppress(OSError, json.JSONDecodeError):
                meta = json.loads(pb_meta.read_text(encoding="utf-8"))
                if (
                    meta.get("schema") == "magnetar.coding_bed.v1"
                    and meta.get("ref_sha256") == ref_sha
                    and meta.get("gtf_sha256") == gtf_sha
                    and int(meta.get("pad_bp", -1)) == pad_bp
                    and meta.get("bed_sha256") == _file_sha256(pb_bed)
                ):
                    if bed_p.exists() or bed_p.is_symlink():
                        bed_p.unlink()
                    os.symlink(pb_bed, bed_p)
                    return {
                        "reused": True,
                        "source": str(pb_bed),
                        "intervals": int(meta.get("intervals", 0)),
                        "elapsed_s": round(time.monotonic() - t0, 4),
                    }

    # 2. Fast CDS-only single pass (skips exon/transcript/junction regex & dict building).
    ref_contigs = (
        {line.split()[0] for line in fai_p.read_text(encoding="utf-8").splitlines() if line.strip()}
        if fai_p.is_file()
        else None
    )
    coding: dict[str, list[tuple[int, int]]] = defaultdict(list)
    with gtf_p.open("r", encoding="utf-8") as data:
        for row in data:
            if not row or row[0] == "#":
                continue
            fields = row.split("\t", 6)
            if len(fields) < 6:
                continue
            chrom, _, kind, start_s, end_s = fields[0], fields[1], fields[2], fields[3], fields[4]
            if ref_contigs is not None and chrom not in ref_contigs:
                raise ValueError(f"Annotation GTF contig {chrom!r} is missing from reference FASTA")
            if kind in ("CDS", "start_codon", "stop_codon"):
                coding[chrom].append((max(0, int(start_s) - 1 - pad_bp), int(end_s) + pad_bp))

    interval_count = 0
    with bed_p.open("w", encoding="utf-8") as output:
        for chrom in sorted(coding):
            spans = sorted(coding[chrom])
            a, b = spans[0]
            for s, e in spans[1:]:
                if s > b:
                    output.write(f"{chrom}\t{a}\t{b}\n")
                    interval_count += 1
                    a, b = s, e
                else:
                    b = max(b, e)
            output.write(f"{chrom}\t{a}\t{b}\n")
            interval_count += 1
    return {
        "reused": False,
        "source": str(gtf_p),
        "intervals": interval_count,
        "elapsed_s": round(time.monotonic() - t0, 4),
    }


def resolve_prebaked_gene_spans_bed(gtf_path: str | Path = "genes.gtf") -> Path | None:
    """Return verified pre-baked ``genes_spans.bed`` when ref/GTF/BED digests match (#163, #220)."""
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    if not prebaked:
        return None
    gtf_p = Path(gtf_path)
    ref_sha = _active_identity_digest(Path(".ref-identity.json"), Path("ref.fa"))
    gtf_sha = _active_identity_digest(Path(".gtf-identity.json"), gtf_p)
    if not ref_sha or not gtf_sha:
        return None
    pb_dir = Path(prebaked)
    pb_meta = pb_dir / "annotation-cache-identity.json"
    pb_gspans = pb_dir / "genes_spans.bed"
    if not (pb_meta.is_file() and pb_gspans.is_file()):
        return None
    with suppress(OSError, json.JSONDecodeError):
        meta = json.loads(pb_meta.read_text(encoding="utf-8"))
        if (
            meta.get("schema") == "magnetar.annotation_cache.v1"
            and meta.get("ref_sha256") == ref_sha
            and meta.get("gtf_sha256") == gtf_sha
            and meta.get("genes_spans_sha256") == _file_sha256(pb_gspans)
        ):
            return pb_gspans
    return None


def ordered_ranges(read_at, size, *, block_size=8 << 20, workers=4):
    """Bound the read-ahead window even if the first range or consumer stalls."""
    if min(size, block_size, workers) < 1:
        raise ValueError("Require a positive length, block size and worker count")
    offsets = iter(range(0, size, block_size))
    pending = deque()

    def submit():
        offset = next(offsets, None)
        if offset is not None:
            length = min(block_size, size - offset)
            pending.append((pool.submit(read_at, offset, length), length))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            for _ in range(workers):
                submit()
            while pending:
                future, length = pending.popleft()
                chunk = future.result()
                if len(chunk) != length:
                    raise ValueError("Truncated or oversized input range")
                yield chunk
                del chunk
                submit()
        finally:
            for future, _ in pending:
                future.cancel()


def pump_reads(item, sink):
    """Finish validation before sending EOF to samtools. Errors invalidate the whole stage."""
    with sink:
        if "local" in item:

            def read_at(offset, length):
                with (BASE / item["local"]).open("rb") as src:
                    src.seek(offset)
                    return src.read(length)

            checksum = hashlib.sha256()
            expected = item["sha256"]
        else:
            import google_crc32c
            from runplz import storage
            from runplz.storage.errors import StorageTransientError

            if not item.get("version") or not item.get("crc32c"):
                raise ValueError("Streaming requires a pinned object generation and CRC32C")
            ref = storage.ref(item["uri"], version=item["version"], kind="file")

            def read_at(offset, length):
                # Nothing has reached the consumer until the whole range returns.
                for attempt in range(3):
                    try:
                        with ref.open("rb", offset=offset, length=length) as src:
                            return src.read(length + 1)
                    except (StorageTransientError, ConnectionError, TimeoutError):
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)

            checksum = google_crc32c.Checksum()
            expected = base64.b64decode(item["crc32c"], validate=True).hex()
        with closing(ordered_ranges(read_at, item["size"])) as chunks:
            for chunk in chunks:
                checksum.update(chunk)
                if sink.write(chunk) != len(chunk):
                    raise OSError("Short write to samtools")
        if checksum.digest().hex() != expected:
            raise ValueError("Read stream checksum mismatch")


def sa_stream_fix_mode(binary: Path) -> str:
    """Return ``'htslib'`` or ``'sam-text'`` for a compiled ``sa_stream_fix`` binary."""
    try:
        out = subprocess.check_output([str(binary), "--print-mode"], text=True, stderr=subprocess.DEVNULL).strip()
        if out in ("htslib", "sam-text"):
            return out
    except (OSError, subprocess.SubprocessError):
        pass
    return "sam-text"


def ensure_sa_stream_fix() -> Path | None:
    """Return path to compiled C99 ``sa_stream_fix`` binary (prebaked or compiled on-the-fly).

    Prefers direct ``htslib`` binary BGZF/BAM I/O mode when ``libhts`` headers/libs are
    present, falling back transparently to pure-C99 SAM-text mode otherwise. Rejects older
    prebaked binaries that do not support ``--print-mode`` / ``--qc-out`` and compiles the
    bundled ``sa_stream_fix.c`` instead.
    """
    existing = shutil.which("sa_stream_fix")
    if existing:
        probe = subprocess.run([existing, "--print-mode"], capture_output=True, text=True, check=False)
        if probe.returncode == 0 and probe.stdout.strip() in ("htslib", "sam-text"):
            return Path(existing)
    src = BASE / "sa_stream_fix.c"
    if not src.is_file():
        return None
    binary = Path("sa_stream_fix").resolve()
    if binary.is_file():
        return binary
    try:
        built, _ = build_native_htslib_binary(
            src,
            binary,
            define_use_htslib=True,
            allow_pure_c_fallback=True,
        )
        return built
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None


def ensure_bam_reset_fastq(*, partitioned: bool = False) -> Path | None:
    """Return path to compiled single-pass C99+htslib ``bam_reset_fastq`` binary if available."""
    # Existing worker images may predate --stride and the total_primary_seen QC field.
    existing = None if partitioned else shutil.which("bam_reset_fastq")
    if existing:
        return Path(existing)
    src = BASE / "bam_reset_fastq.c"
    if not src.is_file():
        return None
    binary = Path("bam_reset_fastq_partitioned" if partitioned else "bam_reset_fastq").resolve()
    if binary.is_file():
        return binary
    try:
        built, _ = build_native_htslib_binary(
            src,
            binary,
            define_use_htslib=True,
            allow_pure_c_fallback=False,
        )
        return built
    except (OSError, RuntimeError, subprocess.SubprocessError):
        return None


def pbrun_minimap2(
    role: str,
    n: int,
    cpus: int,
    *,
    in_bam: Path | None = None,
    in_fq: Path | None = None,
    index_mmi: Path | None = None,
    use_gds: bool | None = None,
    out_name: str | None = None,
    out_format: str = "bam",
    sample_id: str | None = None,
    read_group_id: str | None = None,
) -> list[str]:
    """Build Parabricks 4.8+ GPU minimap2 argv for PacBio HiFi DNA (BAM or CRAM v3.1) or Kinnex RNA."""
    if not in_bam and not in_fq:
        raise ValueError("pbrun_minimap2 requires in_bam or in_fq")
    if out_format not in ("bam", "cram"):
        raise ValueError(f"Unsupported out_format {out_format!r}; expected 'bam' or 'cram'")
    sample = sample_id or ("normal" if role == "normal" else "tumor")
    group = read_group_id or (f"{sample}_rna" if role == "rna" else sample)
    rna = role == "rna"
    preset = "splice:hq" if rna else "map-hifi"
    ext = "bam" if rna else out_format
    target_out = out_name or f"{role}.{ext}"
    enable_gds = bool(use_gds) if use_gds is not None else detect_gds_support(Path.cwd())
    cmd = [
        "pbrun",
        "minimap2",
        "--ref",
        "/work/ref.fa",
        "--preset",
        preset,
        "--eqx",
        "--md",
        "--seeding-chaining-on-gpu",
        "auto",
        "--gpusort",
        "--gpuwrite",
        *(("--gpuwrite-deflate-algo", "1") if ext == "bam" else ()),
        "--num-gpus",
        str(n),
        "--num-threads",
        str(max(4, cpus)),
        "--read-group-sm",
        sample,
        "--read-group-pl",
        "PACBIO",
        "--read-group-id-prefix",
        group,
        "--tmp-dir",
        "/work/pb_tmp",
        "--out-bam",
        f"/work/{target_out}",
    ]
    if enable_gds:
        cmd.append("--use-gds")
    if index_mmi is not None:
        cmd.extend(["--index", f"/work/{index_mmi.name}"])
    if in_fq is not None:
        cmd.extend(["--in-fq", f"/work/{in_fq.name}", "-y"])
    elif in_bam is not None:
        cmd.extend(["--in-bam", f"/work/{in_bam.name}"])
    if rna:
        cmd.append("-uf")
        if Path("junctions.bed").is_file():
            cmd.extend(["--junc-bed", "/work/junctions.bed"])
    validate_parabricks_flags("minimap2", cmd)
    return cmd


def _reset_to_fastq(in_fq: Path, cpus: int, stream=None, *, qc_out: Path | None = None) -> int:
    """Stream or read an aligned/unaligned BAM into unaligned FASTQ with MM/ML comments, counting reads.

    Prefers single-pass ``bam_reset_fastq`` (direct ``htslib`` binary BAM read -> FASTQ +
    inline QC without an intermediate uncompressed BAM pipe), falling back to
    ``samtools reset | samtools fastq`` when unavailable.
    """
    reads = "-" if stream else "input.bam"
    reset_bin = ensure_bam_reset_fastq()
    if reset_bin is not None:
        t_reset = min(16, max(2, cpus // 2))
        if stream is None:
            cmd = [str(reset_bin), "--input", reads, "--output", str(in_fq), "--threads", str(t_reset)]
            if qc_out is not None:
                cmd.extend(["--qc-out", str(qc_out)])
            run(*cmd)
            advise_path_dontneed(in_fq)
            if qc_out is not None and qc_out.is_file():
                qc = parse_inline_qc_json(qc_out)
                if qc.primary_reads <= 0:
                    raise ValueError(f"Empty FASTQ output from bam_reset_fastq: {qc.primary_reads}")
                return qc.primary_reads
            lines = 0
            with in_fq.open("rb", buffering=4 << 20) as src:
                while True:
                    chunk = src.read(4 << 20)
                    if not chunk:
                        break
                    lines += chunk.count(b"\n")
            if lines == 0 or lines % 4 != 0:
                raise ValueError(f"Malformed FASTQ line count from bam_reset_fastq: {lines}")
            return lines // 4
        cmd = [str(reset_bin), "--input", "-", "--output", str(in_fq), "--threads", str(t_reset)]
        if qc_out is not None:
            cmd.extend(["--qc-out", str(qc_out)])
        with (
            ThreadPoolExecutor(max_workers=1) as writer,
            subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=4 << 20) as proc,
        ):
            assert proc.stdin is not None
            feeding = writer.submit(pump_reads, stream, proc.stdin)
            feeding.result()
            if proc.wait():
                raise RuntimeError("Single-pass bam_reset_fastq streaming failed")
        advise_path_dontneed(in_fq)
        if qc_out is not None and qc_out.is_file():
            qc = parse_inline_qc_json(qc_out)
            if qc.primary_reads <= 0:
                raise ValueError(f"Empty FASTQ output from bam_reset_fastq: {qc.primary_reads}")
            return qc.primary_reads
        lines = 0
        with in_fq.open("rb", buffering=4 << 20) as src:
            while True:
                chunk = src.read(4 << 20)
                if not chunk:
                    break
                lines += chunk.count(b"\n")
        if lines == 0 or lines % 4 != 0:
            raise ValueError(f"Malformed FASTQ line count from bam_reset_fastq: {lines}")
        return lines // 4

    reset_threads = min(16, max(4, cpus // 3))
    fastq_threads = min(16, max(4, cpus // 3))
    lines = 0
    with (
        ThreadPoolExecutor(max_workers=1) as writer,
        subprocess.Popen(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f"samtools reset -@ {reset_threads} -O bam,level=0 --no-PG {reads} | samtools fastq -@ {fastq_threads} -T MM,ML,Mm,Ml -",
            ],
            stdin=subprocess.PIPE if stream else None,
            stdout=subprocess.PIPE,
            bufsize=4 << 20,
        ) as source,
        in_fq.open("wb", buffering=4 << 20) as dst,
    ):
        assert source.stdout is not None
        feeding = writer.submit(pump_reads, stream, source.stdin) if stream else None
        read_chunk = source.stdout.read
        while True:
            chunk = read_chunk(4 << 20)
            if not chunk:
                break
            lines += chunk.count(b"\n")
            dst.write(chunk)
        if feeding:
            feeding.result()
        if source.wait():
            raise RuntimeError("Read reset or FASTQ conversion failed")
    advise_path_dontneed(in_fq)
    if lines == 0 or lines % 4 != 0:
        raise ValueError(f"Malformed FASTQ line count from samtools reset/fastq: {lines}")
    return lines // 4


def iter_reset_fastq_chunks(
    cpus: int,
    stream=None,
    *,
    reads_per_chunk: int = 250_000,
    qc_out: Path | None = None,
    dest_dir: Path = Path("."),
    cancel_event: threading.Event | None = None,
    block_bytes: int = 4 << 20,
):
    """Stream FASTQ chunks directly to disk in bounded ``block_bytes`` blocks (#160).

    Never buffers an entire chunk in RAM (O(4 MiB) memory vs 31.5 GB bytearray) and yields
    each closed chunk path immediately so GPU alignment on chunk ``k`` overlaps CPU reset
    of chunk ``k+1``. Honors ``cancel_event`` for prompt teardown and partial cleanup.
    """
    if reads_per_chunk < 1:
        raise ValueError("reads_per_chunk must be >= 1")
    reads = "-" if stream else "input.bam"
    reset_bin = ensure_bam_reset_fastq()
    if reset_bin is not None:
        argv = [str(reset_bin), "--input", reads, "--output", "-", "--threads", str(min(12, max(2, cpus // 3)))]
        if qc_out is not None:
            argv.extend(["--qc-out", str(qc_out)])
    else:
        t_r = min(12, max(2, cpus // 4))
        argv = [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f"samtools reset -@ {t_r} -O bam,level=0 --no-PG {reads} | samtools fastq -@ {t_r} -T MM,ML,Mm,Ml -",
        ]
    chunk_idx = 0
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    current_path: Path | None = None
    current_fh = None
    in_chunk = 0

    def _open_chunk(idx: int):
        p = dest / f"gpu_chunk_{idx:03d}.fq"
        return p, p.open("wb", buffering=min(block_bytes, 4 << 20))

    with (
        ThreadPoolExecutor(max_workers=1) as writer,
        subprocess.Popen(argv, stdin=subprocess.PIPE if stream else None, stdout=subprocess.PIPE, bufsize=block_bytes) as source,
    ):
        assert source.stdout is not None
        feeding = writer.submit(pump_reads, stream, source.stdin) if stream else None
        pending = bytearray()
        lines_buf: list[bytes] = []
        write_buf = bytearray()
        aborted = False
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    aborted = True
                    break
                raw = source.stdout.read(block_bytes)
                if not raw:
                    break
                pending.extend(raw)
                last_nl = pending.rfind(b"\n")
                if last_nl < 0:
                    continue
                complete = bytes(pending[: last_nl + 1])
                del pending[: last_nl + 1]
                lines_buf.extend(complete.splitlines(keepends=True))
                full_recs = len(lines_buf) // 4
                if full_recs == 0:
                    continue
                take = full_recs * 4
                for idx in range(0, take, 4):
                    name = lines_buf[idx]
                    qual = lines_buf[idx + 3]
                    if not name.startswith(b"@") or not qual:
                        raise ValueError("Partial FASTQ record while chunking")
                    if current_fh is None:
                        current_path, current_fh = _open_chunk(chunk_idx)
                    write_buf.extend(name)
                    write_buf.extend(lines_buf[idx + 1])
                    write_buf.extend(lines_buf[idx + 2])
                    write_buf.extend(qual)
                    in_chunk += 1
                    if len(write_buf) >= block_bytes:
                        current_fh.write(write_buf)
                        write_buf.clear()
                    if in_chunk >= reads_per_chunk:
                        if write_buf:
                            current_fh.write(write_buf)
                            write_buf.clear()
                        current_fh.close()
                        current_fh = None
                        assert current_path is not None
                        advise_path_dontneed(current_path)
                        closed_p = current_path
                        current_path = None
                        yield chunk_idx, closed_p, in_chunk
                        in_chunk = 0
                        chunk_idx += 1
                        if cancel_event is not None and cancel_event.is_set():
                            aborted = True
                            break
                del lines_buf[:take]
                if aborted:
                    break

            if not aborted:
                if pending:
                    lines_buf.append(bytes(pending))
                if len(lines_buf) % 4 != 0:
                    raise ValueError("Partial FASTQ record while chunking")
                for idx in range(0, len(lines_buf), 4):
                    name = lines_buf[idx]
                    qual = lines_buf[idx + 3]
                    if not name.startswith(b"@") or not qual:
                        raise ValueError("Partial FASTQ record while chunking")
                    if current_fh is None:
                        current_path, current_fh = _open_chunk(chunk_idx)
                    write_buf.extend(name)
                    write_buf.extend(lines_buf[idx + 1])
                    write_buf.extend(lines_buf[idx + 2])
                    write_buf.extend(qual)
                    in_chunk += 1
                    if len(write_buf) >= block_bytes:
                        current_fh.write(write_buf)
                        write_buf.clear()
                    if in_chunk >= reads_per_chunk:
                        if write_buf:
                            current_fh.write(write_buf)
                            write_buf.clear()
                        current_fh.close()
                        current_fh = None
                        assert current_path is not None
                        advise_path_dontneed(current_path)
                        closed_p = current_path
                        current_path = None
                        yield chunk_idx, closed_p, in_chunk
                        in_chunk = 0
                        chunk_idx += 1
                if in_chunk > 0 and current_fh is not None and current_path is not None:
                    if write_buf:
                        current_fh.write(write_buf)
                        write_buf.clear()
                    current_fh.close()
                    current_fh = None
                    advise_path_dontneed(current_path)
                    closed_p = current_path
                    current_path = None
                    yield chunk_idx, closed_p, in_chunk
        except BaseException:
            aborted = True
            raise
        finally:
            if current_fh is not None:
                with suppress(OSError):
                    current_fh.close()
            if aborted:
                if current_path is not None:
                    current_path.unlink(missing_ok=True)
                with suppress(OSError):
                    source.terminate()
                with suppress(OSError):
                    source.stdout.close()
                with suppress(OSError, subprocess.TimeoutExpired):
                    source.wait(timeout=10)
        if not aborted:
            if feeding:
                feeding.result()
            if source.wait():
                raise RuntimeError("Chunked BAM reset or FASTQ conversion failed")


def _rmtree_with_sudo_fallback(path: Path) -> None:
    """Remove scratch directory, falling back to ``sudo rm -rf`` for root-owned Docker outputs."""
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except PermissionError:
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["sudo", "rm", "-rf", str(path)], check=False)
    except OSError:
        with suppress(OSError):
            shutil.rmtree(path, ignore_errors=True)


def align_gpu_chunked(
    role,
    out,
    cpus,
    devices,
    tiny,
    stream=None,
    *,
    num_chunks: int = 4,
    use_gds: bool | None = None,
    out_format: str = "bam",
    emit_chr_shards=None,
    index_mmi: Path | None = None,
    docker_base: list[str] | None = None,
    chunk_consumer=None,
    reads_per_chunk: int | None = None,
    sample_id: str | None = None,
    read_group_id: str | None = None,
) -> tuple[Path, Path, int]:
    """True streaming double-buffered CPU-reset || GPU-pbrun-minimap2 alignment (#160).

    Streams closed FASTQ chunks from ``iter_reset_fastq_chunks`` into a bounded one-ahead
    ``queue.Queue(maxsize=1)`` so GPU alignment begins immediately when chunk 0 closes
    (never materializing all chunks first), bounds disk footprint to <= 2 chunks, cleans
    consumed FASTQs immediately, and propagates errors in both directions.
    """
    rna = role == "rna"
    ext = "bam" if rna else out_format
    idx_ext = "bai" if ext == "bam" else "crai"
    est_total_reads = 1000 if tiny else (17_000_000 if rna else 4_500_000)
    rpc = reads_per_chunk if reads_per_chunk is not None else max(1, est_total_reads // max(1, num_chunks))
    reset_qc = None if tiny else (out / f"{role}.reset-qc.json")

    def _default_consume(idx: int, fq_path: Path) -> Path:
        part_bam = Path(f"{role}_gpu_part{idx:03d}.bam")
        pb_tmp = Path(f"pb_tmp_{idx:03d}")
        pb_tmp.mkdir(exist_ok=True)
        cmd = pbrun_minimap2(
            role,
            devices,
            cpus,
            in_fq=fq_path,
            index_mmi=index_mmi,
            use_gds=use_gds,
            out_name=part_bam.name,
            out_format="bam",
            sample_id=sample_id,
            read_group_id=read_group_id,
        )
        for j, tok in enumerate(cmd):
            if tok == "/work/pb_tmp":
                cmd[j] = f"/work/{pb_tmp.name}"
        if idx == 0:
            (out / f"{role}.minimap2.argv.json").write_text(json.dumps(cmd))
        try:
            assert docker_base is not None
            run_caller(docker_base + cmd, out, memory_log_name=f"align-gpu-part{idx:03d}-memory.jsonl")
        finally:
            _rmtree_with_sudo_fallback(pb_tmp)
        if not Path(str(part_bam) + ".bai").is_file():
            run("samtools", "index", "-@", min(cpus, 16), part_bam)
        return part_bam

    consume_fn = chunk_consumer or _default_consume
    ready_q: queue.Queue[tuple[int, Path, int] | None] = queue.Queue(maxsize=1)
    # Semaphore(2) caps total on-disk chunks to <= 2 (1 active in GPU + 1 staged ahead).
    disk_slots = threading.Semaphore(2)
    cancel_event = threading.Event()
    producer_errors: list[BaseException] = []
    live_on_disk = [0]
    peak_on_disk = [0]
    disk_lock = threading.Lock()
    t_wall0 = time.monotonic()
    first_gpu_start_s: float | None = None
    reset_finished_s: float | None = None

    def _producer() -> None:
        nonlocal reset_finished_s
        try:
            for c_idx, fq_p, c_reads in iter_reset_fastq_chunks(
                cpus,
                stream=stream,
                reads_per_chunk=rpc,
                qc_out=reset_qc,
                cancel_event=cancel_event,
            ):
                acquired = False
                while not cancel_event.is_set():
                    if disk_slots.acquire(timeout=0.05):
                        acquired = True
                        break
                if not acquired or cancel_event.is_set():
                    fq_p.unlink(missing_ok=True)
                    if acquired:
                        disk_slots.release()
                    break
                with disk_lock:
                    live_on_disk[0] += 1
                    peak_on_disk[0] = max(peak_on_disk[0], live_on_disk[0])
                placed = False
                while not cancel_event.is_set():
                    try:
                        ready_q.put((c_idx, fq_p, c_reads), timeout=0.05)
                        placed = True
                        break
                    except queue.Full:
                        continue
                if not placed:
                    fq_p.unlink(missing_ok=True)
                    with disk_lock:
                        live_on_disk[0] = max(0, live_on_disk[0] - 1)
                    disk_slots.release()
                    break
            reset_finished_s = round(time.monotonic() - t_wall0, 6)
        except BaseException as exc:  # noqa: BLE001
            producer_errors.append(exc)
            cancel_event.set()
        finally:
            while True:
                try:
                    ready_q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    if cancel_event.is_set():
                        with suppress(queue.Empty):
                            leftover = ready_q.get_nowait()
                            if leftover is not None:
                                leftover[1].unlink(missing_ok=True)
                                with disk_lock:
                                    live_on_disk[0] = max(0, live_on_disk[0] - 1)
                                disk_slots.release()

    prod_thread = threading.Thread(target=_producer, daemon=True)
    prod_thread.start()

    part_bams: list[Path] = []
    total_reads = 0
    consumer_s = 0.0
    try:
        while True:
            item = ready_q.get()
            if item is None:
                break
            c_idx, fq_p, c_reads = item
            try:
                if first_gpu_start_s is None:
                    first_gpu_start_s = round(time.monotonic() - t_wall0, 6)
                t_c0 = time.monotonic()
                part_bams.append(consume_fn(c_idx, fq_p))
                consumer_s += time.monotonic() - t_c0
                total_reads += c_reads
            finally:
                fq_p.unlink(missing_ok=True)
                with disk_lock:
                    live_on_disk[0] = max(0, live_on_disk[0] - 1)
                disk_slots.release()
    except BaseException:
        cancel_event.set()
        while True:
            try:
                leftover = ready_q.get_nowait()
            except queue.Empty:
                break
            if leftover is None:
                break
            leftover[1].unlink(missing_ok=True)
            with disk_lock:
                live_on_disk[0] = max(0, live_on_disk[0] - 1)
            disk_slots.release()
        prod_thread.join(timeout=15.0)
        for p in part_bams:
            p.unlink(missing_ok=True)
            Path(str(p) + ".bai").unlink(missing_ok=True)
        raise
    else:
        prod_thread.join(timeout=15.0)

    if producer_errors:
        for p in part_bams:
            p.unlink(missing_ok=True)
            Path(str(p) + ".bai").unlink(missing_ok=True)
        raise producer_errors[0]
    if not part_bams or total_reads <= 0:
        raise ValueError(f"No reads produced during chunked GPU reset for {role}")
    if not stream:
        Path("input.bam").unlink(missing_ok=True)

    wall_s = round(time.monotonic() - t_wall0, 6)
    overlap_stats = {
        "chunks_processed": len(part_bams),
        "total_reads": total_reads,
        "first_gpu_start_s": first_gpu_start_s,
        "reset_finished_s": reset_finished_s,
        "total_consumer_s": round(consumer_s, 6),
        "wall_s": wall_s,
        "peak_staged_chunks": peak_on_disk[0],
        "overlapped_before_reset_done": bool(
            first_gpu_start_s is not None and reset_finished_s is not None and first_gpu_start_s < reset_finished_s
        ),
    }
    (out / f"{role}.overlap-stats.json").write_text(json.dumps(overlap_stats, indent=2) + "\n")

    local_out = Path(f"{role}.{ext}")
    local_idx = Path(f"{role}.{ext}.{idx_ext}")
    if len(part_bams) == 1 and ext == "bam":
        part_bams[0].rename(local_out)
        if Path(str(part_bams[0]) + ".bai").is_file():
            Path(str(part_bams[0]) + ".bai").rename(local_idx)
    else:
        merge_cmd = ["samtools", "merge", "--write-index", "-@", min(cpus, 32)]
        if ext == "cram":
            merge_cmd.extend(["-O", "cram,version=3.1", "--reference", "ref.fa"])
        else:
            merge_cmd.extend(["-l", "1"])
        merge_cmd.extend(["-o", f"{local_out}##idx##{local_idx}", *[str(p) for p in part_bams]])
        run(*merge_cmd)
        for p in part_bams:
            p.unlink(missing_ok=True)
            Path(str(p) + ".bai").unlink(missing_ok=True)
    if not local_idx.is_file():
        run("samtools", "index", "-@", min(cpus, 32), local_out)
    return local_out, local_idx, total_reads


def _count_primary_reads_one(
    p: str | Path,
    *,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
    scanner_bin: Path | None = None,
) -> tuple[int, int, dict[str, int]]:
    """Count primary reads on one BAM/CRAM using C99+htslib ``align_profile_scan`` when available."""
    if scanner_bin is not None:
        from magnetar.align_scanner import count_primary_reads_with_scanner

        native = count_primary_reads_with_scanner(
            p,
            reference_fasta=reference_fasta,
            threads=threads,
            scanner_bin=scanner_bin,
        )
        if native is not None:
            return (
                int(native["total_primary"]),
                int(native["unmapped_primary"]),
                {str(k): int(v) for k, v in (native.get("mapped_by_contig") or {}).items()},
            )

    total_primary = 0
    unmapped_primary = 0
    mapped_by_contig: dict[str, int] = defaultdict(int)
    cmd = ["samtools", "view", "-@", str(max(1, threads)), "-F", "0x900"]
    if reference_fasta and str(p).endswith(".cram"):
        cmd.extend(["-T", str(reference_fasta)])
    cmd.append(str(p))
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            fields = line.split("\t", 4)
            if len(fields) < 3:
                continue
            flag = int(fields[1])
            rname = fields[2]
            total_primary += 1
            if (flag & 0x4) or rname == "*":
                unmapped_primary += 1
            else:
                mapped_by_contig[rname] += 1
        if proc.wait() != 0:
            raise RuntimeError(f"samtools view failed counting primary reads on {p}")
    return total_primary, unmapped_primary, dict(mapped_by_contig)


def _count_primary_reads_by_contig(
    align_paths: Sequence[str | Path],
    *,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> tuple[int, int, dict[str, int]]:
    """Count primary reads (``-F 0x900``) in parallel via C99+htslib scanner (fallback: samtools) (#132)."""
    from magnetar.align_scanner import ensure_align_profile_scan

    scanner_bin = ensure_align_profile_scan()
    per_file_threads = max(2, min(8, threads // max(1, min(len(align_paths), 8))))
    if len(align_paths) > 1:
        parts = parallel(
            *[
                lambda path=p: _count_primary_reads_one(
                    path,
                    reference_fasta=reference_fasta,
                    threads=per_file_threads,
                    scanner_bin=scanner_bin,
                )
                for p in align_paths
            ]
        )
    elif len(align_paths) == 1:
        parts = [
            _count_primary_reads_one(
                align_paths[0],
                reference_fasta=reference_fasta,
                threads=max(1, threads),
                scanner_bin=scanner_bin,
            )
        ]
    else:
        parts = []

    total_primary = 0
    unmapped_primary = 0
    mapped_by_contig: dict[str, int] = defaultdict(int)
    for tot, unm, by_c in parts:
        total_primary += tot
        unmapped_primary += unm
        for chrom, n in by_c.items():
            mapped_by_contig[chrom] += n
    return total_primary, unmapped_primary, dict(mapped_by_contig)


def reconcile_chr_shard_alignments(
    source_aligns: Sequence[str | Path],
    shard_outputs: dict[str, Path],
    emit_chr_shards: list[tuple[str, list[tuple[str, int, int]]]],
    *,
    expected_input_primary: int,
    ext: str = "bam",
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> dict:
    """Reconcile primary counts across disjoint chromosome shards and explicitly account for excluded reads (#132).

    Verifies disjoint chromosome ownership, per-shard quickcheck + index existence, exact per-shard
    primary-read parity against source contigs (never using idxstats segment totals which double-count
    split supplementary records), and explicit accounting for unmapped and non-sharded contigs
    (e.g. chrM, decoys, viral, unplaced contigs).
    """
    from magnetar.align_scanner import count_primary_reads_with_scanner, ensure_align_profile_scan

    assigned_owner: dict[str, str] = {}
    shard_chroms: dict[str, list[str]] = {}
    for sid, regions in emit_chr_shards:
        chroms_here: list[str] = []
        for r in regions:
            c = str(r[0])
            if c in assigned_owner and assigned_owner[c] != sid:
                raise ValueError(
                    f"Overlapping chromosome shard ownership: contig {c!r} assigned to both {assigned_owner[c]!r} and {sid!r}"
                )
            assigned_owner[c] = sid
            if c not in chroms_here:
                chroms_here.append(c)
        shard_chroms[sid] = chroms_here

    idx_ext = "bai" if ext == "bam" else "crai"
    scanner_bin = ensure_align_profile_scan()
    src_total, src_unmapped, src_by_contig = _count_primary_reads_by_contig(
        source_aligns,
        reference_fasta=reference_fasta,
        threads=threads,
    )
    if src_total != expected_input_primary:
        raise ValueError(
            f"Alignment lost primary reads before shard reconciliation: input={expected_input_primary} aligned={src_total}"
        )

    expected_shard_counts: dict[str, int] = {}
    actual_shard_counts: dict[str, int] = {}
    mismatches: list[str] = []
    shard_items = list(shard_chroms.items())
    per_shard_threads = max(2, min(16, threads // max(1, len(shard_items))))

    def _verify_one_shard(sid: str, chroms_here: list[str]) -> tuple[str, int, int, list[str]]:
        saln = shard_outputs.get(sid)
        if saln is None or not saln.is_file():
            raise FileNotFoundError(f"Missing emitted shard alignment for {sid}: {saln}")
        sidx = Path(f"{saln}.{idx_ext}")
        if not sidx.is_file():
            raise FileNotFoundError(f"Missing companion index for shard {sid}: {sidx}")
        run("samtools", "quickcheck", "-v", saln)
        actual_n: int | None = None
        if scanner_bin is not None:
            native = count_primary_reads_with_scanner(
                saln,
                reference_fasta=reference_fasta if ext == "cram" else None,
                threads=per_shard_threads,
                scanner_bin=scanner_bin,
            )
            if native is not None:
                actual_n = int(native["total_primary"])
        if actual_n is None:
            cnt_cmd = ["samtools", "view", "-@", str(per_shard_threads), "-c", "-F", "0x900"]
            if ext == "cram" and reference_fasta:
                cnt_cmd.extend(["-T", str(reference_fasta)])
            cnt_cmd.append(str(saln))
            actual_n = int(subprocess.check_output(cnt_cmd, text=True).strip())
        exp_n = sum(src_by_contig.get(c, 0) for c in chroms_here)
        return sid, exp_n, actual_n, chroms_here

    verified = (
        parallel(*[lambda s=sid, ch=chroms_here: _verify_one_shard(s, ch) for sid, chroms_here in shard_items])
        if len(shard_items) > 1
        else [_verify_one_shard(sid, ch) for sid, ch in shard_items]
    )
    for sid, exp_n, actual_n, chroms_here in verified:
        expected_shard_counts[sid] = exp_n
        actual_shard_counts[sid] = actual_n
        if actual_n != exp_n:
            mismatches.append(f"{sid}: expected={exp_n} actual={actual_n} chroms={chroms_here}")

    excluded_by_contig = {c: n for c, n in sorted(src_by_contig.items()) if c not in assigned_owner and n > 0}
    excluded_noncanonical_total = sum(excluded_by_contig.values())
    sharded_total = sum(actual_shard_counts.values())

    if mismatches:
        raise ValueError("Whole-chromosome shard reconciliation mismatch: " + "; ".join(mismatches))
    if sharded_total + excluded_noncanonical_total + src_unmapped != src_total:
        raise ValueError(
            f"Primary read conservation failed: sharded={sharded_total} + excluded_noncanonical={excluded_noncanonical_total} "
            f"+ unmapped={src_unmapped} != source_primary={src_total}"
        )
    if sharded_total == 0 and sum(expected_shard_counts.values()) == 0 and src_total == 0:
        raise ValueError("Empty chromosome-sharded alignment output")

    return {
        "schema": "magnetar.chr_shard_reconciliation.v1",
        "scope": "primary_nuclear_chromosomes_assigned_to_shards",
        "reconciled": True,
        "input_primary_total": src_total,
        "sharded_primary_total": sharded_total,
        "excluded_unmapped_primary": src_unmapped,
        "excluded_noncanonical_primary": excluded_noncanonical_total,
        "excluded_noncanonical_by_contig": excluded_by_contig,
        "shard_primary_counts": actual_shard_counts,
        "expected_shard_primary_counts": expected_shard_counts,
        "shard_chroms": shard_chroms,
    }


def _emit_whole_sample_global_stats(
    align_path: Path,
    out: Path,
    role: str,
    *,
    sample_id: str | None = None,
    reference_fasta: str | Path | None = None,
    threads: int = 4,
) -> None:
    """Compute true whole-sample GlobalAlignmentStats before sharding/release (#156)."""
    from magnetar.read_router import compute_global_alignment_stats, save_global_stats

    gstats = compute_global_alignment_stats(
        align_path,
        sample_id=sample_id or role,
        reference_fasta=reference_fasta,
        scope="whole_sample",
        threads=threads,
    )
    save_global_stats(gstats, out / f"{role}.global-stats.json")


def align_gpu(
    role,
    out,
    cpus,
    devices,
    tiny,
    stream=None,
    *,
    emit_chr_shards=None,
    use_gds: bool | None = None,
    out_format: str = "bam",
    gpu_align_chunks: int = 1,
    patient: dict[str, Any] | None = None,
):
    """Run Parabricks 4.8+ GPU minimap2 (--seeding-chaining-on-gpu auto --eqx --md --gpusort --gpuwrite)."""
    pctx = resolve_patient_context({"patient": patient} if patient else None)
    sample_id = pctx["normal_sample_id"] if role == "normal" else pctx["tumor_sample_id"]
    group_id = pctx["rna_sample_id"] if role == "rna" else sample_id
    rna = role == "rna"
    ext = "bam" if rna else out_format
    idx_ext = "bai" if ext == "bam" else "crai"
    preset = "splice:hq" if rna else "map-hifi"
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    baked_mmi = verify_prebaked_mmi(prebaked, preset) if (prebaked and not tiny) else None
    index_mmi: Path | None = None
    if baked_mmi is not None:
        mmi_link = Path(f"ref.{preset.replace(':', '-')}.mmi")
        if not mmi_link.exists():
            os.symlink(baked_mmi, mmi_link)
        index_mmi = mmi_link
    docker = [
        "sudo",
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        "-v",
        f"{Path.cwd()}:/work",
    ]
    if prebaked and Path(prebaked).is_dir():
        docker.extend(["-v", f"{prebaked}:{prebaked}:ro"])
    docker.extend(["-w", "/work", PARABRICKS_IMAGE + "@" + PARABRICKS_IMAGE_DIGEST])

    chunks = max(
        1,
        int(gpu_align_chunks)
        if gpu_align_chunks and gpu_align_chunks > 1
        else int(os.environ.get("MAGNETAR_GPU_ALIGN_CHUNKS", "1") or "1"),
    )
    local_ext = "bam" if emit_chr_shards else ext
    if chunks > 1:
        local_aln, local_idx, count = align_gpu_chunked(
            role,
            out,
            cpus,
            devices,
            tiny,
            stream=stream,
            num_chunks=chunks,
            use_gds=use_gds,
            out_format=local_ext,
            emit_chr_shards=emit_chr_shards,
            index_mmi=index_mmi,
            docker_base=docker,
            sample_id=sample_id,
            read_group_id=group_id,
        )
    else:
        in_fq = Path("input.fq")
        reset_qc = None if tiny else (out / f"{role}.reset-qc.json")
        count = _reset_to_fastq(in_fq, cpus, stream=stream, qc_out=reset_qc)
        if not stream:
            Path("input.bam").unlink(missing_ok=True)
        pb_tmp = Path("pb_tmp")
        pb_tmp.mkdir(exist_ok=True)
        cmd = pbrun_minimap2(
            role,
            devices,
            cpus,
            in_fq=in_fq,
            index_mmi=index_mmi,
            use_gds=use_gds,
            out_format=local_ext,
            sample_id=sample_id,
            read_group_id=group_id,
        )
        (out / f"{role}.minimap2.argv.json").write_text(json.dumps(cmd))
        try:
            run_caller(docker + cmd, out)
        finally:
            in_fq.unlink(missing_ok=True)
            _rmtree_with_sudo_fallback(pb_tmp)
        local_aln = Path(f"{role}.{local_ext}")
        local_idx = Path(f"{role}.{local_ext}.{'bai' if local_ext == 'bam' else 'crai'}")
        if not local_idx.is_file():
            run("samtools", "index", "-@", min(cpus, 32), local_aln)
    if emit_chr_shards:
        qc_calls = [lambda: run("samtools", "quickcheck", "-v", local_aln)]
        if not tiny:
            def _idxstats():
                with (out / f"{role}.idxstats.tsv").open("w") as handle:
                    run("samtools", "idxstats", local_aln, stdout=handle)
            qc_calls.append(_idxstats)
        parallel(*qc_calls)
        t_shard = max(2, min(32, cpus // max(1, len(emit_chr_shards))))
        t_split0 = time.monotonic()

        def _split_one(sid, regions):
            bed = Path(f"shard_{sid}.bed")
            bed.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in regions))
            saln = out / f"{role}_{sid}.{ext}"
            sidx = out / f"{role}_{sid}.{ext}.{idx_ext}"
            view_fmt = ["-O", "cram,version=3.1", "-T", "ref.fa"] if ext == "cram" else ["-b", "-1"]
            # Use indexed multi-region iteration (-M -L) so each shard seeks via .bai instead of
            # scanning the full alignment 6x (#161).
            run(
                "samtools", "view", *view_fmt, "--write-index",
                "-@", t_shard, "-M", "-L", bed,
                "-o", f"{saln}##idx##{sidx}",
                local_aln,
            )
            if not sidx.is_file():
                run("samtools", "index", "-@", t_shard, saln)
            return sid, saln

        shard_paths = dict(parallel(*[lambda s=sid, r=regs: _split_one(s, r) for sid, regs in emit_chr_shards]))
        split_elapsed_s = round(time.monotonic() - t_split0, 3)
        reconcil = reconcile_chr_shard_alignments(
            [local_aln],
            shard_paths,
            emit_chr_shards,
            expected_input_primary=count,
            ext=ext,
            reference_fasta="ref.fa",
            threads=min(cpus, 16),
        )
        reconcil["split_elapsed_s"] = split_elapsed_s
        reconcil["indexed_multi_region"] = True
        if not tiny:
            _emit_whole_sample_global_stats(
                local_aln,
                out,
                role,
                sample_id=f"{pctx['patient_id']}_{role}",
                reference_fasta="ref.fa",
                threads=min(cpus, 16),
            )
        (out / f"{role}.shard-counts.json").write_text(json.dumps(reconcil, indent=2) + "\n")
        local_aln.unlink(missing_ok=True)
        local_idx.unlink(missing_ok=True)
        return int(reconcil["input_primary_total"])
    final_aln = out / f"{role}.{ext}"
    final_idx = out / f"{role}.{ext}.{idx_ext}"
    shutil.move(local_aln, final_aln)
    shutil.move(local_idx, final_idx)
    cnt_cmd = ["samtools", "view", "-@", str(min(cpus, 24)), "-c", "-F", "0x900"]
    if ext == "cram":
        cnt_cmd.extend(["-T", "ref.fa"])
    cnt_cmd.append(str(final_aln))
    qc_calls = [
        lambda: run("samtools", "quickcheck", "-v", final_aln),
        lambda: int(subprocess.check_output(cnt_cmd)),
    ]
    if not tiny:
        def _cramino():
            with (out / f"{role}.qc.txt").open("w") as handle:
                cram_args = ["cramino", "-t", min(24, max(4, cpus // 4))]
                if ext == "cram":
                    cram_args.extend(["--reference", "ref.fa"])
                cram_args.append(final_aln)
                run(*cram_args, stdout=handle)
        qc_calls.append(_cramino)
        if ext == "bam":
            def _idxstats():
                with (out / f"{role}.idxstats.tsv").open("w") as handle:
                    run("samtools", "idxstats", final_aln, stdout=handle)
            qc_calls.append(_idxstats)
    results = parallel(*qc_calls)
    primary = results[1]
    if primary != count:
        raise ValueError(f"GPU alignment lost primary reads: input={count} aligned={primary}")
    return primary


def _put_cancelable(q: queue.Queue, item: bytes, cancel_event: threading.Event | None) -> None:
    """Enqueue a FASTQ batch without deadlocking if any downstream consumer failed (#149)."""
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Alignment partition consumer failed; aborting FASTQ producer")
        try:
            q.put(item, timeout=0.1)
            return
        except queue.Full:
            continue


def demux_fastq_stream(
    stdout,
    queues: list[queue.Queue],
    *,
    batch_records: int = 500,
    chunk_bytes: int = 4 << 20,
    cancel_event: threading.Event | None = None,
    read_stride: int = 1,
    read_offset: int = 0,
    counts: dict[str, int] | None = None,
    quant_reads: BinaryIO | None = None,
    quant_limit_bytes: int = 128 << 30,
) -> int:
    """Block-buffered round-robin FASTQ demultiplexer feeding parallel minimap2 workers.

    Scans 4-line FASTQ boundaries directly over contiguous byte buffers (avoiding
    per-line ``splitlines()`` list allocations on 18-68M-line PacBio FASTQ streams)
    and slices whole multi-record batches straight into each partition queue.
    When ``read_stride > 1``, emits only records whose 0-based primary index satisfies
    ``index % read_stride == read_offset`` (exact deterministic fallback matching C99
    ``bam_reset_fastq --stride N --offset K``). Aborts immediately if ``cancel_event``
    is set by a failing consumer (#149). An optional scratch stream captures
    complete primary RNA reads without alignment-only FASTQ header comments.
    """
    stride = int(read_stride)
    offset = int(read_offset)
    if not 1 <= stride <= 4 or offset < 0 or offset >= stride:
        raise ValueError(f"Invalid read partition stride={stride} offset={offset}")
    if quant_reads is not None and stride != 1:
        raise ValueError("Global RNA quantification requires the complete input")

    pieces = len(queues)
    count = 0
    seen_records = 0
    part_idx = 0
    in_batch = 0
    buf = bytearray()
    pending = bytearray()
    captured = 0

    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise RuntimeError("Alignment partition consumer failed; aborting FASTQ producer")
        chunk = stdout.read(chunk_bytes)
        if not chunk and quant_reads is not None and pending and pending.count(b"\n") == 3:
            # Route an unterminated final quality line through the same checks.
            pending.extend(b"\n")
        elif not chunk:
            break
        pending.extend(chunk)
        data = bytes(pending)
        pos = 0
        batch_start = 0
        capture_start = 0
        clean = bytearray()
        n_bytes = len(data)
        while pos < n_bytes:
            if data[pos] != 64:  # '@'
                raise ValueError("Partial FASTQ record")
            nl1 = data.find(b"\n", pos)
            if nl1 < 0:
                break
            nl2 = data.find(b"\n", nl1 + 1)
            if nl2 < 0:
                break
            nl3 = data.find(b"\n", nl2 + 1)
            if nl3 < 0:
                break
            nl4 = data.find(b"\n", nl3 + 1)
            if nl4 < 0:
                break
            if nl4 == nl3 + 1:
                raise ValueError("Partial FASTQ record")
            rec_start = pos
            pos = nl4 + 1
            if quant_reads is not None:
                if data[nl2 + 1:nl3] != b"+" or nl2 - nl1 != nl4 - nl3:
                    raise ValueError("Invalid primary RNA sequence or quality length")
                # The native converter appends MM/ML tags with tabs. Keep
                # those on minimap2 stdin but match --no-aux for oarfish.
                tab = data.find(b"\t", rec_start, nl1)
                if tab >= 0:
                    clean.extend(data[capture_start:tab])
                    capture_start = nl1
            rec_idx = seen_records
            seen_records += 1
            if stride > 1:
                if (rec_idx % stride) != offset:
                    continue
                buf.extend(data[rec_start:pos])
                count += 1
                in_batch += 1
                if in_batch >= batch_records:
                    _put_cancelable(queues[part_idx], bytes(buf), cancel_event)
                    buf.clear()
                    in_batch = 0
                    part_idx = (part_idx + 1) % pieces
                continue
            count += 1
            in_batch += 1
            if in_batch >= batch_records:
                if buf:
                    buf.extend(data[batch_start:pos])
                    payload = bytes(buf)
                    buf.clear()
                else:
                    payload = data[batch_start:pos]
                _put_cancelable(queues[part_idx], payload, cancel_event)
                batch_start = pos
                in_batch = 0
                part_idx = (part_idx + 1) % pieces
        if stride == 1 and pos > batch_start:
            buf.extend(data[batch_start:pos])
        if quant_reads is not None and pos:
            if capture_start:
                clean.extend(data[capture_start:pos])
            block = clean if capture_start else data[:pos]
            captured += len(block)
            if captured > quant_limit_bytes:
                raise OSError("RNA FASTQ exceeds the reserved scratch budget")
            if quant_reads.write(block) != len(block):
                raise OSError("Short write to RNA FASTQ")
        del pending[:pos]

    if pending:
        if quant_reads is not None:
            raise ValueError("Partial FASTQ record")
        # Allow final record without trailing newline, validating exact 4 lines.
        lines = bytes(pending).splitlines(keepends=True)
        if len(lines) % 4 != 0:
            raise ValueError("Partial FASTQ record")
        for idx in range(0, len(lines), 4):
            name = lines[idx]
            qual = lines[idx + 3]
            if not name.startswith(b"@") or not qual:
                raise ValueError("Partial FASTQ record")
            rec_idx = seen_records
            seen_records += 1
            if stride > 1 and (rec_idx % stride) != offset:
                continue
            buf.extend(name)
            buf.extend(lines[idx + 1])
            buf.extend(lines[idx + 2])
            buf.extend(qual)
            if not qual.endswith(b"\n"):
                buf.extend(b"\n")
            count += 1
            in_batch += 1
            if in_batch >= batch_records:
                _put_cancelable(queues[part_idx], bytes(buf), cancel_event)
                buf.clear()
                in_batch = 0
                part_idx = (part_idx + 1) % pieces
    if buf:
        _put_cancelable(queues[part_idx], bytes(buf), cancel_event)
        buf.clear()
    if counts is not None:
        counts.update(total_primary_seen=seen_records, emitted_reads=count)
    return count


def align_sort_memory(role: str, cpus: int, *, tiny: bool) -> str:
    """Choose per-thread ``samtools sort -m`` budget matched to host RAM without spilling (#204).

    On 224-vCPU / 896 GiB hosts, RNA runs ~22 partitions x 2 sorts x 2 threads = 88 sort threads,
    so ``3G`` uses at most ~264 GiB worst-case RAM while eliminating unnecessary temp-block spills.
    """
    if tiny:
        return "2G"
    if role == "rna":
        if cpus >= 192:
            return "3G"
        if cpus >= 128:
            return "2G"
        return "1G"
    if cpus >= 192:
        return "8G"
    if cpus >= 128:
        return "4G"
    return "2G"


def prepare_dna_parts_tmpfs(
    *,
    role: str,
    available_ram_gib: float | None = None,
    size_gib: int = 160,
    min_available_ram_gib: float = 560.0,
) -> Path | None:
    """Mount a bounded tmpfs for transient DNA ``part*.bam`` intermediates on >=560 GiB hosts (#204).

    Eliminates ~65 GiB of intermediate pd-ssd writes + reads during Wave 1 DNA sharding while
    staying well below 896 GiB host RAM (16x minimap2 ~115 GiB + 16x sort ~65 GiB + 65 GiB parts).
    """
    avail = available_ram_gib if available_ram_gib is not None else read_meminfo_available_gib()
    if avail is None or avail < min_available_ram_gib:
        return None
    target = Path(f"/mnt/magnetar-dna-parts-{role}")
    try:
        if not (target.is_dir() and os.path.ismount(target)):
            run("sudo", "mkdir", "-p", target)
            run("sudo", "mount", "-t", "tmpfs", "-o", f"size={int(size_gib)}G,noatime", "tmpfs", target)
            run("sudo", "chmod", "a+rwx", target)
        return target
    except (OSError, subprocess.SubprocessError):
        return None


def cleanup_dna_parts_tmpfs(parts_dir: Path | None) -> None:
    """Unlink transient DNA part files and unmount the bounded tmpfs when present."""
    if parts_dir is None:
        return
    for p in parts_dir.glob("part*.bam*"):
        with suppress(OSError):
            p.unlink()
    if parts_dir.is_dir() and os.path.ismount(parts_dir):
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(["sudo", "umount", "-l", str(parts_dir)], check=False)


def align(
    role,
    out,
    cpus,
    tiny,
    stream=None,
    *,
    devices=0,
    emit_chr_shards=None,
    use_gds: bool | None = None,
    out_format: str = "bam",
    gpu_align_chunks: int = 1,
    patient: dict[str, Any] | None = None,
    read_stride: int = 1,
    read_offset: int = 0,
    dna_platform: str = "pacbio_hifi",
    quant_fastq: Path | None = None,
):
    if quant_fastq is not None and (role != "rna" or devices or tiny):
        raise ValueError("RNA FASTQ reuse requires a full CPU RNA alignment")
    stride = int(read_stride)
    offset = int(read_offset)
    if not 1 <= stride <= 4 or offset < 0 or offset >= stride:
        raise ValueError(f"Invalid Wave 1 chunk partition: read_stride={stride}, read_offset={offset}")
    if stride > 1:
        if role not in ("normal", "tumor") or dna_platform not in ("pacbio_hifi", "ont"):
            raise ValueError("Wave 1 chunking requires long-read DNA, not RNA or paired-end reads")
        if devices or not emit_chr_shards:
            raise ValueError("Wave 1 chunking requires CPU alignment and chromosome shard outputs")
    if devices and not tiny:
        if role != "rna" and dna_platform != "pacbio_hifi":
            raise ValueError("GPU DNA alignment requires PacBio HiFi reads")
        return align_gpu(
            role,
            out,
            cpus,
            devices,
            tiny,
            stream=stream,
            emit_chr_shards=emit_chr_shards,
            use_gds=use_gds,
            out_format=out_format,
            gpu_align_chunks=gpu_align_chunks,
            patient=patient,
        )
    emit_prefix = f"{role}_chunk_{offset}" if stride > 1 else role
    pctx = resolve_patient_context({"patient": patient} if patient else None)
    rna = role == "rna"
    dna_parts_dir = prepare_dna_parts_tmpfs(role=role) if (emit_chr_shards and not rna and not tiny) else None
    ext = "bam" if rna else out_format
    idx_ext = "bai" if ext == "bam" else "crai"
    sample = pctx["normal_sample_id"] if role == "normal" else pctx["tumor_sample_id"]
    group = pctx["rna_sample_id"] if role == "rna" else sample
    platform = "ONT" if not rna and dna_platform == "ont" else "PACBIO"
    rg = rf"@RG\tID:{group}\tSM:{sample}\tPL:{platform}"
    pieces = 2 if tiny else (min(18, max(1, cpus // 12)) if rna else min(16, max(1, cpus // 10)))
    threads = max(1, cpus // pieces - (2 if rna else 1))
    sort_mem = align_sort_memory(role, cpus, tiny=tiny)
    preset = "splice:hq" if rna else infer_minimap2_preset(dna_platform)
    minimap2_bin = os.environ.get("MAGNETAR_MINIMAP2_BIN", "minimap2")
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    baked_mmi = verify_prebaked_mmi(prebaked, preset) if (prebaked and not tiny) else None
    if baked_mmi is not None:
        os.symlink(baked_mmi, "ref.mmi")
    else:
        run(minimap2_bin, "-t", min(48, cpus), "-x", preset, "-d", "ref.mmi", "ref.fa")
    # Asynchronous bounded per-partition byte queues prevent a slow minimap2
    # worker from stalling the shared FASTQ demuxer across the other pipelines.
    options = "-uf -G 500k -K 500M" if rna else "-r 500,500 -z 400,50 -K 1G"
    if rna and not tiny:
        options += " --junc-bed junctions.bed"
    sa_fix_bin = ensure_sa_stream_fix() if (rna and not tiny) else None
    sa_fix_mode = sa_stream_fix_mode(sa_fix_bin) if sa_fix_bin is not None else "none"
    rna_quant_mode, index, _ = (
        resolve_rna_quant_strategy(prebaked_dir=prebaked) if rna and not tiny else ("oarfish", None, None)
    )
    quant_limit = 0
    if quant_fastq is not None:
        if rna_quant_mode != "oarfish-reads" or index is None:
            raise ValueError("RNA FASTQ reuse requires an indexed transcriptome")
        # Reserve at least half the initial free space for sorts and BAMs.
        quant_limit = min(128 << 30, shutil.disk_usage(quant_fastq.parent).free // 2)
    skip_collated_bam = rna and (
        rna_quant_mode == "oarfish-reads"
        or os.environ.get("MAGNETAR_SKIP_COLLATED_BAM", "").strip().lower() in ("1", "true", "yes")
    )
    children: list[subprocess.Popen] = []
    stderr_paths: list[Path] = []
    stderr_files: list = []
    queues = [queue.Queue(maxsize=16) for _ in range(pieces)]
    cancel_event = threading.Event()
    error_lock = threading.Lock()
    writer_errors: list[BaseException] = []

    def _drain_queue(q: queue.Queue) -> None:
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def feed_child(index: int, child: subprocess.Popen) -> None:
        q = queues[index]
        try:
            assert child.stdin is not None
            while True:
                if cancel_event.is_set():
                    break
                if child.poll() is not None:
                    raise BrokenPipeError(f"Alignment partition {index} exited early with rc={child.returncode}")
                try:
                    chunk = q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if chunk is None:
                    break
                child.stdin.write(chunk)
            with suppress(OSError):
                child.stdin.close()
        except OSError as exc:
            with error_lock:
                writer_errors.append(exc)
            cancel_event.set()
            _drain_queue(q)
            with suppress(OSError):
                if child.stdin:
                    child.stdin.close()
        finally:
            if cancel_event.is_set():
                _drain_queue(q)
                with suppress(OSError):
                    if child.stdin:
                        child.stdin.close()

    feeders: list[threading.Thread] = []
    producer_error: BaseException | None = None
    count = 0
    try:
        for i in range(pieces):
            if sa_fix_bin is not None:
                # Single-pass streaming RNA: emit canonical rna part, fusion-safe EQX-SA part,
                # optional collated part for oarfish, and inline alignment QC in ONE pass.
                # When built with htslib, collated_part{i}.bam is written directly as binary BGZF
                # inside sa_stream_fix (eliminating col_fifo_{i} and its samtools view subprocess).
                if sa_fix_mode == "htslib":
                    col_flag = "" if skip_collated_bam else f"--collated-out collated_part{i}.bam "
                    command = (
                        f"rm -f fus_fifo_{i}\n"
                        f"mkfifo fus_fifo_{i}\n"
                        f"PID_FUS=\n"
                        f"trap 'rc=$?; if [ $rc -ne 0 ] && [ -n \"$PID_FUS\" ]; then kill \"$PID_FUS\" 2>/dev/null || true; fi; rm -f fus_fifo_{i}' EXIT\n"
                        f"samtools sort -l 1 -@ 2 -m {sort_mem} -o fusion_part{i}.bam fus_fifo_{i} &\n"
                        f"PID_FUS=$!\n"
                        f"{minimap2_bin} -y -Y --MD --eqx --cs --secondary=no {options} -t {threads} "
                        f'-ax {preset} -R "$1" ref.mmi - '
                        f"| {sa_fix_bin} --out-format bam0 --threads 2 --fusion-out fus_fifo_{i} {col_flag}"
                        f"--metrics-out fusion_metrics_{i}.json --qc-out align_qc_{i}.json "
                        f"| samtools sort -l 1 -@ 2 -m {sort_mem} -o part{i}.bam -\n"
                        f"wait $PID_FUS"
                    )
                else:
                    col_setup = (
                        ""
                        if skip_collated_bam
                        else (
                            f"mkfifo col_fifo_{i}\n"
                            f"samtools view -b -1 -@ 1 -o collated_part{i}.bam col_fifo_{i} &\n"
                            f"PID_COL=$!\n"
                        )
                    )
                    col_flag = "" if skip_collated_bam else f"--collated-out col_fifo_{i} "
                    col_wait = "$PID_FUS" if skip_collated_bam else "$PID_FUS $PID_COL"
                    command = (
                        f"rm -f fus_fifo_{i} col_fifo_{i}\n"
                        f"mkfifo fus_fifo_{i}\n"
                        f"PID_FUS=; PID_COL=\n"
                        f"trap 'rc=$?; if [ $rc -ne 0 ]; then kill ${{PID_FUS:-}} ${{PID_COL:-}} 2>/dev/null || true; fi; rm -f fus_fifo_{i} col_fifo_{i}' EXIT\n"
                        f"samtools sort -l 1 -@ 2 -m {sort_mem} -o fusion_part{i}.bam fus_fifo_{i} &\n"
                        f"PID_FUS=$!\n"
                        f"{col_setup}"
                        f"{minimap2_bin} -y -Y --MD --eqx --cs --secondary=no {options} -t {threads} "
                        f'-ax {preset} -R "$1" ref.mmi - '
                        f"| {sa_fix_bin} --fusion-out fus_fifo_{i} {col_flag}"
                        f"--metrics-out fusion_metrics_{i}.json --qc-out align_qc_{i}.json "
                        f"| samtools sort -l 1 -@ 2 -m {sort_mem} -o part{i}.bam -\n"
                        f"wait {col_wait}"
                    )
            else:
                part_prefix = f"{dna_parts_dir}/part{i}" if dna_parts_dir else f"part{i}"
                if emit_chr_shards:
                    # Index every sorted partition inline so 6 parallel whole-chromosome
                    # samtools merge -L jobs skip the monolithic 65 GiB full-BAM merge completely.
                    sort_threads = 2 if tiny else (4 if cpus >= 128 else 2)
                    sort_cmd = f"samtools sort --write-index -l 1 -@ {sort_threads} -m {sort_mem} -o {part_prefix}.bam##idx##{part_prefix}.bam.bai -"
                else:
                    sort_cmd = f"samtools sort -l 1 -@ 2 -m {sort_mem} -o {part_prefix}.bam -"
                command = (
                    f"{minimap2_bin} -y -Y --MD --eqx --cs --secondary=no {options} -t {threads} "
                    f'-ax {preset} -R "$1" ref.mmi - | {sort_cmd}'
                )
            err_path = Path(f"align_part_{i}.stderr.log")
            err_fh = err_path.open("wb")
            stderr_paths.append(err_path)
            stderr_files.append(err_fh)
            child = subprocess.Popen(
                ["bash", "-euo", "pipefail", "-c", command, "align", rg],
                stdin=subprocess.PIPE,
                stderr=err_fh,
                start_new_session=True,
            )
            children.append(child)
            t = threading.Thread(target=feed_child, args=(i, child), daemon=True)
            t.start()
            feeders.append(t)
        reads = "-" if stream else "input.bam"
        batch_records = 1 if tiny else 500
        reset_bin = ensure_bam_reset_fastq(partitioned=True) if stride > 1 else ensure_bam_reset_fastq()
        reset_qc_path = None if tiny and stride == 1 else (out / f"{emit_prefix}.reset-qc.json")
        reset_counts: dict[str, int] = {}
        demux_stride = 1
        demux_offset = 0
        if reset_bin is not None:
            reset_argv = [str(reset_bin), "--input", reads, "--output", "-", "--threads", str(min(24, max(4, cpus // 8)))]
            if stride > 1:
                reset_argv.extend(["--stride", str(stride), "--offset", str(offset)])
            if reset_qc_path is not None:
                reset_argv.extend(["--qc-out", str(reset_qc_path)])
        else:
            demux_stride = stride
            demux_offset = offset
            reset_argv = [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f"samtools reset -@ 6 -O bam,level=0 --no-PG {reads} | samtools fastq -@ 6 -T MM,ML,Mm,Ml -",
            ]
        source_err_path = Path("align_reset.stderr.log")
        with (
            source_err_path.open("wb") as source_err_fh,
            quant_fastq.open("xb") if quant_fastq is not None else nullcontext() as quant_reads,
            ThreadPoolExecutor(max_workers=1) as writer,
            subprocess.Popen(
                reset_argv,
                stdin=subprocess.PIPE if stream else None,
                stdout=subprocess.PIPE,
                stderr=source_err_fh,
                bufsize=1 << 20,
            ) as source,
        ):
            assert source.stdout is not None
            feeding = writer.submit(pump_reads, stream, source.stdin) if stream else None
            try:
                count = demux_fastq_stream(
                    source.stdout,
                    queues,
                    batch_records=batch_records,
                    cancel_event=cancel_event,
                    read_stride=demux_stride,
                    read_offset=demux_offset,
                    counts=reset_counts,
                    quant_reads=quant_reads,
                    quant_limit_bytes=quant_limit,
                )
            except BaseException as exc:
                producer_error = exc
                cancel_event.set()
                with suppress(OSError):
                    source.terminate()
                with suppress(OSError):
                    source.stdout.close()
                with suppress(OSError, subprocess.TimeoutExpired):
                    source.wait(timeout=10)
                if source.poll() is None:
                    with suppress(OSError):
                        source.kill()
                    with suppress(OSError):
                        source.wait(timeout=5)
                raise
            if feeding:
                feeding.result()
            source_rc = source.wait()
            if not count or source_rc:
                src_err = source_err_path.read_text(encoding="utf-8", errors="replace").strip()
                raise RuntimeError(
                    f"Read reset or conversion failed (rc={source_rc}, count={count})"
                    + (f": {src_err[-1000:]}" if src_err else "")
                )
    except BaseException as exc:
        producer_error = producer_error or exc
        cancel_event.set()
        raise
    finally:
        def _signal_child_group(proc: subprocess.Popen, sig: int) -> None:
            if proc.poll() is not None:
                return
            try:
                os.killpg(proc.pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                with suppress(OSError):
                    proc.send_signal(sig)

        aborted = cancel_event.is_set() or producer_error is not None
        if aborted:
            for q in queues:
                _drain_queue(q)
            for child in children:
                _signal_child_group(child, signal.SIGTERM)
        else:
            for q in queues:
                while not cancel_event.is_set():
                    try:
                        q.put(None, timeout=0.1)
                        break
                    except queue.Full:
                        continue
            if cancel_event.is_set():
                aborted = True
                for q in queues:
                    _drain_queue(q)
                for child in children:
                    _signal_child_group(child, signal.SIGTERM)

        for t in feeders:
            if aborted:
                t.join(timeout=10.0)
            else:
                # Normal completion: let feeders flush buffered FASTQ batches and close stdin cleanly.
                while t.is_alive() and not cancel_event.is_set():
                    t.join(timeout=1.0)
                if cancel_event.is_set():
                    aborted = True
                    for q in queues:
                        _drain_queue(q)
                    for child in children:
                        _signal_child_group(child, signal.SIGTERM)
                    t.join(timeout=10.0)

        codes: list[int] = []
        for child in children:
            if aborted or cancel_event.is_set():
                aborted = True
                _signal_child_group(child, signal.SIGTERM)
                try:
                    codes.append(child.wait(timeout=15))
                except subprocess.TimeoutExpired:
                    _signal_child_group(child, signal.SIGKILL)
                    codes.append(child.wait())
            else:
                # Normal completion: wait without an arbitrary 15s cap so samtools sort can finish
                # merging in-memory and temporary blocks after minimap2 exits.
                while True:
                    try:
                        codes.append(child.wait(timeout=2.0))
                        break
                    except subprocess.TimeoutExpired:
                        if cancel_event.is_set():
                            aborted = True
                            _signal_child_group(child, signal.SIGTERM)
                            try:
                                codes.append(child.wait(timeout=15))
                            except subprocess.TimeoutExpired:
                                _signal_child_group(child, signal.SIGKILL)
                                codes.append(child.wait())
                            break
        for err_fh in stderr_files:
            with suppress(OSError):
                err_fh.close()
        stderr_details = []
        for idx, err_p in enumerate(stderr_paths):
            if idx < len(codes) and codes[idx] != 0 and err_p.is_file():
                msg = err_p.read_text(encoding="utf-8", errors="replace").strip()
                if msg:
                    stderr_details.append(f"part{idx}(rc={codes[idx]}): {msg[-600:]}")
        if producer_error is not None and stderr_details:
            raise RuntimeError(
                f"Alignment failed ({producer_error}); partition errors: " + " | ".join(stderr_details)
            ) from producer_error
    if writer_errors or any(codes):
        detail = ("; ".join(stderr_details)) if stderr_details else (str(writer_errors[0]) if writer_errors else "")
        raise RuntimeError(
            f"One or more alignment partitions failed {codes}" + (f": {detail}" if detail else "")
        )
    if emit_chr_shards:
        emit_telemetry("admit", f"merge_{role}")
        try:
            part_bams = [f"{dna_parts_dir}/part{i}.bam" if dna_parts_dir else f"part{i}.bam" for i in range(pieces)]
            missing_idx = [p for p in part_bams if not Path(p + ".bai").is_file()]
            if missing_idx:
                parallel(*[lambda p=p: run("samtools", "index", "-@", 2, p) for p in missing_idx])
            t_shard = max(2, min(32, cpus // max(1, len(emit_chr_shards))))
            t_merge0 = time.monotonic()

            def _merge_chr_shard(sid, regions):
                bed = Path(f"shard_{sid}.bed")
                bed.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in regions))
                saln = out / f"{emit_prefix}_{sid}.{ext}"
                sidx = out / f"{emit_prefix}_{sid}.{ext}.{idx_ext}"
                fmt_args = ["-O", "cram,version=3.1", "--reference", "ref.fa"] if ext == "cram" else ["-l", "1"]
                run(
                    "samtools",
                    "merge",
                    "-c",  # All partitions carry the same assay read group.
                    "--write-index",
                    "-L",
                    bed,
                    "-@",
                    t_shard,
                    *fmt_args,
                    "-o",
                    f"{saln}##idx##{sidx}",
                    *part_bams,
                )
                if not sidx.is_file():
                    run("samtools", "index", "-@", t_shard, saln)
                return sid, saln

            shard_paths = dict(parallel(*[lambda s=sid, r=regs: _merge_chr_shard(s, r) for sid, regs in emit_chr_shards]))
            # Single-pass C99+htslib parallel reconciliation verifies primary read conservation
            # across part_bams and emitted shards without serial SAM-text parsing (#132, #161).
            reconcil = reconcile_chr_shard_alignments(
                part_bams,
                shard_paths,
                emit_chr_shards,
                expected_input_primary=count,
                ext=ext,
                reference_fasta="ref.fa",
                threads=min(cpus, 64),
            )
            reconcil["merge_elapsed_s"] = round(time.monotonic() - t_merge0, 3)
            reconcil["dna_parts_tmpfs"] = str(dna_parts_dir) if dna_parts_dir is not None else None
            if stride > 1:
                if reset_bin is not None:
                    assert reset_qc_path is not None
                    reset_counts = json.loads(reset_qc_path.read_text(encoding="utf-8"))
                    if (reset_counts["stride"], reset_counts["offset"]) != (stride, offset):
                        raise ValueError("Native reset partition does not match the assigned chunk")
                if count != reset_counts["emitted_reads"]:
                    raise ValueError("Read count changed between reset and alignment")
                reconcil.update(
                    read_stride=stride,
                    read_offset=offset,
                    chunk_primary_count=count,
                    total_input_primary_seen=reset_counts["total_primary_seen"],
                )
            (out / f"{emit_prefix}.shard-counts.json").write_text(json.dumps(reconcil, indent=2) + "\n")
            return count
        finally:
            emit_telemetry("release", f"merge_{role}")
            cleanup_dna_parts_tmpfs(dna_parts_dir)
    bam = out / f"{role}.{ext}"
    bai = out / f"{role}.{ext}.{idx_ext}"
    merge_threads = min(cpus, 128)

    def _merge_main():
        fmt_args = ["-O", "cram,version=3.1", "--reference", "ref.fa"] if ext == "cram" else ["-l", "1"]
        run(
            "samtools",
            "merge",
            "--write-index",
            "-@",
            merge_threads if sa_fix_bin is None else max(4, merge_threads // 2),
            *fmt_args,
            "-o",
            f"{bam}##idx##{bai}",
            *[f"part{i}.bam" for i in range(pieces)],
        )
        if not bai.is_file():
            run("samtools", "index", "-@", merge_threads, bam)

    if sa_fix_bin is not None:
        def _merge_fusion():
            run(
                "samtools",
                "merge",
                "--write-index",
                "-@",
                max(4, merge_threads // 2),
                "-l",
                1,
                "-o",
                "fusion.bam##idx##fusion.bam.bai",
                *[f"fusion_part{i}.bam" for i in range(pieces)],
            )
            if not Path("fusion.bam.bai").is_file():
                run("samtools", "index", "-@", max(4, merge_threads // 2), "fusion.bam")

        def _cat_collated():
            # Zero-recompression BGZF block concatenation of already read-name-grouped partitions!
            run("samtools", "cat", "-o", "collated.bam", *[f"collated_part{i}.bam" for i in range(pieces)])
            run("samtools", "quickcheck", "-v", "collated.bam")

        if skip_collated_bam:
            parallel(_merge_main, _merge_fusion)
        else:
            parallel(_merge_main, _merge_fusion, _cat_collated)
        for i in range(pieces):
            for tmp_part in (f"part{i}.bam", f"fusion_part{i}.bam", f"collated_part{i}.bam"):
                Path(tmp_part).unlink(missing_ok=True)
        # Aggregate per-partition streaming fusion metrics into fusion-input.json.
        agg_metrics: dict[str, int] = defaultdict(int)
        for i in range(pieces):
            mp = Path(f"fusion_metrics_{i}.json")
            if mp.is_file():
                for k, v in json.loads(mp.read_text()).items():
                    agg_metrics[k] += int(v)
        (out / "fusion-input.json").write_text(json.dumps(dict(agg_metrics)) + "\n")
        qc_parts = [parse_inline_qc_json(Path(f"align_qc_{i}.json")) for i in range(pieces) if Path(f"align_qc_{i}.json").is_file()]
        merged_qc = None
        if qc_parts:
            merged_qc = merge_inline_qc_reports(qc_parts)
            (out / f"{role}.inline-qc.json").write_text(json.dumps(merged_qc.to_dict(), indent=2) + "\n")
    else:
        merged_qc = None
        _merge_main()

    def _count_merged_primary() -> int:
        if merged_qc is not None and merged_qc.primary_reads > 0:
            return int(merged_qc.primary_reads)
        cnt_cmd = ["samtools", "view", "-@", str(min(cpus, 24)), "-c", "-F", "0x900"]
        if ext == "cram":
            cnt_cmd.extend(["-T", "ref.fa"])
        cnt_cmd.append(str(bam))
        return int(subprocess.check_output(cnt_cmd))

    qc_calls = [
        lambda: run("samtools", "quickcheck", "-v", bam),
        _count_merged_primary,
    ]
    if not tiny:
        def _cramino():
            with (out / f"{role}.qc.txt").open("w") as handle:
                cram_args = ["cramino", "-t", min(24, max(4, cpus // 4))]
                if ext == "cram":
                    cram_args.extend(["--reference", "ref.fa"])
                cram_args.append(bam)
                run(*cram_args, stdout=handle)
        qc_calls.append(_cramino)
        if ext == "bam":
            def _idxstats():
                with (out / f"{role}.idxstats.tsv").open("w") as handle:
                    idx_cmd = ["samtools", "idxstats", "-@", str(min(16, max(2, cpus // 8))), str(bam)]
                    run(*idx_cmd, stdout=handle)
            qc_calls.append(_idxstats)
    results = parallel(*qc_calls)
    primary = results[1]
    if count != primary:
        raise ValueError("Alignment lost primary reads")
    return count


def build_rna_quant_command(
    out: Path,
    cpus: int,
    *,
    quant_mode: str = "oarfish",
    collated_bam: Path = Path("collated.bam"),
    reads_fq: Path | None = None,
    spearfish_index: Path | None = None,
    transcripts_fa: Path | None = None,
    gtf: Path = Path("genes.gtf"),
    ref_fa: Path = Path("ref.fa"),
    threads: int | None = None,
) -> list[str]:
    """Build RNA expression quantification argv (``oarfish`` aligned or ``oarfish-reads`` spearfish)."""
    if threads is None:
        env_threads = os.environ.get("MAGNETAR_OARFISH_THREADS", "").strip()
        if env_threads:
            parsed = int(env_threads)
            if parsed < 1:
                raise ValueError(f"MAGNETAR_OARFISH_THREADS must be >= 1 (got {env_threads!r})")
            eff_threads = min(parsed, max(1, cpus))
        elif quant_mode == "oarfish-reads":
            # Spearfish read-mapping scales cleanly across cores while leaving headroom for concurrent pbfusion.
            eff_threads = min(64, max(8, cpus // 2)) if cpus >= 16 else max(1, cpus)
        else:
            # Cap default genome-alignment oarfish threads at 24 on dual-socket high-core hosts
            # to avoid cross-socket NUMA and BGZF lock contention (#204 item 4).
            eff_threads = min(24, max(4, cpus // 2)) if cpus >= 16 else max(1, cpus)
    else:
        if threads < 1:
            raise ValueError(f"oarfish threads must be >= 1 (got {threads!r})")
        eff_threads = min(int(threads), max(1, cpus))
    threads_arg = str(eff_threads)
    if quant_mode == "oarfish-reads":
        if reads_fq is None:
            raise ValueError("oarfish-reads mode requires reads_fq")
        if spearfish_index is not None:
            ref_args = ["--index", str(spearfish_index)]
        elif transcripts_fa is not None:
            ref_args = ["--annotated", str(transcripts_fa)]
        else:
            raise ValueError("oarfish-reads mode requires spearfish_index or transcripts_fa")
        return [
            "oarfish",
            "--reads",
            str(reads_fq),
            "--seq-tech",
            "pac-bio-hifi",
            "--mapper",
            "spearfish",
            *ref_args,
            "--gencode",
            "--output",
            str(out / "oarfish"),
            "--model-coverage",
            "--threads",
            threads_arg,
        ]
    if quant_mode == "oarfish":
        return [
            "oarfish",
            "--genome-alignments",
            str(collated_bam),
            "--annotation",
            str(gtf),
            "--genome-fasta",
            str(ref_fa),
            "--output",
            str(out / "oarfish"),
            "--model-coverage",
            "--threads",
            threads_arg,
        ]
    raise ValueError(f"Unsupported RNA quant mode {quant_mode!r}; expected 'oarfish' or 'oarfish-reads'")


PROBE_CANARY_SCHEMA = "magnetar.probe_canary.v1"
PROBE_REQUIRED_TOOLS = ("samtools", "minimap2", "bcftools", "tabix", "hiphase", "severus", "pbfusion", "oarfish")
PROBE_NATIVE_HTSLIB_TOOLS = ("sa_stream_fix", "bam_reset_fastq", "align_profile_scan")


def run_worker_probe_canary(
    out: Path,
    inputs: dict,
    config: dict,
    *,
    prebaked_dir: Path | str | None = None,
    check_storage: bool = True,
    required_tools: tuple[str, ...] = PROBE_REQUIRED_TOOLS,
    installed_versions: dict[str, str] | None = None,
) -> dict:
    """Verify remote input readability, CLI binaries, native htslib stack, prebaked bundle, and pins (#202)."""
    errors: list[str] = []
    verified_inputs: dict[str, int] = {}
    if check_storage and inputs:
        from runplz import storage

        for name, item in inputs.items():
            if not isinstance(item, dict) or not item.get("uri"):
                continue
            info = storage.ref(item["uri"], version=item["version"], kind="file").stat()
            if info.size is None or info.size != item["size"]:
                errors.append(f"input {name!r}: size mismatch ({info.size} != {item['size']})")
            else:
                verified_inputs[name] = int(info.size)

    tools_resolved: dict[str, str | None] = {}
    for tool in required_tools:
        found = shutil.which(tool)
        tools_resolved[tool] = found
        if found is None:
            errors.append(f"missing required CLI tool on PATH: {tool}")

    native_modes: dict[str, str | None] = {}
    if isinstance(prebaked_dir, bool):
        eff_prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR") if prebaked_dir else None
    else:
        eff_prebaked = prebaked_dir if prebaked_dir is not None else os.environ.get("MAGNETAR_PREBAKED_DIR")
    prebaked_checks: dict[str, object] = {}
    if eff_prebaked:
        base = Path(eff_prebaked)
        bundle = load_prebaked_bundle_identity(base)
        prebaked_checks["bundle_identity"] = bundle is not None
        if bundle is None:
            errors.append(f"missing or invalid bundle-identity.json in {base}")
        else:
            ref_item = inputs.get("ref")
            if isinstance(ref_item, dict):
                vref = verify_prebaked_reference(base, ref_item)
                prebaked_checks["ref_verified"] = vref is not None
                if vref is None:
                    errors.append("prebaked ref.fa/ref.fa.fai failed bundle identity verification")
                else:
                    ref_sha = vref.get("sha256")
                    for preset in ("map-hifi", "splice:hq"):
                        mmi = verify_prebaked_mmi(base, preset, active_ref_sha256=ref_sha)
                        prebaked_checks[f"mmi_{preset}"] = mmi is not None
                        if mmi is None:
                            errors.append(f"prebaked minimap2 index missing/mismatched for preset {preset}")
            gtf_item = inputs.get("gtf")
            if isinstance(gtf_item, dict):
                vgtf = verify_prebaked_gtf(base, gtf_item)
                prebaked_checks["gtf_verified"] = vgtf is not None
                if vgtf is None:
                    errors.append("prebaked genes.gtf failed bundle identity verification")
                else:
                    pbf = verify_prebaked_pbfusion_cache(base, active_gtf_sha256=vgtf.get("sha256"))
                    prebaked_checks["pbfusion_cache_verified"] = pbf is not None
                    if pbf is None:
                        errors.append("prebaked pbfusion genes.bin cache missing/mismatched")
            coding_meta = base / "coding-bed-identity.json"
            coding_bed = base / "coding.bed"
            if coding_meta.is_file():
                try:
                    cmeta = json.loads(coding_meta.read_text(encoding="utf-8"))
                    c_ok = (
                        coding_bed.is_file()
                        and cmeta.get("schema") == "magnetar.coding_bed.v1"
                        and _file_sha256(coding_bed) == cmeta.get("bed_sha256")
                    )
                except (OSError, json.JSONDecodeError):
                    c_ok = False
                prebaked_checks["coding_bed_verified"] = c_ok
                if not c_ok:
                    errors.append("prebaked coding.bed failed coding-bed-identity.json SHA-256 verification")
        for ntool in PROBE_NATIVE_HTSLIB_TOOLS:
            npath = shutil.which(ntool)
            mode = None
            if npath:
                proc = subprocess.run([npath, "--print-mode"], capture_output=True, text=True, check=False)
                if proc.returncode == 0:
                    mode = proc.stdout.strip()
            native_modes[ntool] = mode
            if mode != "htslib":
                errors.append(f"native binary {ntool} mode={mode!r} (expected 'htslib')")

    pins_verified: dict[str, str] = {}
    expected_pins = config.get("pins")
    if isinstance(expected_pins, dict) and expected_pins:
        try:
            pins_verified = verify_installed_ranking_pins(expected_pins, installed_versions=installed_versions)
        except ValueError as exc:
            errors.append(str(exc))

    optional_tools: dict[str, str | None] = {
        "longphase": shutil.which("longphase"),
    }

    report = {
        "schema": PROBE_CANARY_SCHEMA,
        "ok": len(errors) == 0,
        "verified_inputs": verified_inputs,
        "tools": tools_resolved,
        "optional_tools": optional_tools,
        "native_modes": native_modes,
        "prebaked_checks": prebaked_checks,
        "pins_verified": pins_verified,
        "errors": errors,
    }
    (out / "probe-report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if errors:
        raise ValueError("Worker probe canary failed: " + "; ".join(errors))
    return report


def quantify(out, genes, cpus, *, quant_mode: str | None = None, quant_fastq: Path | None = None):
    """Quantify one RNA sample, consuming an optional worker-owned scratch FASTQ."""
    mode, sf_index, tx_fa = resolve_rna_quant_strategy(quant_mode=quant_mode)
    if quant_fastq is not None:
        if mode != "oarfish-reads" or sf_index is None:
            raise ValueError("RNA FASTQ reuse requires an indexed transcriptome")
        if not quant_fastq.is_file() or quant_fastq.stat().st_size == 0:
            raise ValueError("Missing or empty primary RNA FASTQ")
    # If GPU alignment produced only coordinate-sorted rna.bam (neither collated.bam nor fusion.bam yet),
    # run a single-pass C99 sa_stream_fix over samtools collate to emit BOTH collated.bam and fusion.bam
    # (+ .bai + metrics + inline QC) in one pass — eliminating slow Python fusion_input.py on GPU RNA too!
    if not Path("collated.bam").is_file() and not Path("fusion.bam").is_file():
        sa_fix_bin = ensure_sa_stream_fix()
        if sa_fix_bin is not None:
            sa_mode = sa_stream_fix_mode(sa_fix_bin)
            t_in = min(16, max(4, cpus // 4))
            t_sort = min(16, max(4, cpus // 3))
            t_col = min(8, max(2, cpus // 6))
            if sa_mode == "htslib":
                col_arg = "" if mode == "oarfish-reads" else "--collated-out collated.bam "
                script(
                    f"PID_FUS=''\n"
                    f"trap '[[ -n \"$PID_FUS\" ]] && kill \"$PID_FUS\" 2>/dev/null || true; rm -f fus_fifo_q' EXIT\n"
                    f"rm -f fus_fifo_q\n"
                    f"mkfifo fus_fifo_q\n"
                    f"samtools sort --write-index -l 1 -@ {t_sort} -m 2G -o fusion.bam##idx##fusion.bam.bai fus_fifo_q &\n"
                    f"PID_FUS=$!\n"
                    f'samtools collate -O -u -@ {t_in} "$1" collate_tmp '
                    f'| {sa_fix_bin} --input - --no-stdout --threads {t_col} --fusion-out fus_fifo_q {col_arg}'
                    f'--metrics-out "$2" --qc-out "$3"\n'
                    f"wait $PID_FUS\n"
                    f"PID_FUS=''\n"
                    f"rm -f fus_fifo_q",
                    out / "rna.bam",
                    out / "fusion-input.json",
                    out / "rna.inline-qc.json",
                )
            else:
                col_setup = (
                    ""
                    if mode == "oarfish-reads"
                    else (
                        f"mkfifo col_fifo_q\n"
                        f"samtools view -b -1 -@ {t_col} -o collated.bam col_fifo_q &\n"
                        f"PID_COL=$!\n"
                    )
                )
                col_arg = "" if mode == "oarfish-reads" else "--collated-out col_fifo_q "
                col_wait = "$PID_FUS" if mode == "oarfish-reads" else "$PID_FUS $PID_COL"
                script(
                    f"PID_FUS='' PID_COL=''\n"
                    f"trap '[[ -n \"$PID_FUS\" ]] && kill \"$PID_FUS\" 2>/dev/null || true; "
                    f"[[ -n \"$PID_COL\" ]] && kill \"$PID_COL\" 2>/dev/null || true; "
                    f"rm -f fus_fifo_q col_fifo_q' EXIT\n"
                    f"rm -f fus_fifo_q col_fifo_q\n"
                    f"mkfifo fus_fifo_q\n"
                    f"samtools sort --write-index -l 1 -@ {t_sort} -m 2G -o fusion.bam##idx##fusion.bam.bai fus_fifo_q &\n"
                    f"PID_FUS=$!\n"
                    f"{col_setup}"
                    f'samtools collate -O -u -@ {t_in} "$1" collate_tmp '
                    f"| samtools view -h -@ {t_in} - "
                    f'| {sa_fix_bin} --fusion-out fus_fifo_q {col_arg}--metrics-out "$2" --qc-out "$3" >/dev/null\n'
                    f"wait {col_wait}\n"
                    f"PID_FUS='' PID_COL=''\n"
                    f"rm -f fus_fifo_q col_fifo_q",
                    out / "rna.bam",
                    out / "fusion-input.json",
                    out / "rna.inline-qc.json",
                )
            if not Path("fusion.bam.bai").is_file():
                run("samtools", "index", "-@", t_sort, "fusion.bam")

    substep_timings: dict[str, Any] = {"quant_mode": mode}
    if sf_index is not None:
        substep_timings["spearfish_index"] = str(sf_index)
    t_quant0 = time.monotonic()
    fusions_done = threading.Event()

    def expression():
        t_exp0 = time.monotonic()
        if mode == "oarfish-reads":
            reads_fq = quant_fastq or Path("rna_quant_reads.fq")
            t_rst0 = time.monotonic()
            reset_bin = ensure_bam_reset_fastq() if quant_fastq is None else None
            if quant_fastq is not None:
                substep_timings["reused_fastq_bytes"] = reads_fq.stat().st_size
            elif reset_bin is not None:
                run(
                    reset_bin,
                    "--input",
                    out / "rna.bam",
                    "--output",
                    reads_fq,
                    "--no-aux",
                    "--threads",
                    min(24, max(4, cpus // 4)),
                )
            else:
                script(
                    f'samtools reset -@ {min(16, max(2, cpus // 4))} -O bam,level=0 --no-PG "$1" '
                    f'| samtools fastq -@ {min(16, max(2, cpus // 4))} - > "$2"',
                    out / "rna.bam",
                    reads_fq,
                )
            substep_timings["bam_reset_s"] = 0.0 if quant_fastq else round(time.monotonic() - t_rst0, 3)
            # With retained reads both short tasks start together. Signal
            # once, while keeping publication gated on BOTH futures.
            signal_tail = sf_index is not None and (quant_fastq is not None or fusions_done.is_set())
            if signal_tail:
                emit_telemetry("admit", "indexed_rna_quant")
            try:
                run(
                    *build_rna_quant_command(
                        out,
                        cpus,
                        quant_mode=mode,
                        reads_fq=reads_fq,
                        spearfish_index=sf_index,
                        transcripts_fa=tx_fa,
                    )
                )
            finally:
                if signal_tail:
                    emit_telemetry("release", "indexed_rna_quant")
                reads_fq.unlink(missing_ok=True)
        else:
            if not Path("collated.bam").is_file():
                run("samtools", "collate", "-@", min(32, max(12, cpus // 4)), "-o", "collated.bam", out / "rna.bam")
            run(*build_rna_quant_command(out, cpus, quant_mode="oarfish"))
        from magnetar.assemble import rollup_oarfish_quant_to_gene_tsv

        rollup_summary = rollup_oarfish_quant_to_gene_tsv(
            out / "oarfish.quant",
            out / "expression.tsv",
            transcript_to_gene=genes,
        )
        (out / "expression-rollup-summary.json").write_text(json.dumps(rollup_summary, indent=2) + "\n")
        substep_timings["oarfish_s"] = round(time.monotonic() - t_exp0, 3)

    def _run_fusions():
        t_fus0 = time.monotonic()
        fusions(out, cpus)
        fusions_done.set()
        substep_timings["pbfusion_s"] = round(time.monotonic() - t_fus0, 3)

    parallel(expression, _run_fusions)
    substep_timings["quantify_wall_s"] = round(time.monotonic() - t_quant0, 3)
    return substep_timings


def fusions(out, cpus):
    # minimap2 may abbreviate the SA tag to M even for --eqx alignments.
    # Never replace the original RNA alignment seen by the other consumers.
    prebaked = os.environ.get("MAGNETAR_PREBAKED_DIR")
    baked_gff = verify_prebaked_pbfusion_cache(prebaked) if prebaked else None

    def _build_fusion_bam():
        if Path("fusion.bam").is_file() and Path("fusion.bam.bai").is_file():
            run("samtools", "quickcheck", "-v", "fusion.bam")
            return
        with (out / "fusion-input.json").open("w") as metrics:
            run(
                "python", BASE / "fusion_input.py", out / "rna.bam", "fusion.bam", min(32, max(1, cpus // 4)),
                stdout=metrics,
            )
        parallel(
            lambda: run("samtools", "quickcheck", "-v", "fusion.bam"),
            lambda: run("samtools", "index", "-@", min(32, max(1, cpus // 4)), "fusion.bam"),
        )

    def _build_gff_cache():
        if baked_gff is not None:
            os.symlink(baked_gff, "genes.bin")
        else:
            run("pbfusion", "gff-cache", "--gtf", "genes.gtf", "--gtf-out", "genes.bin")

    parallel(_build_fusion_bam, _build_gff_cache)
    with open("fusion.log", "w") as log:
        run(
            "pbfusion",
            "discover",
            "--gtf",
            "genes.bin",
            "--output-prefix",
            out / "pbfusion",
            "--threads",
            min(64, max(1, cpus // 2)),
            "fusion.bam",
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    with open("fusion.log", errors="replace") as log:
        if any("panicked at" in line for line in log):
            raise RuntimeError("pbfusion worker panic despite successful exit")
    if not (out / "pbfusion.breakpoints.groups.bed").is_file():
        raise RuntimeError("Missing pbfusion groups")


# Measured two-process PacBio DeepVariant peak reached 300.93 GiB. Reducing the
# number of independent processes does not halve memory across four GPUs.
DEEPVARIANT_BUDGET_GIB = {2: 320, 4: 512}
DEFAULT_DV_PARTITIONS = 2


def host_memory_reserve_gib(host_gib: int, *, sharded: bool = False) -> int:
    """Derive host OS and sidecar RAM reserve (GiB) kept outside the Parabricks container."""
    if host_gib <= 0:
        raise ValueError(f"host_gib must be positive, got {host_gib!r}")
    cap = 44 if (sharded and host_gib < 256) else 64
    return min(cap, max(16, host_gib // 4))


def caller_memory_gib(tool, host_gib, *, sharded=False):
    """Reserve host RAM outside the shared Parabricks container."""
    reserve = host_memory_reserve_gib(host_gib, sharded=sharded)
    available = host_gib - reserve
    if tool == "deepvariant":
        # Measured peak on r13 largest shard (1,139 Mb) was 82.99 GiB; 192 GiB g2-standard-48 gives 148 GiB container + 44 GiB host reserve.
        minimum = 128 if sharded else DEEPVARIANT_BUDGET_GIB[2]
    elif tool == "deepsomatic":
        # Measured peak on 6 balanced shards (~508 Mb) is ~100-112 GiB (r13 4-shard max 122.6 GiB);
        # 132 GiB minimum fits 180 GiB g4-standard-48 (136 GiB available) and 192 GiB g2-standard-48 (148 GiB).
        minimum = 132 if sharded else 276
    else:
        raise ValueError(tool)
    if available < minimum:
        raise ValueError(f"{tool} requires at least {minimum + reserve} GiB of host RAM")
    return available if (tool == "deepvariant" and not sharded) else min(310, available)


def cpu_threads_per_stream(n):
    return min(8, 48 // n)


def caller_plan(
    tool,
    n,
    host_gib,
    max_partitions=DEFAULT_DV_PARTITIONS,
    *,
    gpu=None,
    cpus=None,
    sharded=False,
    cpu_threads_cap: int | None = None,
):
    """Use the same memory and GPU allocation at plan time and on the worker."""
    is_a100 = gpu in ("A100", "A100-40GB", "A100-80GB")
    dual_h100 = gpu == "H100" and n == 2
    sharded_h100 = sharded and gpu == "H100" and n in (1, 2, 4)
    sharded_a100_2g = sharded and is_a100 and n == 2
    g4_shape = gpu in ("G4", "RTX PRO 6000") and n in (1, 2, 4)
    allowed_partitions = (1, 2, 4) if sharded else (2, 4)
    if (
        not dual_h100
        and not sharded_h100
        and not sharded_a100_2g
        and not g4_shape
        and n not in (4, 8)
    ) or max_partitions not in allowed_partitions:
        raise ValueError("Unsupported caller shape or partition count")
    limit = caller_memory_gib(tool, host_gib, sharded=sharded)
    partitions = streams = 1
    threads = cpu_threads_per_stream(n)
    if (tool == "deepsomatic" or sharded) and (is_a100 or gpu in ("H100", "G4", "RTX PRO 6000", "L4")):
        # Keep one native caller. Extra streams multiply host-side buffers.
        # Bound CPU and RAM separately for each tested machine layout.
        if is_a100:
            allowed_a100_n = (2, 4, 8) if sharded else (4, 8)
            if n not in allowed_a100_n or not cpus or cpus < 12 * n:
                raise ValueError("A100 profile requires 4 or 8 devices (or 2 sharded) and at least 12 CPUs per GPU")
            threads = 10 if n in (2, 4) else 8
        elif dual_h100:
            if not cpus or cpus < 52 or host_gib < 468:
                raise ValueError("Two H100s require at least 52 CPUs and 468 GiB RAM")
            streams, threads, limit = 2, 10, 384
        elif sharded_h100 and n == 1:
            if not cpus or cpus < 24 or host_gib < 200:
                raise ValueError("Sharded 1xH100 requires at least 24 CPUs and 200 GiB RAM")
            streams, threads = 2, 8
            limit = min(190, limit)
        elif sharded_h100 and n == 4:
            if not cpus or cpus < 96 or host_gib < 800:
                raise ValueError("Sharded 4xH100 requires at least 96 CPUs and 800 GiB RAM")
            streams, threads = 2, 10
            limit = min(512, host_gib - host_memory_reserve_gib(host_gib, sharded=sharded))
        elif gpu in ("G4", "RTX PRO 6000"):
            if not cpus or cpus < 48 * n or host_gib < 180 * n:
                raise ValueError("G4 profile requires at least 48 Turin vCPUs and 180 GiB RAM per GPU")
            streams = 2
            threads = min(16, max(8, (cpus - 8) // (n * streams)))
            reserve = host_memory_reserve_gib(host_gib, sharded=sharded)
            limit = min(560, host_gib - reserve)
        elif gpu == "L4":
            if cpus and cpus >= 48:
                threads = min(12, max(6, (cpus - 8) // max(1, streams * n)))
        else:
            if n != 8 or not cpus or cpus < 208 or host_gib < 1872:
                raise ValueError("H100 profile requires the full eight-device A3 allocation")
            streams, threads, limit = 2, 8, 1024
    if tool == "deepvariant" and not sharded:
        if gpu in ("G4", "RTX PRO 6000"):
            if not cpus or cpus < 48 * n:
                raise ValueError("G4 DeepVariant requires at least 48 vCPUs per GPU")
            partitions = min(max_partitions, n)
            streams = 2
            threads = min(12, max(6, (cpus - 8) // (n * streams)))
        elif dual_h100:
            if not cpus or cpus < 52 or host_gib < 468:
                raise ValueError("Two H100s require at least 52 CPUs and 468 GiB RAM")
            partitions = min(max_partitions, 2)
            streams = 2
            threads = 10
            limit = min(limit, 384)
        else:
            partitions = min(max_partitions, 4 if limit >= DEEPVARIANT_BUDGET_GIB[4] else 2)
    if cpu_threads_cap is not None and cpu_threads_cap > 0:
        threads = max(2, min(threads, cpu_threads_cap // max(1, streams * n)))
    return {
        "tool": tool,
        "host_gib": host_gib,
        "container_gib": limit,
        "outside_container_gib": host_gib - limit,
        "partitions": partitions,
        "gpus_per_partition": n // partitions,
        "cpu_threads_per_stream": threads,
        "streams_per_gpu": streams,
        "producer_threads": threads * streams * n,
        "gpu_model": gpu,
        "sharded": sharded,
        "budget_gib": limit if sharded else (DEEPVARIANT_BUDGET_GIB.get(partitions, limit) if tool == "deepvariant" else limit),
    }


def should_overlap_hiphase(config: dict, cpus: int) -> bool:
    """Auto-enable CPU HiPhase || GPU DeepSomatic + deferred tumor fetch on >=24 vCPU workers.

    Callers can explicitly force off with ``config["overlap_hiphase"] = False``
    (``--no-overlap-hiphase``) or ``MAGNETAR_OVERLAP_HIPHASE=0``.
    """
    if int(cpus) < 24:
        return False
    raw = config.get("overlap_hiphase")
    if raw is not None:
        return bool(raw)
    env_val = os.environ.get("MAGNETAR_OVERLAP_HIPHASE", "").strip().lower()
    return env_val not in ("0", "false", "no", "off")


def compute_shard_overlap_thread_budget(
    cpus: int,
    n_gpus: int,
    *,
    phasing_tool: str = "hiphase",
) -> tuple[int, int]:
    """Split host vCPUs between overlapped GPU DeepSomatic and CPU phasing.

    - For ``hiphase`` (default): whole-genome WGS profiling showed
      HiPhase lagging DeepSomatic by 1.5x-2.2x under a 67/33 split, so host
      vCPUs are split 50/50.
    - For ``longphase``: LongPhase finishes ~5-6x faster than HiPhase and runs
      under ``nice -n 10``, so DeepSomatic keeps ~67% of vCPUs at normal
      priority to saturate GPU feeding while LongPhase uses idle cores and
      bursts cleanly via Linux CFS.
    """
    _ = n_gpus
    total = max(8, int(cpus))
    if phasing_tool.strip().lower() == "longphase":
        ds_cpus = max(4, min(total - 4, round(total * 2 / 3)))
        lp_cpus = max(4, min(32, total // 2))
        return ds_cpus, lp_cpus
    hiphase_cpus = max(4, total // 2)
    ds_cpus = max(4, total - hiphase_cpus)
    return ds_cpus, hiphase_cpus


def compute_rank_isovar_workers(cpus: int, *, sv_blocks_vaxrank: bool) -> int:
    """Choose Isovar worker concurrency for ``rank_unified`` based on remaining CPU work."""
    total = max(4, int(cpus))
    if sv_blocks_vaxrank:
        # SV/translocation gather completes before Vaxrank starts. Scale up to 36 workers on
        # 48-vCPU hosts (e.g. g4-standard-48) while keeping 24 cap on <=32-vCPU shapes.
        cap = 36 if total >= 40 else 24
        return min(cap, max(4, total - 12 if total >= 40 else total - 2))
    return min(24, max(4, total - 12 if total >= 24 else total // 2))


def probe_parabricks_tool_flags(
    tool: str,
    *,
    image_ref: str | None = None,
    runner=None,
) -> frozenset[str]:
    """Probe a Parabricks caller binary (or pinned Docker image) for supported ``--flag`` options (#144)."""
    argv = (
        ["sudo", "docker", "run", "--rm", image_ref, "pbrun", tool, "--help"]
        if image_ref
        else ["pbrun", tool, "--help"]
    )
    if runner is not None:
        help_text = str(runner(argv))
    else:
        proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=60)
        help_text = (proc.stdout or "") + "\n" + (proc.stderr or "")
        if proc.returncode != 0 and "--" not in help_text:
            raise RuntimeError(f"Failed probing Parabricks tool flags for {tool!r}: rc={proc.returncode}")
    return frozenset(re.findall(r"--[a-z0-9][a-z0-9-]*", help_text))


def validate_parabricks_flags(
    tool: str,
    cmd: list[str],
    *,
    supported_flags: frozenset[str] | None = None,
) -> None:
    """Validate optional Parabricks 4.8 flags against documented contracts and optional binary probe (#144)."""
    if "--use-gds" in cmd:
        if tool not in PARABRICKS_48_GDS_TOOLS:
            raise ValueError(
                f"Parabricks 4.8 pbrun {tool} does not support --use-gds "
                f"(documented only for {sorted(PARABRICKS_48_GDS_TOOLS)} with --gpuwrite)"
            )
        if tool == "minimap2" and "--gpuwrite" not in cmd:
            raise ValueError("Parabricks 4.8 pbrun minimap2 --use-gds requires --gpuwrite")
    if supported_flags is not None:
        for tok in cmd:
            if tok.startswith("--") and tok not in supported_flags:
                raise ValueError(f"Parabricks tool {tool!r} does not support flag {tok!r}")


def parabricks_dna_mode(platform: str) -> str:
    """Select the matched-normal and somatic model family for Parabricks 4.8."""
    if platform == "pacbio_hifi":
        return "pacbio"
    if platform == "ont":
        return "ont"
    raise ValueError(f"Unsupported fused DNA platform {platform!r}")


def pbrun(
    tool, n, tiny=False, *, host_gib=None, max_partitions=DEFAULT_DV_PARTITIONS, gpu=None, cpus=None,
    interval_bed=None, interval_chroms=None, sharded=False,
    use_gds: bool | None = None,
    in_normal: str = "normal.bam",
    in_tumor: str = "tumor.bam",
    cpu_threads_cap: int | None = None,
    dna_platform: str = "pacbio_hifi",
):
    if host_gib is None and (gpu is not None or (tool == "deepvariant" and not tiny)):
        raise ValueError("Missing DeepVariant or DeepSomatic worker shape")
    if use_gds is True and tool not in PARABRICKS_48_GDS_TOOLS:
        raise ValueError(
            f"Parabricks 4.8 pbrun {tool} does not support --use-gds "
            f"(documented only for {sorted(PARABRICKS_48_GDS_TOOLS)} with --gpuwrite)"
        )
    plan = (
        caller_plan(
            tool, n, host_gib, max_partitions, gpu=gpu, cpus=cpus, sharded=sharded, cpu_threads_cap=cpu_threads_cap,
        )
        if host_gib is not None
        else None
    )
    cmd = [
        "pbrun",
        tool,
        "--mode",
        parabricks_dna_mode(dna_platform),
        "--num-gpus",
        str(n),
        "--num-streams-per-gpu",
        str(plan["streams_per_gpu"] if plan else 1),
        "--num-cpu-threads-per-stream",
        str(plan["cpu_threads_per_stream"] if plan else cpu_threads_per_stream(n)),
        "--ref",
        "ref.fa",
    ]
    if tool == "deepvariant":
        cmd += ["--in-bam", in_normal, "--out-variants", "germline.vcf"]
        if not tiny and not sharded and plan is not None:
            cmd += ["--run-partition", "--gpu-num-per-partition", str(plan["gpus_per_partition"])]
        if interval_chroms:
            for chrom in interval_chroms:
                cmd.extend(["-L", str(chrom)])
        elif interval_bed is not None:
            bed_str = str(interval_bed)
            bed_arg = bed_str if bed_str.startswith("/") else f"/work/{Path(bed_str).name}"
            cmd.extend(["--interval-file", bed_arg])
    elif tool == "deepsomatic":
        cmd += ["--in-tumor-bam", in_tumor, "--in-normal-bam", in_normal, "--out-variants", "somatic.vcf.gz"]
        if interval_chroms:
            for chrom in interval_chroms:
                cmd.extend(["-L", str(chrom)])
        elif interval_bed is not None:
            # Parabricks 4.8 DeepSomatic reserves -L for genomic coordinates and requires
            # --interval-file for BED inputs; use an absolute /work/... path because pbrun
            # launches its inner binary from a temp working directory (#144).
            bed_str = str(interval_bed)
            bed_arg = bed_str if bed_str.startswith("/") else f"/work/{Path(bed_str).name}"
            cmd.extend(["--interval-file", bed_arg])
        else:
            for chrom in ["1"] if tiny else [*range(1, 23), "X", "Y"]:
                cmd.extend(["-L", f"chr{chrom}"])
    else:
        raise ValueError(tool)
    validate_parabricks_flags(tool, cmd)
    return cmd


def _gpu_line_matches(line: str, model: str) -> bool:
    """Match nvidia-smi -L lines for both marketing names (H100/T4/L4) and GCE tiers (G4 -> RTX PRO 6000)."""
    if model in line:
        return True
    try:
        from runplz.hardware import cuda_model

        if cuda_model(line) == model:
            return True
    except ImportError:
        pass
    return bool(model == "G4" and re.search(r"RTX\s+PRO\s+6000", line, re.IGNORECASE))


def prepare_gpu(out, n, image, model):
    devices = subprocess.check_output(["nvidia-smi", "-L"], text=True).splitlines()
    if len(devices) != n or (model and any(not _gpu_line_matches(line, model) for line in devices)):
        raise RuntimeError("Unexpected GPU allocation")
    (out / "devices.txt").write_text("\n".join(devices))
    if image:
        image_ref = image + "@" + PARABRICKS_IMAGE_DIGEST
        cached = (
            shutil.which("docker") is not None
            and shutil.which("nvidia-ctk") is not None
            and subprocess.run(
                ["sudo", "docker", "image", "inspect", image_ref],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            ).returncode
            == 0
        )
        if not cached:
            run("bash", BASE / "gpu.sh", image_ref)
        (out / "image.json").write_bytes(
            subprocess.check_output(["sudo", "docker", "image", "inspect", "--format", "{{json .RepoDigests}}", image_ref])
        )


def memory_sample(group):
    """Read cgroup v2 counters while the auto-removed container still exists."""
    try:
        events = dict(row.split() for row in (group / "memory.events").read_text().splitlines())
        stats = dict(row.split() for row in (group / "memory.stat").read_text().splitlines())
        return {
            "current": int((group / "memory.current").read_text()),
            "peak": int((group / "memory.peak").read_text()),
            "limit": int((group / "memory.max").read_text()),
            "anon": int(stats["anon"]),
            "file": int(stats["file"]),
            "oom": int(events["oom"]),
            "oom_kill": int(events["oom_kill"]),
        }
    except (OSError, KeyError, ValueError):
        return None


def run_caller(argv, out, *, memory_log_name="caller-memory.jsonl"):
    cid = Path("caller.cid").resolve()
    cid.unlink(missing_ok=True)
    argv = [*argv[:3], "--cidfile", str(cid), *argv[3:]]
    print(datetime.now(UTC).isoformat(), *argv[:3], flush=True)
    group = None
    last = None
    try:
        with (out / memory_log_name).open("w") as log, subprocess.Popen(argv) as process:
            while process.poll() is None:
                if group is None:
                    try:
                        value = cid.read_text().strip()
                    except OSError:
                        value = ""
                    if re.fullmatch("[0-9a-f]{64}", value):
                        base = Path("/sys/fs/cgroup")
                        for path in (base / "system.slice" / f"docker-{value}.scope", base / "docker" / value):
                            if path.is_dir():
                                group = path
                                break
                sample = memory_sample(group) if group else None
                if sample:
                    last = {"at": datetime.now(UTC).isoformat(), **sample}
                    print(json.dumps(last), file=log, flush=True)
                    if sample["oom_kill"]:
                        print("Caller cgroup OOM", last, flush=True)
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    continue
            print("Last caller memory sample", last, flush=True)
            if process.returncode:
                raise subprocess.CalledProcessError(process.returncode, argv)
    finally:
        cid.unlink(missing_ok=True)


def somatic_fingerprint(vcf, count):
    """Hash all records in order, including genotypes and annotations."""
    records = hashlib.sha256()
    alleles = hashlib.sha256()
    seen = 0
    with gzip.open(vcf, "rb") as handle:
        for row in handle:
            if row.startswith(b"#"):
                continue
            fields = row.rstrip().split(b"\t")
            if len(fields) < 10 or fields[6] != b"PASS":
                raise ValueError("Malformed or non-PASS somatic record")
            records.update(row)
            alleles.update(b"\t".join(fields[i] for i in (0, 1, 3, 4)) + b"\n")
            seen += 1
    if not seen or seen != count:
        raise ValueError("Somatic index and VCF record counts differ")
    return {"count": seen, "records_sha256": records.hexdigest(), "alleles_sha256": alleles.hexdigest()}


def call(
    role, n, out, tiny, host_gib, max_partitions, *, gpu, cpus,
    interval_bed=None, interval_chroms=None, sharded=False, output_vcf_name=None, metrics_prefix=None,
    use_gds: bool | None = None,
    in_normal: str = "normal.bam",
    in_tumor: str = "tumor.bam",
    cpu_threads_cap: int | None = None,
    dna_platform: str = "pacbio_hifi",
):
    tool = "deepvariant" if role == "germline" else "deepsomatic"
    plan = caller_plan(
        tool, n, host_gib, max_partitions, gpu=gpu, cpus=cpus, sharded=sharded, cpu_threads_cap=cpu_threads_cap,
    )
    cmd = pbrun(
        tool, n, tiny, host_gib=host_gib, max_partitions=max_partitions, gpu=gpu, cpus=cpus,
        interval_bed=interval_bed, interval_chroms=interval_chroms, sharded=sharded,
        use_gds=use_gds, in_normal=in_normal, in_tumor=in_tumor, cpu_threads_cap=cpu_threads_cap,
        dna_platform=dna_platform,
    )
    limit = plan["container_gib"]
    docker = [
        "sudo",
        "docker",
        "run",
        "--rm",
        "--gpus",
        "all",
        "--ipc=host",
        f"--memory={limit}g",
        "-v",
        f"{Path.cwd()}:/work",
    ]
    prebaked_dir = os.environ.get("MAGNETAR_PREBAKED_DIR")
    if prebaked_dir and Path(prebaked_dir).is_dir():
        docker.extend(["-v", f"{prebaked_dir}:{prebaked_dir}:ro"])
    docker.extend(["-w", "/work", PARABRICKS_IMAGE + "@" + PARABRICKS_IMAGE_DIGEST])
    prefix = metrics_prefix or "caller"
    (out / (tool + ".argv.json")).write_text(json.dumps(cmd))
    (out / f"{prefix}-limits.json").write_text(json.dumps(plan))
    emit_telemetry("admit", role, requested={"cpu": cpus, "ram_bytes": limit << 30})
    start = time.monotonic()
    run_caller(docker + cmd, out, memory_log_name=f"{prefix}-memory.jsonl")
    elapsed = time.monotonic() - start
    emit_telemetry("release", role)
    (out / f"{prefix}-timing.json").write_text(json.dumps({"elapsed_s": elapsed, "plan": plan}))
    out_name = output_vcf_name or ("somatic.vcf.gz" if role in ("somatic", "somatic_shard") else f"{role}.vcf.gz")
    vcf = out / out_name
    opts = ["-f", "PASS"] if role in ("somatic", "somatic_shard") else []
    run(
        "bcftools",
        "view",
        "--threads",
        8,
        *opts,
        "-Oz",
        "--write-index=tbi",
        "-o",
        vcf,
        "somatic.vcf.gz" if role in ("somatic", "somatic_shard") else "germline.vcf",
    )
    if not Path(f"{vcf}.tbi").is_file():
        run("tabix", "-p", "vcf", vcf)
    count = int(subprocess.check_output(["bcftools", "index", "-n", vcf]))
    if role == "somatic":
        fingerprint = somatic_fingerprint(vcf, count)
        (out / "somatic-fingerprint.json").write_text(json.dumps(fingerprint))
        # Force an indexed lookup in addition to the full sequential scan.
        run("bcftools", "view", "-r", "chr1", "-H", vcf, stdout=subprocess.DEVNULL)
    return count


def available_worker_phasing_tools() -> tuple[str, ...]:
    """Return phasing binaries available for auto worker dispatch (preferring longphase on PATH)."""
    found = [name for name in ("longphase", "hiphase") if shutil.which(name)]
    return tuple(found) if found else ("hiphase",)


def summarize_phased_vcf(vcf_path: Path) -> tuple[int, int]:
    """Count ``(phased_variants, phase_blocks)`` in a phased plain or gzipped VCF."""
    if not vcf_path.is_file():
        return 0, 0
    opener = gzip.open if str(vcf_path).endswith((".gz", ".bgz")) else open
    phased_variants = 0
    phase_blocks: set[tuple[str, str]] = set()
    try:
        with opener(vcf_path, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line or line[0] == "#":
                    continue
                fields = line.rstrip("\r\n").split("\t")
                if len(fields) < 10:
                    continue
                fmt_keys = fields[8].split(":")
                sample_vals = fields[9].split(":")
                gt = sample_vals[0] if sample_vals else ""
                if "|" not in gt:
                    continue
                phased_variants += 1
                if "PS" in fmt_keys:
                    ps_idx = fmt_keys.index("PS")
                    if ps_idx < len(sample_vals) and sample_vals[ps_idx] not in ("", "."):
                        phase_blocks.add((fields[0], sample_vals[ps_idx]))
    except OSError:
        return 0, 0
    return phased_variants, len(phase_blocks)


def execute_phasing_stage(
    *,
    plan: PhasingExecutionPlan,
    reference_fasta: str | Path,
    germline_vcf_gz: str | Path,
    normal_bam: str | Path,
    tumor_bam: str | Path,
    phased_vcf_out: str | Path,
    summary_tsv_out: str | Path,
    normal_ht_bam: str | Path = "normal.ht.bam",
    tumor_ht_bam: str | Path = "tumor.ht.bam",
    stage_label: str = "phase",
    runner=None,
) -> dict[str, Any]:
    """Execute phasing and tumor+normal BAM haplotagging according to ``plan``.

    Both ``normal_ht_bam`` and ``tumor_ht_bam`` are always haplotagged because
    empirical HiFi WGS validation confirmed Severus loses real somatic SVs
    when ``normal.ht.bam`` lacks ``HP`` tags.
    """
    t0 = time.monotonic()
    exec_run = run if runner is None else runner
    nice_prefix: tuple[str, ...] = (
        ("nice", "-n", str(plan.nice_increment))
        if (plan.nice_increment > 0 and shutil.which("nice"))
        else ()
    )
    phased_out = Path(phased_vcf_out)
    summary_out = Path(summary_tsv_out)
    norm_ht = Path(normal_ht_bam)
    tum_ht = Path(tumor_ht_bam)
    germline_in = Path(germline_vcf_gz)

    emit_telemetry("admit", f"{plan.tool}_{stage_label}", requested={"cpu": plan.total_cpus})
    try:
        if plan.tool == "longphase":
            if not plan.haplotag_both_bams:
                raise ValueError("LongPhase phasing plan must haplotag both normal and tumor BAMs for Severus")
            plain_in: Path | None = None
            lp_prefix = Path(f".longphase_{stage_label}")
            raw_phased = Path(f"{lp_prefix}.vcf")
            try:
                if str(germline_in).endswith((".gz", ".bgz")):
                    plain_in = Path(f".longphase_in_{stage_label}.vcf")
                    exec_run("bcftools", "view", "-Ov", "-o", plain_in, germline_in)
                    phase_vcf_arg = plain_in
                else:
                    phase_vcf_arg = germline_in

                phase_cmd: list[object] = [
                    *nice_prefix,
                    "longphase",
                    "phase",
                    "-s",
                    phase_vcf_arg,
                    "-b",
                    normal_bam,
                    "-r",
                    reference_fasta,
                    "-t",
                    plan.phase_threads,
                    "-o",
                    lp_prefix,
                    plan.platform_flag,
                ]
                if plan.phase_indels:
                    phase_cmd.append("--indels")
                exec_run(*phase_cmd)

                bgzf_threads = min(8, max(2, plan.phase_threads // 2))
                exec_run("bcftools", "view", "--threads", bgzf_threads, "-Oz", "-o", phased_out, raw_phased)
                exec_run("tabix", "-p", "vcf", phased_out)

                phased_n, blocks_n = summarize_phased_vcf(raw_phased)
                summary_out.parent.mkdir(parents=True, exist_ok=True)
                summary_out.write_text(
                    "tool\tplatform\tphased_variants\tphase_blocks\tnormal_haplotagged\ttumor_haplotagged\n"
                    f"longphase\t{plan.platform}\t{phased_n}\t{blocks_n}\t{norm_ht.name}\t{tum_ht.name}\n",
                    encoding="utf-8",
                )

                def _haplotag_and_index(src_bam: str | Path, dst_bam: Path) -> None:
                    out_prefix = str(dst_bam).removesuffix(".bam")
                    ht_cmd: list[object] = [
                        *nice_prefix,
                        "longphase",
                        "haplotag",
                        "-r",
                        reference_fasta,
                        "-s",
                        raw_phased,
                        "-b",
                        src_bam,
                        "-t",
                        plan.haplotag_threads_per_bam,
                    ]
                    if plan.tag_supplementary:
                        ht_cmd.append("--tagSupplementary")
                    ht_cmd.extend(["-o", out_prefix])
                    exec_run(*ht_cmd)
                    if not Path(f"{dst_bam}.bai").exists():
                        exec_run("samtools", "index", "-@", plan.index_threads_per_bam, dst_bam)

                if plan.parallel_haplotag:
                    parallel(
                        lambda: _haplotag_and_index(normal_bam, norm_ht),
                        lambda: _haplotag_and_index(tumor_bam, tum_ht),
                    )
                else:
                    _haplotag_and_index(normal_bam, norm_ht)
                    _haplotag_and_index(tumor_bam, tum_ht)
            finally:
                if plain_in is not None:
                    plain_in.unlink(missing_ok=True)
                raw_phased.unlink(missing_ok=True)
        elif plan.tool == "hiphase":
            exec_run(
                *nice_prefix,
                "hiphase",
                "--threads",
                plan.compute_threads,
                "--io-threads",
                plan.io_threads,
                "--ignore-read-groups",
                "--reference",
                reference_fasta,
                "--bam",
                normal_bam,
                "--bam",
                tumor_bam,
                "--output-bam",
                norm_ht,
                "--output-bam",
                tum_ht,
                "--vcf",
                germline_in,
                "--output-vcf",
                phased_out,
                "--summary-file",
                summary_out,
            )
            idx_tasks = []
            for path in (norm_ht, tum_ht):
                if not Path(f"{path}.bai").exists():
                    idx_tasks.append(lambda p=path: exec_run("samtools", "index", "-@", plan.index_threads_per_bam, p))
            if not Path(f"{phased_out}.tbi").exists():
                idx_tasks.append(lambda: exec_run("tabix", "-p", "vcf", phased_out))
            if idx_tasks:
                parallel(*idx_tasks)
        else:
            raise ValueError(f"Unsupported phasing tool in plan: {plan.tool!r}")
    finally:
        emit_telemetry("release", f"{plan.tool}_{stage_label}")

    elapsed_s = round(time.monotonic() - t0, 3)
    return {
        "tool": plan.tool,
        "elapsed_s": elapsed_s,
        "plan": plan.to_dict(),
    }


def verify_wave1_chunk_conservation(
    chunk_receipts: Sequence[Mapping[str, Any]],
    *,
    expected_chunks: int,
) -> dict[str, Any]:
    """Validate every chunk against the same primary count before either caller starts.

    Parameters
    ----------
    chunk_receipts : sequence of mappings
        Shard reconciliation reports in chunk offset order for one assay.
    expected_chunks : int
        Number of workers assigned to that assay.

    Returns
    -------
    dict
        Verified primary counts, including reads outside the assigned chromosomes.
    """
    n = expected_chunks
    if type(n) is not int or not 1 <= n <= 4 or len(chunk_receipts) != n:
        raise ValueError(f"Wave 1 expected {n} chunk receipts, got {len(chunk_receipts)}")
    total = chunk_receipts[0].get("total_input_primary_seen")
    if type(total) is not int or total <= 0:
        raise ValueError("Missing or invalid total_input_primary_seen in Wave 1 receipts")
    for offset, rec in enumerate(chunk_receipts):
        if rec.get("reconciled") is not True:
            raise ValueError("Wave 1 chunk failed internal shard reconciliation")
        if rec.get("read_stride") != n or rec.get("read_offset") != offset:
            raise ValueError(f"Invalid or duplicate Wave 1 partition for offset {offset}")
        if rec.get("total_input_primary_seen") != total:
            raise ValueError("Wave 1 chunks disagreed on total_input_primary_seen")
        expected = (total + n - 1 - offset) // n
        if rec.get("chunk_primary_count") != expected or rec.get("input_primary_total") != expected:
            raise ValueError(f"Wave 1 read conservation failed at chunk {offset}, expected {expected} primary reads")
        counts = [rec.get(key, -1) for key in (
            "sharded_primary_total", "excluded_unmapped_primary", "excluded_noncanonical_primary"
        )]
        if any(type(v) is not int or v < 0 for v in counts) or sum(counts) != expected:
            raise ValueError(f"Wave 1 shard accounting failed at chunk {offset}")
    return {
        "conserved": True,
        "sum_chunk_primary": total,
        "sum_sharded_primary": sum(rec["sharded_primary_total"] for rec in chunk_receipts),
    }


def assemble_shard_input_bam(
    prefix: str,
    *,
    shard_id: str,
    chroms: Sequence[str],
    work_dir: str | Path = ".",
    reference_fasta: str | Path = "ref.fa",
    decode_threads: int = 16,
    samtools_view_flags: Sequence[str] = ("-b", "-1"),
    wave1_chunks: int = 1,
) -> Path:
    """Materialize an indexed shard BAM from pre-grouped shard, per-chromosome, or multi-chunk Wave 1 handoffs.

    Supports four Wave 1 -> Wave 2 layouts seamlessly with zero intermediate Wave 1.5 merge VM:
    1. Multi-chunk Wave 1 CRAM/BAM parts (``{prefix}_chunk_{0..N-1}_{shard_id}.{cram|bam}`` or
       per-chromosome ``{prefix}_chunk_{0..N-1}_{chrom}.{cram|bam}``) merged inline via one
       streaming ``samtools merge`` pass.
    2. Pre-grouped shard CRAM (``{prefix}_{shard_id}.cram``) decoded to indexed BAM.
    3. Pre-grouped shard BAM (``{prefix}_{shard_id}.bam``) symlinked via relative path.
    4. Per-chromosome CRAMs or BAMs (``{prefix}_{chrom}.cram`` / ``.bam`` for every
       chromosome in ``chroms``) merged inline for JIT Wave 2 re-packing.

    Raises ``FileNotFoundError`` immediately if multi-chunk or per-chromosome assembly
    is active and any expected chunk part or chromosome is missing.
    """
    base = Path(work_dir)
    dst_bam = base / f"{prefix}.bam"
    dst_bai = base / f"{prefix}.bam.bai"
    threads = max(2, int(decode_threads))
    view_flags = tuple(samtools_view_flags) if samtools_view_flags else ("-b", "-1")
    merge_comp_flags = ("-u",) if "-u" in view_flags else ("-l", "1")
    ordered_chroms = list(dict.fromkeys(str(c) for c in chroms))
    if not 1 <= wave1_chunks <= 4:
        raise ValueError("wave1_chunks must be between 1 and 4")
    if wave1_chunks > 1:
        for ids in ([shard_id], ordered_chroms):
            for ext in ("cram", "bam"):
                parts = [
                    base / f"{prefix}_chunk_{k}_{sid}.{ext}"
                    for k in range(wave1_chunks) for sid in ids
                ]
                if not any(part.is_file() for part in parts):
                    continue
                missing = [part.name for part in parts if not part.is_file()]
                if missing:
                    raise FileNotFoundError(f"Missing Wave 1 chunk parts: {', '.join(missing)}")
                ref_args = ("--reference", str(reference_fasta)) if ext == "cram" else ()
                run(
                    "samtools", "merge", "-c", "-@", threads, "--write-index", "-O", "bam",
                    *merge_comp_flags, *ref_args, "-o", f"{dst_bam}##idx##{dst_bai}", *parts,
                )
                if not dst_bai.is_file():
                    run("samtools", "index", "-@", threads, dst_bam)
                return dst_bam
        raise FileNotFoundError(f"Missing Wave 1 chunk handoffs for {prefix} ({shard_id})")

    cram_aln = base / f"{prefix}_{shard_id}.cram"
    if cram_aln.is_file():
        if not dst_bam.is_file():
            run(
                "samtools",
                "view",
                "-@",
                threads,
                *view_flags,
                "--write-index",
                "-T",
                str(reference_fasta),
                "-o",
                f"{dst_bam}##idx##{dst_bai}",
                cram_aln,
            )
            if not dst_bai.is_file():
                run("samtools", "index", "-@", threads, dst_bam)
        return dst_bam

    src_aln = base / f"{prefix}_{shard_id}.bam"
    src_idx = base / f"{prefix}_{shard_id}.bam.bai"
    if src_aln.is_file():
        if not dst_bam.exists() and not dst_bam.is_symlink():
            os.symlink(src_aln.name, dst_bam)
        if src_idx.is_file() and not dst_bai.exists() and not dst_bai.is_symlink():
            os.symlink(src_idx.name, dst_bai)
        return dst_bam

    if ordered_chroms:
        per_chr_crams = [base / f"{prefix}_{c}.cram" for c in ordered_chroms]
        present_crams = [p for p in per_chr_crams if p.is_file()]
        if present_crams:
            missing = [c for c, p in zip(ordered_chroms, per_chr_crams, strict=True) if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing per-chromosome CRAM(s) for {prefix} ({shard_id}): {', '.join(missing)}"
                )
            if not dst_bam.is_file():
                if len(per_chr_crams) == 1:
                    run(
                        "samtools",
                        "view",
                        "-@",
                        threads,
                        *view_flags,
                        "--write-index",
                        "-T",
                        str(reference_fasta),
                        "-o",
                        f"{dst_bam}##idx##{dst_bai}",
                        per_chr_crams[0],
                    )
                else:
                    run(
                        "samtools",
                        "merge",
                        "-@",
                        threads,
                        "--write-index",
                        "-O",
                        "bam",
                        *merge_comp_flags,
                        "--reference",
                        str(reference_fasta),
                        "-o",
                        f"{dst_bam}##idx##{dst_bai}",
                        *per_chr_crams,
                    )
                if not dst_bai.is_file():
                    run("samtools", "index", "-@", threads, dst_bam)
            return dst_bam

        per_chr_bams = [base / f"{prefix}_{c}.bam" for c in ordered_chroms]
        present_bams = [p for p in per_chr_bams if p.is_file()]
        if present_bams:
            missing = [c for c, p in zip(ordered_chroms, per_chr_bams, strict=True) if not p.is_file()]
            if missing:
                raise FileNotFoundError(
                    f"Missing per-chromosome BAM(s) for {prefix} ({shard_id}): {', '.join(missing)}"
                )
            if not dst_bam.is_file():
                if len(per_chr_bams) == 1:
                    if not dst_bam.exists() and not dst_bam.is_symlink():
                        os.symlink(per_chr_bams[0].name, dst_bam)
                    one_bai = base / f"{prefix}_{ordered_chroms[0]}.bam.bai"
                    if one_bai.is_file() and not dst_bai.exists() and not dst_bai.is_symlink():
                        os.symlink(one_bai.name, dst_bai)
                else:
                    run(
                        "samtools",
                        "merge",
                        "-@",
                        threads,
                        "--write-index",
                        *merge_comp_flags,
                        "-o",
                        f"{dst_bam}##idx##{dst_bai}",
                        *per_chr_bams,
                    )
                if not dst_bai.is_file():
                    run("samtools", "index", "-@", threads, dst_bam)
            return dst_bam

    return dst_bam


def call_phase_shard(out, config, bindings, *, tumor_fetch_future=None):
    """Fused whole-chromosome GPU+CPU worker: DeepVariant + (DeepSomatic || Phasing) + (Severus || CN bins)."""
    from dataclasses import asdict

    sid = config["shard_id"]
    regions = config.get("shard_regions") or []
    if not regions:
        raise ValueError("call_phase_shard requires non-empty shard_regions")
    chroms = list(dict.fromkeys(r[0] for r in regions))
    n = config["devices"]
    cpus = config["cpus"]
    tiny = config["tiny"]
    host_gib = config["host_gib"]
    gpu = config["gpu"]
    dna_platform = config.get("dna_platform", "pacbio_hifi")
    overlap_hiphase = should_overlap_hiphase(config, cpus)
    scratch_profile = detect_scratch_storage_profile(Path.cwd())
    wave1_chunks = int(config.get("wave1_chunks", 1))
    if not 1 <= wave1_chunks <= 4:
        raise ValueError("wave1_chunks must be between 1 and 4")
    if wave1_chunks > 1:
        for assay in ("normal", "tumor"):
            receipts = [
                json.loads(Path(f"{assay}_chunk_{k}.shard-counts.json").read_text(encoding="utf-8"))
                for k in range(wave1_chunks)
            ]
            verify_wave1_chunk_conservation(receipts, expected_chunks=wave1_chunks)

    def _has_cram_or_multi_chrom_inputs(prefix: str) -> bool:
        if wave1_chunks > 1:
            return True
        if Path(f"{prefix}_{sid}.cram").is_file():
            return True
        if any(Path(f"{prefix}_{c}.cram").is_file() for c in chroms):
            return True
        return len(chroms) > 1 and any(Path(f"{prefix}_{c}.bam").is_file() for c in chroms)

    def _link_shard_input(prefix: str, *, decode_threads: int = 16) -> str:
        return assemble_shard_input_bam(
            prefix,
            shard_id=sid,
            chroms=chroms,
            work_dir=Path.cwd(),
            reference_fasta="ref.fa",
            decode_threads=decode_threads,
            samtools_view_flags=scratch_profile.samtools_view_flags,
            wave1_chunks=wave1_chunks,
        ).name

    timings: dict[str, float] = {}
    t_prep = time.monotonic()
    normal_needs_decode = _has_cram_or_multi_chrom_inputs("normal")
    normal_in = _link_shard_input("normal", decode_threads=min(32, max(4, cpus // 2)))
    if normal_needs_decode:
        timings["normal_cram_decode_s"] = round(time.monotonic() - t_prep, 3)

    # Overlap tumor CRAM decode / per-chrom merge behind DeepVariant when staged or fetched async.
    tumor_prepare_future = None
    if tumor_fetch_future is not None:
        def _fetch_and_prepare_tumor() -> str:
            tumor_fetch_future.result()
            return _link_shard_input("tumor", decode_threads=min(16, max(2, cpus // 4)))

        tumor_pool = ThreadPoolExecutor(max_workers=1)
        tumor_prepare_future = tumor_pool.submit(_fetch_and_prepare_tumor)
        tumor_in = ""
    elif _has_cram_or_multi_chrom_inputs("tumor"):
        tumor_pool = ThreadPoolExecutor(max_workers=1)
        tumor_prepare_future = tumor_pool.submit(_link_shard_input, "tumor", decode_threads=min(16, max(2, cpus // 4)))
        tumor_in = ""
    else:
        tumor_pool = None
        tumor_in = _link_shard_input("tumor")

    t0 = time.monotonic()
    try:
        germline_count = call(
            "germline",
            n,
            out,
            tiny,
            host_gib,
            1,
            gpu=gpu,
            cpus=cpus,
            interval_chroms=chroms,
            sharded=True,
            output_vcf_name=f"germline_{sid}.vcf.gz",
            metrics_prefix="deepvariant",
            dna_platform=dna_platform,
            in_normal=normal_in,
        )
        timings["deepvariant_s"] = round(time.monotonic() - t0, 3)
        Path("germline.vcf").unlink(missing_ok=True)

        if tumor_prepare_future is not None:
            t_wait = time.monotonic()
            tumor_in = tumor_prepare_future.result()
            timings["tumor_fetch_tail_wait_s"] = round(time.monotonic() - t_wait, 3)
    finally:
        if tumor_pool is not None:
            tumor_pool.shutdown(wait=False)

    phased = out / f"phased_{sid}.vcf.gz"
    forced_phasing = config.get("phasing_tool") or os.environ.get("MAGNETAR_PHASING_TOOL")
    avail_tools = None if forced_phasing else available_worker_phasing_tools()
    needs_joint_sv_str = bool(config.get("needs_joint_sv_str_phasing", False))
    prefer_max_n50 = bool(config.get("prefer_max_phase_block_n50", False))
    initial_plan = choose_phasing_plan(
        platform=dna_platform,
        cpus=cpus,
        overlapped_with_gpu=overlap_hiphase,
        needs_joint_sv_str_phasing=needs_joint_sv_str,
        prefer_max_phase_block_n50=prefer_max_n50,
        available_tools=avail_tools,
        forced_tool=forced_phasing,
    )

    if overlap_hiphase:
        ds_cpus, hp_cpus = compute_shard_overlap_thread_budget(cpus, n, phasing_tool=initial_plan.tool)
        phasing_plan = choose_phasing_plan(
            platform=dna_platform,
            cpus=hp_cpus,
            overlapped_with_gpu=True,
            needs_joint_sv_str_phasing=needs_joint_sv_str,
            prefer_max_phase_block_n50=prefer_max_n50,
            available_tools=(initial_plan.tool,),
            forced_tool=initial_plan.tool,
        )
    else:
        ds_cpus, hp_cpus = cpus, cpus
        phasing_plan = initial_plan

    def _run_phasing() -> dict[str, object]:
        res = execute_phasing_stage(
            plan=phasing_plan,
            reference_fasta="ref.fa",
            germline_vcf_gz=out / f"germline_{sid}.vcf.gz",
            normal_bam=normal_in,
            tumor_bam=tumor_in,
            phased_vcf_out=phased,
            summary_tsv_out=out / f"phase_{sid}.tsv",
            normal_ht_bam="normal.ht.bam",
            tumor_ht_bam="tumor.ht.bam",
            stage_label=sid,
        )
        elapsed = float(res["elapsed_s"])
        timings["phasing_s"] = elapsed
        timings["hiphase_s"] = elapsed
        return res

    def _run_deepsomatic(ds_cap: int | None) -> int:
        t_ds = time.monotonic()
        cnt = call(
            "somatic_shard",
            n,
            out,
            tiny,
            host_gib,
            1,
            gpu=gpu,
            cpus=cpus,
            interval_chroms=chroms,
            sharded=True,
            output_vcf_name=f"somatic_{sid}.vcf.gz",
            metrics_prefix="deepsomatic",
            dna_platform=dna_platform,
            in_normal=normal_in,
            in_tumor=tumor_in,
            cpu_threads_cap=ds_cap,
        )
        timings["deepsomatic_s"] = round(time.monotonic() - t_ds, 3)
        Path("somatic.vcf.gz").unlink(missing_ok=True)
        return cnt

    if overlap_hiphase:
        t_ov = time.monotonic()
        somatic_count, _ = parallel(lambda: _run_deepsomatic(ds_cpus), _run_phasing)
        timings["deepsomatic_and_hiphase_wall_s"] = round(time.monotonic() - t_ov, 3)
    else:
        somatic_count = _run_deepsomatic(None)
        _run_phasing()

    t3 = time.monotonic()

    def _run_shard_severus() -> int:
        run(
            "severus",
            "--target-bam",
            "tumor.ht.bam",
            "--control-bam",
            "normal.ht.bam",
            "--out-dir",
            "severus",
            "--threads",
            max(4, cpus - 6),
            "--phasing-vcf",
            phased,
            "--output-LOH",
        )
        sv_out = out / f"sv_{sid}.vcf.gz"
        run("bcftools", "view", "-f", "PASS", "-Oz", "-o", sv_out, "severus/somatic_SVs/severus_somatic.vcf")
        run("tabix", "-p", "vcf", sv_out)
        return int(subprocess.check_output(["bcftools", "index", "-n", sv_out]))

    def _extract_shard_cn_bins() -> int:
        bins_path = out / f"cn_bins_{sid}.json"
        try:
            from magnetar.tumor_profiler import (
                count_hla_allele_reads_from_bam,
                discover_imgt_hla_fasta,
                extract_depth_bins_from_idxstats_and_vcf,
            )

            pctx = resolve_patient_context(config)
            genome_build = pctx["genome_build"]
            bins = extract_depth_bins_from_idxstats_and_vcf(
                tumor_bam="tumor.ht.bam",
                normal_bam="normal.ht.bam",
                phased_germline_vcf=phased,
                bin_size_bp=1_000_000,
                genome_build=genome_build,
                chroms=chroms,
                reference_fasta="ref.fa",
                threads=min(16, max(4, cpus // 4)),
            )
            hla_dna_payload: dict[str, object] | None = None
            if any(c in ("chr6", "6") for c in chroms):
                hla_fa = discover_imgt_hla_fasta()
                typed = pctx["hla_alleles"]
                if hla_fa is not None and typed:
                    cnt_threads = min(8, max(2, cpus // 8))
                    tum_hla, norm_hla = parallel(
                        lambda: count_hla_allele_reads_from_bam(
                            "tumor.ht.bam",
                            typed,
                            hla_fa,
                            genome_build=genome_build,
                            reference_fasta="ref.fa",
                            threads=cnt_threads,
                        ),
                        lambda: count_hla_allele_reads_from_bam(
                            "normal.ht.bam",
                            typed,
                            hla_fa,
                            genome_build=genome_build,
                            reference_fasta="ref.fa",
                            threads=cnt_threads,
                        ),
                    )
                    if tum_hla or norm_hla:
                        hla_dna_payload = {
                            "tumor": tum_hla,
                            "normal": norm_hla,
                            "fasta": hla_fa.name,
                            "method": "imgt_hla_unique_k21",
                        }
            payload = {
                "schema": "magnetar.cn_bins_shard.v1",
                "status": "ok" if bins else "empty",
                "shard_id": sid,
                "expected_chroms": list(chroms),
                "bin_size_bp": 1_000_000,
                "bins": [asdict(b) for b in bins],
                **({"hla_dna_allele_counts": hla_dna_payload} if hla_dna_payload is not None else {}),
            }
            bins_path.write_text(json.dumps(payload) + "\n")
            return len(bins)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"[magnetar:{sid}] CN bin extraction failed: {exc}", file=sys.stderr, flush=True)
            payload = {
                "schema": "magnetar.cn_bins_shard.v1",
                "status": "error",
                "shard_id": sid,
                "expected_chroms": list(chroms),
                "bin_size_bp": 1_000_000,
                "error": str(exc),
                "bins": [],
            }
            bins_path.write_text(json.dumps(payload) + "\n")
            return 0

    sv_count = 0
    cn_bin_count = 0
    transloc_info: dict = {}
    # Resolve recover_translocations strictly from the plan-time config (never ad-hoc worker env drift; #173).
    recover_translocations = bool(config.get("recover_translocations", False))

    def _extract_transloc_sidecars() -> dict:
        from magnetar.read_router import compute_global_alignment_stats, save_global_stats
        from magnetar.translocation_recovery import (
            discover_cross_shard_breakend_windows,
            extract_full_pileup_window_sidecar,
        )

        t_threads = min(8, max(2, cpus // 8))
        # Compute SEPARATE sample-specific stats for tumor and normal (never attach tumor stats to normal; #156).
        tum_gstats_path = out / f"tumor_global_stats_{sid}.json"
        norm_gstats_path = out / f"normal_global_stats_{sid}.json"
        pctx_t = resolve_patient_context(config)
        tum_gstats, norm_gstats = parallel(
            lambda: compute_global_alignment_stats(
                "tumor.ht.bam",
                sample_id=f"{pctx_t['tumor_sample_id']}_{sid}",
                reference_fasta="ref.fa",
                scope="shard_only",
                threads=t_threads,
            ),
            lambda: compute_global_alignment_stats(
                "normal.ht.bam",
                sample_id=f"{pctx_t['normal_sample_id']}_{sid}",
                reference_fasta="ref.fa",
                scope="shard_only",
                threads=t_threads,
            ),
        )
        save_global_stats(tum_gstats, tum_gstats_path)
        save_global_stats(norm_gstats, norm_gstats_path)
        clusters, windows = discover_cross_shard_breakend_windows(
            "tumor.ht.bam",
            chroms,
            pad_bp=10_000,
            reference_fasta="ref.fa",
            threads=t_threads,
        )
        t_art, n_art = parallel(
            lambda: extract_full_pileup_window_sidecar(
                "tumor.ht.bam",
                windows,
                out / f"tumor_transloc_{sid}.bam",
                name=f"tumor_transloc_{sid}",
                global_stats=tum_gstats_path,
                pad_bp=10_000,
                post_hiphase=True,
                reference_fasta="ref.fa",
                threads=t_threads,
            ),
            lambda: extract_full_pileup_window_sidecar(
                "normal.ht.bam",
                windows,
                out / f"normal_transloc_{sid}.bam",
                name=f"normal_transloc_{sid}",
                global_stats=norm_gstats_path,
                pad_bp=10_000,
                post_hiphase=True,
                reference_fasta="ref.fa",
                threads=t_threads,
            ),
        )
        return {
            "clusters": len(clusters),
            "windows": len(windows),
            "tumor_reads": t_art.read_count,
            "normal_reads": n_art.read_count,
            "tumor_global_stats": tum_gstats_path.name,
            "normal_global_stats": norm_gstats_path.name,
        }

    shard_checkpoint = config.get("shard_checkpoint")
    checkpoint_receipt: dict | None = None

    def _publish_early_small_variants() -> dict | None:
        if not shard_checkpoint:
            return None
        t_cp = time.monotonic()
        rec = publish_shard_small_variants(out, sid, shard_checkpoint)
        timings["early_checkpoint_publish_s"] = round(time.monotonic() - t_cp, 3)
        return rec

    emit_telemetry("admit", "severus_and_cn", requested={"cpu": cpus})
    try:
        if recover_translocations and shard_checkpoint:
            sv_count, cn_bin_count, transloc_info, checkpoint_receipt = parallel(
                _run_shard_severus, _extract_shard_cn_bins, _extract_transloc_sidecars, _publish_early_small_variants,
            )
        elif recover_translocations:
            sv_count, cn_bin_count, transloc_info = parallel(
                _run_shard_severus, _extract_shard_cn_bins, _extract_transloc_sidecars,
            )
        elif shard_checkpoint:
            sv_count, cn_bin_count, checkpoint_receipt = parallel(
                _run_shard_severus, _extract_shard_cn_bins, _publish_early_small_variants,
            )
        else:
            sv_count, cn_bin_count = parallel(_run_shard_severus, _extract_shard_cn_bins)
    finally:
        emit_telemetry("release", "severus_and_cn")
    timings["severus_and_cn_s"] = round(time.monotonic() - t3, 3)

    summary = {
        "shard_id": sid,
        "chroms": chroms,
        "germline_count": germline_count,
        "somatic_count": somatic_count,
        "sv_count": sv_count,
        "cn_bin_count": cn_bin_count,
        "hiphase_overlapped": overlap_hiphase,
        "dna_platform": dna_platform,
        "phasing_tool": phasing_plan.tool,
        "phasing_plan": phasing_plan.to_dict(),
        "scratch_storage": scratch_profile.to_dict(),
        "recover_translocations": recover_translocations,
        "early_checkpoint_ok": (
            bool(checkpoint_receipt and checkpoint_receipt.get("delivery_ok")) if shard_checkpoint else None
        ),
        "transloc_sidecar": transloc_info,
        "deepsomatic_cpus": ds_cpus,
        "hiphase_cpus": hp_cpus,
        "normal_input": normal_in,
        "tumor_input": tumor_in,
        "timings": timings,
    }
    (out / f"shard-summary-{sid}.json").write_text(json.dumps(summary, indent=2) + "\n")
    return germline_count + somatic_count


def shard_small_variant_files(sid: str) -> tuple[str, ...]:
    """Return the exact early-publishable small-variant + phasing files for shard ``sid`` (#158)."""
    return (
        f"germline_{sid}.vcf.gz",
        f"germline_{sid}.vcf.gz.tbi",
        f"somatic_{sid}.vcf.gz",
        f"somatic_{sid}.vcf.gz.tbi",
        f"phased_{sid}.vcf.gz",
        f"phased_{sid}.vcf.gz.tbi",
        f"phase_{sid}.tsv",
    )


def shard_checkpoint_destination(prefix: str, sid: str):
    """Build the runplz retention output destination for a shard small-variant checkpoint (#158)."""
    from runplz import storage

    rules = storage.RetentionProfile("magnetar", {"default": (prefix, 0)})
    return rules.output("default", include=shard_small_variant_files(sid))


def publish_shard_small_variants(out: Path, sid: str, checkpoint: dict) -> dict:
    """Publish verified small-variant shard outputs immediately after HiPhase + DeepSomatic (#158)."""
    from runplz.storage import publication

    expected = shard_small_variant_files(sid)
    missing = [name for name in expected if not (out / name).is_file() or (out / name).stat().st_size <= 0]
    if missing:
        raise ValueError(f"Incomplete or empty shard small-variant outputs for {sid}: {missing}")
    receipt = publication.publish_outputs(
        out,
        [shard_checkpoint_destination(checkpoint["prefix"], sid)],
        run_id=checkpoint["run_id"],
        attempt_id=checkpoint["attempt_id"],
    )
    receipt_json = receipt.to_json()
    (out / f"shard-checkpoint-{sid}.json").write_text(receipt_json, encoding="utf-8")
    if not receipt.delivery_ok:
        print(
            f"[magnetar:{sid}] Early small-variant checkpoint unavailable; rank will wait for final delivery.",
            file=sys.stderr,
            flush=True,
        )
    return json.loads(receipt_json)


def _gather_vcf_family(kind, shard_vcfs, out, cpus, *, pass_only=False, timing_out: dict | None = None):
    """Stream-concatenate disjoint whole-chromosome shard VCFs (#163).

    When all shard VCFs carry companion ``.tbi``/``.csi`` indexes, ``bcftools concat -a``
    streams records in header-contig coordinate order via htslib's synchronized reader without
    single-threaded disk-spilling ``bcftools sort`` (with ``--write-index=tbi`` verifying sort
    order on write). Unindexed inputs fall back safely to ``bcftools sort``.
    """
    if not shard_vcfs:
        raise ValueError(f"No {kind} shard VCFs to gather")
    import shlex

    t0 = time.monotonic()
    threads = min(max(1, cpus // 4), 8)
    target = out / f"{kind}.vcf.gz"
    quoted_inputs = " ".join(shlex.quote(str(p)) for p in shard_vcfs)
    all_indexed = all(
        Path(f"{p}.tbi").is_file() or Path(f"{p}.csi").is_file()
        for p in shard_vcfs
    )
    if all_indexed:
        if pass_only:
            cmd = (
                f"bcftools concat --threads {threads} -a -Ou {quoted_inputs}"
                f" | bcftools view --threads {threads} -f PASS -Oz --write-index=tbi -o {shlex.quote(str(target))}"
            )
        else:
            cmd = (
                f"bcftools concat --threads {threads} -a -Oz --write-index=tbi"
                f" -o {shlex.quote(str(target))} {quoted_inputs}"
            )
        script(cmd)
    else:
        sort_tmp = Path(f"{kind}_bcftools_sort_tmp")
        sort_tmp.mkdir(exist_ok=True)
        pipe_stages = [
            f"bcftools concat --threads {threads} -a -Ou {quoted_inputs}",
            f"bcftools sort -Ou -T {shlex.quote(str(sort_tmp))}",
        ]
        if pass_only:
            pipe_stages.append(f"bcftools view --threads {threads} -f PASS -Ou")
        pipe_stages.append(f"bcftools view --threads {threads} -Oz --write-index=tbi -o {shlex.quote(str(target))}")
        try:
            script(" | ".join(pipe_stages))
        finally:
            shutil.rmtree(sort_tmp, ignore_errors=True)
    if not Path(f"{target}.tbi").is_file():
        run("tabix", "-p", "vcf", target)
    count = int(subprocess.check_output(["bcftools", "index", "-n", target]))
    for name in (f"{kind}.vcf.gz", f"{kind}.vcf.gz.tbi"):
        dst = Path(name)
        if not dst.exists():
            os.symlink((out / name).resolve(), dst)
    if timing_out is not None:
        timing_out[kind] = {
            "elapsed_s": round(time.monotonic() - t0, 3),
            "records": count,
            "output_bytes": target.stat().st_size if target.is_file() else 0,
            "shards": len(shard_vcfs),
        }
    return count


def gather_ultra_small_variant_shards(
    out: Path,
    cpus: int,
    *,
    timings: dict | None = None,
    families: tuple[str, ...] = ("germline", "somatic", "phased"),
) -> dict[str, int]:
    """Production gather for sharded germline, somatic, and phased VCFs (#173, #163)."""
    germline_vcfs = sorted(str(p) for p in Path.cwd().glob("germline_shard_*.vcf.gz"))
    somatic_vcfs = sorted(str(p) for p in Path.cwd().glob("somatic_shard_*.vcf.gz"))
    phased_vcfs = sorted(str(p) for p in Path.cwd().glob("phased_shard_*.vcf.gz"))
    if ("germline" in families and not germline_vcfs) or ("somatic" in families and not somatic_vcfs) or ("phased" in families and not phased_vcfs):
        raise FileNotFoundError(
            f"Incomplete ultra small-variant shards: germline={len(germline_vcfs)}, "
            f"somatic={len(somatic_vcfs)}, phased={len(phased_vcfs)}"
        )
    family_timings: dict = {}

    def _run_family(kind: str, shard_vcfs: list[str], *, pass_only: bool = False) -> int:
        t0 = time.monotonic()
        cnt = _gather_vcf_family(kind, shard_vcfs, out, cpus, pass_only=pass_only)
        target = out / f"{kind}.vcf.gz"
        family_timings[kind] = {
            "elapsed_s": round(time.monotonic() - t0, 3),
            "records": cnt,
            "output_bytes": target.stat().st_size if target.is_file() else 0,
            "shards": len(shard_vcfs),
        }
        return cnt

    def _gather_somatic_fast() -> int:
        cnt = _run_family("somatic", somatic_vcfs, pass_only=True)
        fp = somatic_fingerprint(out / "somatic.vcf.gz", cnt)
        (out / "somatic-fingerprint.json").write_text(json.dumps(fp))
        run("bcftools", "view", "-r", "chr1", "-H", out / "somatic.vcf.gz", stdout=subprocess.DEVNULL)
        return cnt

    tasks: list[tuple[str, Callable[[], int]]] = []
    if "germline" in families:
        tasks.append(("germline", lambda: _run_family("germline", germline_vcfs)))
    if "somatic" in families:
        tasks.append(("somatic", _gather_somatic_fast))
    if "phased" in families:
        tasks.append(("phased", lambda: _run_family("phased", phased_vcfs)))
    results = parallel(*[fn for _, fn in tasks]) if len(tasks) > 1 else [tasks[0][1]()]
    counts = {name: int(val) for (name, _), val in zip(tasks, results, strict=True)}
    if timings is not None:
        timings.update(family_timings)
    return counts


def resolve_alignment_for_tool(
    prefix: str,
    *,
    reference_fasta: str = "ref.fa",
    decode_threads: int = 16,
    interval_bed: Path | None = None,
) -> str:
    """Resolve ``{prefix}.bam`` or reference-bound decoded ``{prefix}.cram`` to an indexed local BAM (#143)."""
    bam = Path(f"{prefix}.bam")
    bai = Path(f"{prefix}.bam.bai")
    cram = Path(f"{prefix}.cram")
    if bam.is_file() and interval_bed is None:
        if not bai.is_file():
            run("samtools", "index", "-@", max(2, decode_threads), bam)
        return bam.name
    if cram.is_file():
        if not Path(reference_fasta).is_file():
            raise FileNotFoundError(f"Reference FASTA required to decode {cram}: {reference_fasta}")
        crai = Path(f"{prefix}.cram.crai")
        if interval_bed is not None and not crai.is_file():
            run("samtools", "index", "-@", max(2, decode_threads), cram)
        scratch_profile = detect_scratch_storage_profile(Path.cwd())
        cmd = [
            "samtools",
            "view",
            "-@",
            str(max(2, decode_threads)),
            *scratch_profile.samtools_view_flags,
            "--write-index",
            "-T",
            reference_fasta,
        ]
        if interval_bed is not None:
            cmd.extend(["-M", "-L", str(interval_bed)])
        cmd.extend(["-o", f"{bam}##idx##{bai}", str(cram)])
        run(*cmd)
        if not bai.is_file():
            run("samtools", "index", "-@", max(2, decode_threads), bam)
        run("samtools", "quickcheck", "-v", bam)
        return bam.name
    raise FileNotFoundError(f"Missing alignment input for {prefix}: expected {bam} or {cram}")


def _write_bgzf_vcf(raw_vcf: Path, dst_vcf_gz: Path, *, threads: int = 4) -> None:
    """Compress a plain VCF into genuine tabix-indexable BGZF."""
    if shutil.which("bgzip"):
        with dst_vcf_gz.open("wb") as fh:
            run("bgzip", "-@", max(1, threads), "-c", raw_vcf, stdout=fh)
    elif shutil.which("bcftools"):
        run("bcftools", "view", "--threads", max(1, threads), "-Oz", "-o", dst_vcf_gz, raw_vcf)
    else:
        from magnetar.sharding import BGZF_EOF_BLOCK, _bgzf_compress

        dst_vcf_gz.write_bytes(_bgzf_compress(raw_vcf.read_bytes(), level=1) + BGZF_EOF_BLOCK)


def gather_somatic_shards(
    shard_vcfs,
    out,
    cpus,
    *,
    shard_specs: list[dict] | None = None,
    contig_order: list[str] | None = None,
):
    """Gather sub-chromosome DeepSomatic shard VCFs with normalized-anchor reconciliation (#145)."""
    if not shard_vcfs:
        raise ValueError("No somatic shard VCFs to gather")
    vcf = out / "somatic.vcf.gz"
    threads = min(max(1, cpus), 8)
    if shard_specs:
        from magnetar.sharding import GenomicShardSpec, reconcile_shard_vcf_files

        specs = [
            s if isinstance(s, GenomicShardSpec) else GenomicShardSpec.from_dict(s)
            for s in shard_specs
        ]
        expected_ids = {s.shard_id for s in specs}
        vcf_by_id: dict[str, Path] = {}
        for raw_p in shard_vcfs:
            p = Path(raw_p)
            sid = p.name.removesuffix(".vcf.gz").removesuffix(".vcf")
            if sid not in expected_ids:
                raise ValueError(f"Unexpected somatic shard VCF {p.name!r} (expected {sorted(expected_ids)})")
            vcf_by_id[sid] = p
        missing = sorted(expected_ids - set(vcf_by_id))
        if missing:
            raise FileNotFoundError(f"Missing somatic shard VCF(s) for gather: {missing}")
        reconciled_plain = Path("somatic.reconciled.vcf")
        rec_res = reconcile_shard_vcf_files(
            specs,
            vcf_by_id,
            reconciled_plain,
            contig_order=contig_order,
            pass_only=True,
            strict_ownership=True,
            require_all_shards=True,
        )
        _write_bgzf_vcf(reconciled_plain, vcf, threads=threads)
        reconciled_plain.unlink(missing_ok=True)
        if shutil.which("tabix"):
            run("tabix", "-p", "vcf", vcf)
        elif shutil.which("bcftools"):
            run("bcftools", "index", "-t", vcf)
        count = rec_res.kept_records
        (out / "somatic-reconciliation.json").write_text(json.dumps(rec_res.to_dict(), indent=2) + "\n")
        if count > 0:
            fingerprint = somatic_fingerprint(vcf, count)
            (out / "somatic-fingerprint.json").write_text(json.dumps(fingerprint))
            if shutil.which("bcftools"):
                run("bcftools", "view", "-r", "chr1", "-H", vcf, stdout=subprocess.DEVNULL)
        else:
            (out / "somatic-fingerprint.json").write_text(
                json.dumps({"count": 0, "records_sha256": rec_res.records_sha256, "alleles_sha256": rec_res.canonical_alleles_sha256})
            )
        return count

    run("bcftools", "concat", "--threads", threads, "-a", "-Oz", "-o", "merged.vcf.gz", *shard_vcfs)
    run("bcftools", "sort", "-Oz", "-o", "sorted.vcf.gz", "merged.vcf.gz")
    run("bcftools", "view", "--threads", threads, "-f", "PASS", "-Oz", "-o", vcf, "sorted.vcf.gz")
    run("tabix", "-p", "vcf", vcf)
    count = int(subprocess.check_output(["bcftools", "index", "-n", vcf]))
    fingerprint = somatic_fingerprint(vcf, count)
    (out / "somatic-fingerprint.json").write_text(json.dumps(fingerprint))
    run("bcftools", "view", "-r", "chr1", "-H", vcf, stdout=subprocess.DEVNULL)
    return count


PHASE_INPUTS = ("phased.vcf.gz", "phased.vcf.gz.tbi")


def phase_destination(prefix):
    from runplz import storage

    rules = storage.RetentionProfile("magnetar", {"default": (prefix, 0)})
    return rules.output("default", include=PHASE_INPUTS)


def publish_phase(out, checkpoint):
    """Expose only the closed, indexed VCF. Keep both haplotagged BAMs on this worker."""
    from runplz.storage import publication

    if any(not (out / name).stat().st_size for name in PHASE_INPUTS):
        raise ValueError("Empty phased VCF or index")
    receipt = publication.publish_outputs(
        out,
        [phase_destination(checkpoint["prefix"])],
        run_id=checkpoint["run_id"],
        attempt_id=checkpoint["attempt_id"],
    )
    # A failed scratch upload has no committed marker. The ordinary phase
    # publication is independent and remains mandatory.
    (out / "phase-checkpoint.json").write_text(receipt.to_json())
    if not receipt.delivery_ok:
        print("HiPhase checkpoint unavailable. Ranking will wait for final delivery.", file=sys.stderr, flush=True)


def phase(out, cpus, checkpoint=None, *, patient: dict[str, Any] | None = None):
    pctx = resolve_patient_context({"patient": patient} if patient else None)
    phased = out / "phased.vcf.gz"
    decode_threads = max(4, min(24, cpus // 4))
    if Path("normal.cram").is_file() or Path("tumor.cram").is_file():
        normal_bam, tumor_bam = parallel(
            lambda: resolve_alignment_for_tool("normal", reference_fasta="ref.fa", decode_threads=decode_threads),
            lambda: resolve_alignment_for_tool("tumor", reference_fasta="ref.fa", decode_threads=decode_threads),
        )
    else:
        normal_bam, tumor_bam = "normal.bam", "tumor.bam"
    forced_phase = os.environ.get("MAGNETAR_PHASING_TOOL")
    phasing_plan = choose_phasing_plan(
        platform="pacbio_hifi",
        cpus=cpus,
        overlapped_with_gpu=False,
        available_tools=None if forced_phase else available_worker_phasing_tools(),
        forced_tool=forced_phase,
    )
    execute_phasing_stage(
        plan=phasing_plan,
        reference_fasta="ref.fa",
        germline_vcf_gz="germline.vcf.gz",
        normal_bam=normal_bam,
        tumor_bam=tumor_bam,
        phased_vcf_out=phased,
        summary_tsv_out=out / "phase.tsv",
        normal_ht_bam="normal.ht.bam",
        tumor_ht_bam="tumor.ht.bam",
        stage_label="phase",
    )
    def _fast_cn_loh():
        if not (Path("tumor.ht.bam").is_file() and Path("normal.ht.bam").is_file()):
            return
        try:
            from magnetar.tumor_profiler import (
                TumorProfilerConfig,
                extract_depth_bins_from_idxstats_and_vcf,
                profile_copy_number_and_loh,
            )

            prof_dir = out / "tumor_profile"
            bins = extract_depth_bins_from_idxstats_and_vcf(
                tumor_bam="tumor.ht.bam",
                normal_bam="normal.ht.bam",
                phased_germline_vcf=phased,
                bin_size_bp=1_000_000,
                genome_build=pctx["genome_build"],
            )
            if bins:
                cn_res = profile_copy_number_and_loh(
                    bins,
                    patient_id=pctx["patient_id"],
                    specimen_id=pctx["specimen_id"],
                    genome_build=pctx["genome_build"],
                    config=TumorProfilerConfig(),
                    output_dir=prof_dir,
                )
                (prof_dir / "cn_summary.json").write_text(json.dumps(cn_res.to_dict(), indent=2))
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
            print(f"[magnetar:phase] fast CN/LOH profile skipped: {exc}", file=sys.stderr, flush=True)

    if checkpoint:
        if not int(subprocess.check_output(["bcftools", "index", "-n", phased])):
            raise ValueError("Empty phased callset")
        # Overlap the small publication and fast CN/LOH profiling with SV calling on the local BAMs.
        return parallel(lambda: severus(out, cpus, phased), lambda: publish_phase(out, checkpoint), _fast_cn_loh)[0]
    return parallel(lambda: severus(out, cpus, phased), _fast_cn_loh)[0]


def severus(out, cpus, phased):
    run(
        "severus",
        "--target-bam",
        "tumor.ht.bam",
        "--control-bam",
        "normal.ht.bam",
        "--out-dir",
        "severus",
        "--threads",
        cpus - 16,
        "--phasing-vcf",
        phased,
        "--output-LOH",
    )
    run("bcftools", "view", "-f", "PASS", "-Oz", "-o", out / "sv.vcf.gz", "severus/somatic_SVs/severus_somatic.vcf")
    run("tabix", "-p", "vcf", out / "sv.vcf.gz")
    return int(subprocess.check_output(["bcftools", "index", "-n", out / "sv.vcf.gz"]))


def prepare_rank(out, config):
    run(
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        *(name + "==" + release for name, release in config["pins"].items()),
        "pirlygenes==6.5.3",
    )
    with (out / "ranking-versions.txt").open("w") as versions:
        run(sys.executable, "-m", "pip", "freeze", stdout=versions)
    if config["devices"]:
        run(sys.executable, "-c", "import torch; assert torch.cuda.is_available()")
    parallel(
        lambda: run("mhcflurry-downloads", "--quiet", "fetch", "models_class1_presentation"),
        lambda: run("pyensembl", "install", "--release", 115, "--species", "homo_sapiens"),
    )


def audit_table(handle, name, *, expected_peptides: Sequence[str] = ()):
    """Validate ranking table structure, row counts, allele provenance, and optional control peptides."""
    column = {"ranked.csv": "amino_acids", "isovar.csv": "protein_sequence", "epitopes.tsv": "peptide"}[name]
    rows = csv.reader(
        (line for line in handle if not line.startswith("#")), delimiter="\t" if name.endswith(".tsv") else ","
    )
    header = next(rows, [])
    predicted_column = "predicted_effect_mutant_protein_sequence"
    required = (column, predicted_column) if name == "isovar.csv" else (column,)
    if any(header.count(key) != 1 for key in required):
        raise ValueError(f"Missing or ambiguous sequence column in {name}")
    index = header.index(column)
    predicted = header.index(predicted_column) if name == "isovar.csv" else None
    allele_col = next(
        (c for c in ("active_mhc_alleles", "allele", "best_allele", "mhc_allele", "presenting_hla") if c in header),
        None,
    )
    allele_idx = header.index(allele_col) if allele_col is not None else None
    masked_col = "masked_mhc_alleles" if "masked_mhc_alleles" in header else None
    masked_idx = header.index(masked_col) if masked_col is not None else None
    controls = tuple(str(p).strip() for p in expected_peptides if str(p).strip())
    count, hits, effect_hits, observed_alleles, masked_alleles = 0, set(), set(), set(), set()
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Malformed table {name}")
        count += 1
        if controls:
            if name == "epitopes.tsv":
                if row[index] in controls:
                    hits.add(row[index])
            else:
                hits.update(p for p in controls if p in row[index])
            if predicted is not None:
                effect_hits.update(p for p in controls if p in row[predicted])
        if allele_idx is not None and row[allele_idx].strip():
            for tok in re.split(r"[,;\s]+", row[allele_idx].strip()):
                if tok:
                    observed_alleles.add(tok)
        if masked_idx is not None and row[masked_idx].strip():
            for tok in re.split(r"[,;\s]+", row[masked_idx].strip()):
                if tok:
                    masked_alleles.add(tok)
    if not count:
        raise ValueError(f"Empty table {name}")
    result: dict[str, Any] = {"rows": count, "column": column}
    if controls:
        result["peptides"] = sorted(hits)
        if predicted is not None:
            result["predicted_effect_peptides"] = sorted(effect_hits)
    if allele_col is not None:
        result["observed_alleles"] = sorted(observed_alleles)
    if masked_col is not None:
        result["masked_alleles"] = sorted(masked_alleles)
    return result


def resolve_epitopes_artifact(vaxrank_dir: str | Path) -> Path | None:
    """Return the preferred Vaxrank epitope dataset file in ``vaxrank_dir``, if present.

    Prefers native Parquet (``epitopes.parquet``, Vaxrank 4.0+) over legacy TSV
    (``epitopes.tsv.gz`` / ``epitopes.tsv``, Vaxrank 3.x).
    """
    folder = Path(vaxrank_dir)
    for name in ("epitopes.parquet", "epitopes.tsv.gz", "epitopes.tsv"):
        candidate = folder / name
        if candidate.is_file():
            return candidate
    return None


def audit_epitopes_file(path: str | Path, *, expected_peptides: Sequence[str] = ()) -> dict[str, Any]:
    """Audit a Vaxrank epitope dataset in either native Parquet (v4.0+) or TSV/TSV.GZ (v3.x) format."""
    target = Path(path)
    if target.suffix.lower() == ".parquet":
        try:
            pq = importlib.import_module("pyarrow.parquet")
        except ImportError as exc:
            raise ImportError(
                "Auditing Parquet epitope datasets requires pyarrow (installed with magnetar[vaxrank])"
            ) from exc
        pf = pq.ParquetFile(target)
        names = list(pf.schema_arrow.names)
        pep_col = next((c for c in ("peptide", "peptide_sequence") if c in names), None)
        if pep_col is None:
            raise ValueError(f"Missing peptide sequence column in {target.name}")
        allele_col = next(
            (c for c in ("active_mhc_alleles", "allele", "best_allele", "mhc_allele", "presenting_hla") if c in names),
            None,
        )
        masked_col = "masked_mhc_alleles" if "masked_mhc_alleles" in names else None
        read_cols = [c for c in (pep_col, allele_col, masked_col) if c is not None]
        controls = {str(p).strip() for p in expected_peptides if str(p).strip()}
        count = 0
        hits: set[str] = set()
        observed_alleles: set[str] = set()
        masked_alleles: set[str] = set()
        for rg_idx in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg_idx, columns=read_cols)
            count += tbl.num_rows
            if controls:
                for raw in tbl.column(pep_col).to_pylist():
                    if raw is not None:
                        pep = str(raw).strip()
                        if pep in controls:
                            hits.add(pep)
            if allele_col is not None:
                for raw in tbl.column(allele_col).to_pylist():
                    if raw is not None:
                        val = str(raw).strip()
                        if val:
                            for tok in re.split(r"[,;\s]+", val):
                                if tok:
                                    observed_alleles.add(tok)
            if masked_col is not None:
                for raw in tbl.column(masked_col).to_pylist():
                    if raw is not None:
                        val = str(raw).strip()
                        if val:
                            for tok in re.split(r"[,;\s]+", val):
                                if tok:
                                    masked_alleles.add(tok)
        if not count:
            raise ValueError(f"Empty table {target.name}")
        result: dict[str, Any] = {"rows": count, "column": pep_col}
        if controls:
            result["peptides"] = sorted(hits)
        if allele_col is not None:
            result["observed_alleles"] = sorted(observed_alleles)
        if masked_col is not None:
            result["masked_alleles"] = sorted(masked_alleles)
        return result
    if target.suffix.lower() == ".gz":
        with gzip.open(target, "rt", newline="", encoding="utf-8") as handle:
            return audit_table(handle, "epitopes.tsv", expected_peptides=expected_peptides)
    with target.open(newline="", encoding="utf-8") as handle:
        return audit_table(handle, "epitopes.tsv", expected_peptides=expected_peptides)


def audit_vaxrank_report(path: str | Path) -> dict:
    """Extract explicit allele masking and active alleles from Vaxrank tumor_board_report.yaml (#268, #272).

    Reads explicit ``active_mhc_alleles`` / ``masked_mhc_alleles`` and per-epitope
    ``masked: bool`` / ``mask_reason`` fields emitted by Vaxrank 3.160.11+ without
    inferring masking from ``score == 0.0``.
    """
    from magnetar.yaml_io import loads_yaml

    data = loads_yaml(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping object in {path}")
    mhc_status = data.get("mhc_allele_status") or {}
    loss_info = mhc_status.get("loss_of_mhc") or {}
    masked: set[str] = set()
    for src in (mhc_status.get("masked_alleles"), loss_info.get("lost_alleles")):
        if isinstance(src, list):
            masked.update(str(a).strip() for a in src if str(a).strip())
    active_alleles: set[str] = set()
    masked_epitope_count = 0
    missing_mask_reason_count = 0
    explicit_mask_fields_seen = False
    unmasked_excluded_allele_leaks: set[str] = set()
    masked_positive_score_leaks: set[str] = set()
    candidates = data.get("candidates") or []
    if isinstance(candidates, list):
        for cand in candidates:
            if not isinstance(cand, dict):
                continue
            mhc_layer = cand.get("tumor_evolution_and_mhc") or {}
            if isinstance(mhc_layer, dict):
                c_masked = mhc_layer.get("masked_mhc_alleles")
                if isinstance(c_masked, list):
                    masked.update(str(a).strip() for a in c_masked if str(a).strip())
                c_active = mhc_layer.get("active_mhc_alleles")
                if isinstance(c_active, list):
                    for a in c_active:
                        al = str(a).strip()
                        if al:
                            active_alleles.add(al)
                            if al in masked:
                                unmasked_excluded_allele_leaks.add(al)
            ig = cand.get("immunogenicity_and_geometry") or {}
            if isinstance(ig, dict):
                top_eps = ig.get("top_epitopes") or []
                if isinstance(top_eps, list):
                    for ep in top_eps:
                        if not isinstance(ep, dict):
                            continue
                        ep_score = ep.get("score")
                        ep_masked = ep.get("masked")
                        if isinstance(ep_masked, bool):
                            explicit_mask_fields_seen = True
                            if ep_masked:
                                masked_epitope_count += 1
                                if not ep.get("mask_reason"):
                                    missing_mask_reason_count += 1
                                ep_masked_als = ep.get("masked_alleles") or []
                                ep_al = ep.get("best_allele") or ep.get("allele")
                                leaked_als = [str(a).strip() for a in ep_masked_als if str(a).strip()]
                                if not leaked_als and isinstance(ep_al, str) and ep_al.strip():
                                    leaked_als = [ep_al.strip()]
                                if ep_score is not None and float(ep_score) > 0.0:
                                    masked_positive_score_leaks.update(leaked_als)
                                continue
                            ep_active_als = ep.get("active_alleles") or []
                            if isinstance(ep_active_als, list) and ep_active_als:
                                for a in ep_active_als:
                                    al = str(a).strip()
                                    if al:
                                        active_alleles.add(al)
                                        if al in masked:
                                            unmasked_excluded_allele_leaks.add(al)
                            else:
                                ep_al = ep.get("best_allele") or ep.get("allele")
                                if isinstance(ep_al, str) and ep_al.strip():
                                    al = ep_al.strip()
                                    active_alleles.add(al)
                                    if al in masked:
                                        unmasked_excluded_allele_leaks.add(al)
                        else:
                            # Legacy report without explicit `masked` flag: treat any
                            # listed allele as active so missing masking metadata fails loudly.
                            ep_al = ep.get("best_allele") or ep.get("allele")
                            if isinstance(ep_al, str) and ep_al.strip():
                                al = ep_al.strip()
                                active_alleles.add(al)
                                if al in masked:
                                    unmasked_excluded_allele_leaks.add(al)
    return {
        "candidate_count": int(data.get("candidate_count", len(candidates) if isinstance(candidates, list) else 0)),
        "masked_alleles": sorted(masked),
        "observed_alleles": sorted(active_alleles),
        "active_alleles": sorted(active_alleles),
        "explicit_mask_fields_present": explicit_mask_fields_seen,
        "masked_epitope_count": masked_epitope_count,
        "missing_mask_reason_count": missing_mask_reason_count,
        "unmasked_excluded_allele_leaks": sorted(unmasked_excluded_allele_leaks),
        "masked_positive_score_leaks": sorted(masked_positive_score_leaks),
        "vaxrank_version": data.get("vaxrank_version"),
    }


def build_rna_fingerprint_vcf(
    normal_vcf: str | Path,
    rna_bam: str | Path,
    ref_fa: str | Path,
    out_vcf: str | Path,
    *,
    max_sites: int = 1000,
    min_dp: int = 10,
    threads: int = 4,
    scratch_dir: str | Path | None = None,
) -> dict:
    """Genotype coding germline SNPs in tumor RNA for paired DNA/RNA donor-identity verification (#272).

    Prioritizes homozygous-ALT (``1/1``) PASS biallelic germline SNPs from the normal DNA
    VCF so tumor LOH or monoallelic RNA expression never triggers false sample-swap alerts,
    while constrained-allele calling (``bcftools call -C alleles -T``) preserves homozygous-REF
    (``0/0``) calls so genuine RNA sample swaps surface as clear genotype mismatches.
    Uses PacBio/Kinnex-safe mpileup flags (``-B`` no-BAQ, ``-I`` skip-indels, ``--max-BQ 30``
    so Revio Q93 single-read RT errors never flip ``1/1`` into ``0/1``, ``-d 250``, ``--threads``).
    """
    import tempfile

    from magnetar.consensus import _open_vcf_text

    hom_alt_sites: list[tuple[str, int, str, str]] = []
    het_sites: list[tuple[str, int, str, str]] = []
    seen_pos: set[tuple[str, int]] = set()
    with _open_vcf_text(Path(normal_vcf)) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\r\n").split("\t")
            if len(cols) < 10 or cols[6] not in ("PASS", "."):
                continue
            if "," in cols[4]:
                continue
            ref, alt = cols[3].upper(), cols[4].upper()
            if len(ref) != 1 or len(alt) != 1 or ref not in "ACGT" or alt not in "ACGT":
                continue
            fmt_keys = cols[8].split(":")
            if "GT" not in fmt_keys:
                continue
            gt_raw = cols[9].split(":")[fmt_keys.index("GT")].replace("|", "/")
            if gt_raw not in ("1/1", "0/1", "1/0"):
                continue
            try:
                pos = int(cols[1])
            except ValueError:
                continue
            pos_key = (cols[0], pos)
            if pos_key in seen_pos:
                continue
            seen_pos.add(pos_key)
            if gt_raw == "1/1":
                hom_alt_sites.append((cols[0], pos, ref, alt))
            else:
                het_sites.append((cols[0], pos, ref, alt))

    selected: list[tuple[str, int, str, str]] = []
    if hom_alt_sites:
        step = max(1, len(hom_alt_sites) // max_sites)
        selected.extend(hom_alt_sites[::step][:max_sites])
    if len(selected) < min(40, max_sites) and het_sites:
        need = max_sites - len(selected)
        step = max(1, len(het_sites) // max(1, need))
        selected.extend(het_sites[::step][:need])
    # Preserve reference .fai contig order so bcftools mpileup (-R) and call (-T) stay synchronized.
    fai_path = Path(f"{ref_fa}.fai")
    contig_rank: dict[str, int] = {}
    if fai_path.is_file():
        for idx, row in enumerate(fai_path.read_text(encoding="utf-8").splitlines()):
            if row.strip():
                contig_rank[row.split("\t", 1)[0]] = idx
    selected.sort(key=lambda s: (contig_rank.get(s[0], len(contig_rank)), s[0], s[1]))
    if not selected:
        return {"selected_sites": 0, "hom_alt_sites": 0, "called_rna_sites": 0, "vcf_path": None}

    out_path = Path(out_vcf)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if scratch_dir is not None:
        tmp_ctx = None
        work_dir = Path(scratch_dir)
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="magnetar_rna_fp_")
        work_dir = Path(tmp_ctx.name)
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        bed_path = work_dir / "rna_fp_targets.bed"
        tsv_raw = work_dir / "rna_fp_targets.tsv"
        tsv_gz = work_dir / "rna_fp_targets.tsv.gz"
        bed_path.write_text(
            "".join(f"{c}\t{p - 1}\t{p}\n" for c, p, _, _ in selected),
            encoding="utf-8",
        )
        tsv_raw.write_text(
            "".join(f"{c}\t{p}\t{r},{a}\n" for c, p, r, a in selected),
            encoding="utf-8",
        )
        run("bgzip", "-f", tsv_raw)
        run("tabix", "-f", "-s", "1", "-b", "2", "-e", "2", tsv_gz)
        eff_threads = str(max(1, int(threads)))
        mpileup_cmd = [
            "bcftools", "mpileup",
            "--threads", eff_threads,
            "-B", "-I",
            "--max-BQ", "30",
            "-d", "250",
            "-R", str(bed_path),
            "-f", str(ref_fa),
            "-q", "20", "-Q", "15",
            "-a", "FORMAT/DP",
            "-Ou", str(rna_bam),
        ]
        call_cmd = [
            "bcftools", "call",
            "--threads", eff_threads,
            "-m", "-C", "alleles",
            "-T", str(tsv_gz),
            "-Ou",
        ]
        view_cmd = [
            "bcftools", "view",
            "--threads", eff_threads,
            "-i", f"FORMAT/DP>={int(min_dp)}",
            "-Oz", "-o", str(out_path),
        ]
        p1 = subprocess.Popen(mpileup_cmd, stdout=subprocess.PIPE)
        p2 = subprocess.Popen(call_cmd, stdin=p1.stdout, stdout=subprocess.PIPE)
        assert p1.stdout is not None
        p1.stdout.close()
        p3 = subprocess.Popen(view_cmd, stdin=p2.stdout)
        assert p2.stdout is not None
        p2.stdout.close()
        rc3, rc2, rc1 = p3.wait(), p2.wait(), p1.wait()
        if rc1 != 0 or rc2 != 0 or rc3 != 0:
            raise RuntimeError(f"RNA fingerprint genotyping pipeline failed (rc={rc1},{rc2},{rc3})")
        run("tabix", "-f", "-p", "vcf", out_path)
        called_n = int(subprocess.check_output(["bcftools", "index", "-n", str(out_path)], text=True).strip() or "0")
        return {
            "selected_sites": len(selected),
            "hom_alt_sites": min(len(hom_alt_sites), len(selected)),
            "called_rna_sites": called_n,
            "vcf_path": str(out_path),
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def evaluate_ranking_audit(
    audit: dict,
    *,
    vaxrank_dir: str = "vaxrank",
    expected_cancer_type: str | None = None,
    loh_excluded_alleles: tuple[str, ...] = (),
    loh_dir: str | None = None,
    expected_min_peptides: int | None = None,
    expected_min_predicted_peptides: int | None = None,
    subset_contigs: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """Evaluate machine-checkable clinical correctness gates on Vaxrank and Sleuth outputs (#140, #268, #272).

    Verifies non-empty primary ranking tables, explicit HLA-LOH masking provenance (when LOH
    alleles are masked), paired DNA/RNA donor fingerprinting and holistic Sleuth QC, and
    vaccine design deliverables. Optional benchmark control-peptide thresholds are only
    enforced when explicitly passed by a caller.
    """
    checks: dict[str, dict] = {}
    failed_gates: list[str] = []
    subset_scope = tuple(str(c) for c in (subset_contigs or ()) if str(c).strip())
    primary_prefix = vaxrank_dir.strip("/")
    epitopes_audit_key = (
        f"{primary_prefix}/epitopes.parquet"
        if f"{primary_prefix}/epitopes.parquet" in audit
        else f"{primary_prefix}/epitopes.tsv"
    )
    primary_tables = (
        f"{primary_prefix}/ranked.csv",
        f"{primary_prefix}/isovar.csv",
        epitopes_audit_key,
    )

    def _rec(name: str, ok: bool, detail: str) -> None:
        checks[name] = {"passed": ok, "detail": detail}
        if not ok:
            failed_gates.append(name)

    for tbl_key in primary_tables:
        tbl = audit.get(tbl_key) or {}
        row_count = int(tbl.get("rows", 0))
        gate_prefix = "subset_nonempty" if subset_scope else "nonempty"
        _rec(
            f"{gate_prefix}:{tbl_key}",
            row_count > 0,
            (
                f"subset {list(subset_scope)} produced {row_count} row(s)"
                if subset_scope
                else f"produced {row_count} row(s)"
            ),
        )

    if not subset_scope and expected_min_peptides is not None:
        ctrl_tables = list(primary_tables)
        if loh_dir:
            ctrl_tables.append(f"{loh_dir.strip('/')}/ranked.csv")
        for tbl_key in ctrl_tables:
            tbl = audit.get(tbl_key) or {}
            found = tbl.get("peptides") or []
            ok = len(found) >= expected_min_peptides
            _rec(
                f"control_recovery:{tbl_key}",
                ok,
                f"recovered {len(found)}/{expected_min_peptides} required controls ({found})",
            )
    if not subset_scope and expected_min_predicted_peptides is not None:
        iso_key = f"{primary_prefix}/isovar.csv"
        iso = audit.get(iso_key) or {}
        pred_found = iso.get("predicted_effect_peptides") or []
        _rec(
            f"predicted_effect_controls:{iso_key}",
            len(pred_found) >= expected_min_predicted_peptides,
            f"recovered {len(pred_found)}/{expected_min_predicted_peptides} predicted controls ({pred_found})",
        )

    loh_target_prefix = (loh_dir or primary_prefix).strip("/")
    loh_ranked_key = f"{loh_target_prefix}/ranked.csv"
    loh_report_key = f"{loh_target_prefix}/tumor_board_report.yaml"
    loh_ranked = audit.get(loh_ranked_key) or {}
    loh_report = audit.get(loh_report_key) or {}
    report_masked = set(loh_ranked.get("masked_alleles") or ()) | set(loh_report.get("masked_alleles") or ())
    has_loh_report_anomalies = bool(
        loh_report.get("unmasked_excluded_allele_leaks")
        or loh_report.get("masked_positive_score_leaks")
        or int(loh_report.get("missing_mask_reason_count", 0)) > 0
    )
    if loh_excluded_alleles or report_masked or has_loh_report_anomalies:
        loh_active = set(loh_ranked.get("observed_alleles") or ()) | set(
            loh_report.get("active_alleles") or loh_report.get("observed_alleles") or ()
        )
        leaked = sorted(
            {a for a in loh_excluded_alleles if a in loh_active}
            | set(loh_report.get("unmasked_excluded_allele_leaks") or ())
            | set(loh_report.get("masked_positive_score_leaks") or ())
        )
        missing_masked = (
            sorted(a for a in loh_excluded_alleles if a not in report_masked)
            if loh_excluded_alleles and (loh_report or loh_ranked.get("masked_alleles") is not None)
            else []
        )
        missing_reasons = int(loh_report.get("missing_mask_reason_count", 0))
        has_provenance = bool(loh_active) or bool(report_masked)
        if not has_provenance:
            loh_ok = False
            loh_detail = f"missing allele provenance in {loh_report_key} and {loh_ranked_key}"
        elif loh_report and not loh_report.get("explicit_mask_fields_present", False) and int(loh_report.get("candidate_count", 0)) > 0:
            loh_ok = False
            loh_detail = f"{loh_report_key} lacks explicit per-epitope masked/mask_reason fields"
        elif leaked:
            loh_ok = False
            loh_detail = f"excluded alleles leaked={leaked}"
        elif missing_reasons > 0:
            loh_ok = False
            loh_detail = f"{missing_reasons} masked epitope(s) missing explicit mask_reason"
        elif missing_masked:
            loh_ok = False
            loh_detail = f"excluded alleles missing from masked_alleles={missing_masked}"
        else:
            loh_ok = True
            loh_detail = (
                f"excluded alleles explicitly masked={sorted(report_masked)} and absent from "
                f"{len(loh_active)} active allele(s)"
            )
        _rec(
            f"loh_excluded_alleles_absent:{loh_ranked_key}",
            loh_ok,
            loh_detail,
        )

    sleuth_verdict = audit.get("final")
    sleuth_checks = audit.get("sleuth_checks") or {}
    rna_check = sleuth_checks.get("rna_expression") or {}
    swap_check = sleuth_checks.get("sample_swap") or {}
    driver_check = sleuth_checks.get("somatic_drivers") or {}
    inferred_ct = rna_check.get("inferred_cancer_type")
    rna_status = rna_check.get("status", "skipped")
    identity_status = swap_check.get("status", "skipped")
    driver_status = driver_check.get("status", "skipped")
    sleuth_alerts = [
        f for f in (audit.get("sleuth_findings") or ())
        if isinstance(f, dict) and f.get("severity") == "ALERT"
    ]
    sleuth_failures: list[str] = []
    if subset_scope:
        if identity_status != "passed":
            sleuth_failures.append(f"sample_swap status={identity_status!r} != 'passed'")
        swap_alerts = [
            f
            for f in sleuth_alerts
            if str(f.get("category") or f.get("check") or f.get("code") or "").lower().find("swap") >= 0
            or str(f.get("category") or f.get("check") or "").lower().find("identity") >= 0
        ]
        if swap_alerts:
            sleuth_failures.append(f"{len(swap_alerts)} sample identity ALERT finding(s)")
    else:
        if sleuth_verdict not in ("PASS", "WARN"):
            sleuth_failures.append(f"verdict={sleuth_verdict!r} not in ('PASS', 'WARN')")
        if rna_status not in ("passed", "warn"):
            sleuth_failures.append(f"rna_expression status={rna_status!r}")
        if expected_cancer_type and inferred_ct != expected_cancer_type:
            sleuth_failures.append(
                f"inferred_cancer_type={inferred_ct!r} != expected {expected_cancer_type!r}"
            )
        if identity_status != "passed":
            sleuth_failures.append(f"sample_swap status={identity_status!r} != 'passed'")
        if driver_status not in ("passed", "warn"):
            sleuth_failures.append(f"somatic_drivers status={driver_status!r}")
        if sleuth_alerts:
            sleuth_failures.append(f"{len(sleuth_alerts)} ALERT finding(s)")
    sleuth_ok = len(sleuth_failures) == 0
    checks["sleuth_qc"] = {
        "passed": sleuth_ok,
        "scope": "subset_contigs" if subset_scope else "whole_genome",
        "verdict": sleuth_verdict,
        "rna_expression_status": rna_status,
        "inferred_cancer_type": inferred_ct,
        "paired_identity_status": identity_status,
        "somatic_drivers_status": driver_status,
        "detail": (
            (
                f"subset {list(subset_scope)}: paired_identity={identity_status}"
                if subset_scope
                else f"verdict={sleuth_verdict}, cancer_type={inferred_ct}, paired_identity={identity_status}"
            )
            if sleuth_ok
            else "; ".join(sleuth_failures)
        ),
    }
    if not sleuth_ok:
        failed_gates.append("sleuth_qc")

    design_audit = audit.get("vaccine_design")
    if isinstance(design_audit, dict):
        missing_design = list(design_audit.get("missing_or_empty") or ())
        design_ok = bool(design_audit.get("verified")) and not missing_design
        _rec(
            f"vaccine_design_deliverables:{primary_prefix}",
            design_ok,
            (
                f"verified {len(design_audit.get('files') or ())} vaccine design deliverable(s)"
                if design_ok
                else f"missing or empty vaccine design deliverable(s): {missing_design}"
            ),
        )

    cn_audit = audit.get("copy_number_loh")
    if isinstance(cn_audit, dict) and cn_audit.get("status") != "unavailable":
        cn_purity = cn_audit.get("purity")
        cn_ploidy = cn_audit.get("ploidy")
        cn_segs_n = int(cn_audit.get("num_segments", 0) or 0)
        cn_ok = (
            isinstance(cn_purity, (int, float))
            and 0.0 < float(cn_purity) <= 1.0
            and isinstance(cn_ploidy, (int, float))
            and 1.0 <= float(cn_ploidy) <= 8.0
            and cn_segs_n > 0
        )
        _rec(
            "copy_number_sanity",
            cn_ok,
            (
                f"purity={cn_purity}, ploidy={cn_ploidy}, segments={cn_segs_n}, sex={cn_audit.get('inferred_sex', 'unknown')}"
                if cn_ok
                else f"invalid CN profile (purity={cn_purity}, ploidy={cn_ploidy}, segments={cn_segs_n})"
            ),
        )

    clone_audit = audit.get("parakeet_clonality")
    if isinstance(clone_audit, dict) and clone_audit.get("status") != "skipped":
        fit_health = clone_audit.get("fit_health")
        if isinstance(fit_health, dict):
            clone_ok = bool(fit_health.get("healthy"))
            clone_issues = fit_health.get("issues") or []
            _rec(
                "parakeet_clonality_health",
                clone_ok,
                (
                    f"active_clusters={clone_audit.get('active_clusters')}, "
                    f"median_assignment_prob={fit_health.get('median_assignment_prob')}"
                    if clone_ok
                    else f"unhealthy clonality fit: {clone_issues}"
                ),
            )

    result: dict[str, Any] = {
        "passed": len(failed_gates) == 0,
        "scope": "subset_contigs" if subset_scope else "whole_genome",
        "failed_gates": failed_gates,
        "checks": checks,
    }
    if subset_scope:
        result["subset_contigs"] = list(subset_scope)
    return result


def filter_for_evidence(out):
    from magnetar.postprocess import prefilter_germline_near_somatic

    coding_bed_info = build_coding_bed_only("genes.gtf", ref_fai="ref.fa.fai", out_bed="coding.bed")
    coding = out / "coding.vcf.gz"
    context = out / "germline-context.vcf"

    def _extract_coding_somatic():
        run("bcftools", "view", "--threads", 4, "-R", "coding.bed", "-Oz", "--write-index=tbi", "-o", coding, "somatic.vcf.gz")
        if not Path(f"{coding}.tbi").is_file():
            run("tabix", "-p", "vcf", coding)

    def _extract_coding_normal():
        run("bcftools", "view", "--threads", 4, "-R", "coding.bed", "-f", "PASS", "-Oz", "-o", "coding-normal.vcf.gz", "phased.vcf.gz")

    parallel(_extract_coding_somatic, _extract_coding_normal)
    # Reuse SHA-256 verified prebaked genes_spans.bed when available (#163, #220); otherwise
    # fall back to genes.gtf so long-intron phased exons in mutated genes retain germline context (#131).
    prebaked_gene_spans = resolve_prebaked_gene_spans_bed("genes.gtf")
    gtf_path = Path("genes.gtf") if Path("genes.gtf").is_file() else None
    prefilter_germline_near_somatic(
        "coding-normal.vcf.gz",
        coding,
        context,
        annotation_gtf=None if prebaked_gene_spans is not None else gtf_path,
        gene_spans_bed=prebaked_gene_spans,
        pad_bp=10000,
    )
    coding_bed_info = {
        **coding_bed_info,
        "gene_spans_bed_reused": prebaked_gene_spans is not None,
        "gene_spans_bed_source": str(prebaked_gene_spans) if prebaked_gene_spans is not None else None,
    }
    if not int(subprocess.check_output(["bcftools", "index", "-n", coding])):
        raise RuntimeError("No coding somatic variants")
    return coding_bed_info


def rna_args(
    coding,
    context,
    *,
    hla_alleles: Sequence[str] | str,
    genome_build: str = "GRCh38",
    tumor_purity: float | None = None,
    purity_evidence: str | Path | None = None,
    cn_segments: str | Path | None = None,
    clonality_input: str | Path | None = None,
    rna_bam: str | Path = "rna.bam",
    extra_vcfs: tuple[str | Path, ...] = (),
    input_manifest: str | Path | None = None,
):
    if isinstance(hla_alleles, str):
        alleles = tuple(tok.strip() for tok in hla_alleles.split(",") if tok.strip())
    else:
        alleles = tuple(str(tok).strip() for tok in hla_alleles if str(tok).strip())
    if not alleles:
        raise ValueError("hla_alleles must be provided for Vaxrank scoring")
    vcf_args: list[object] = ["--vcf", coding]
    for extra in extra_vcfs:
        vcf_args.extend(["--vcf", extra])
    manifest_args: list[object] = ["--input-manifest", str(input_manifest)] if input_manifest is not None else []
    # Vaxrank treats --tumor-purity and --purity-evidence as mutually exclusive.
    if tumor_purity is not None:
        purity_args: list[object] = ["--tumor-purity", str(tumor_purity)]
    elif purity_evidence is not None:
        purity_args = ["--purity-evidence", str(purity_evidence)]
    else:
        purity_args = []
    cn_args: list[object] = ["--cn-segments", str(cn_segments)] if cn_segments is not None else []
    clone_args: list[object] = ["--clonality-input", str(clonality_input)] if clonality_input is not None else []
    return [
        *vcf_args,
        *manifest_args,
        "--germline-vcf",
        context,
        "--genome-fasta",
        "ref.fa",
        "--bam",
        str(rna_bam),
        "--gene-expression",
        "expression.tsv",
        "--reference-fallback",
        "always",
        "--mhc-predictor",
        "mhcflurry",
        "--mhc-alleles",
        ",".join(alleles),
        *purity_args,
        *cn_args,
        *clone_args,
        "--genome",
        genome_build,
    ]


def load_and_validate_shard_cn_bins(
    cn_bin_files: list[Path],
    *,
    expected_chroms: list[str] | None = None,
    genome_build: str = "GRCh38",
    require_chr6p_mhc: bool = True,
) -> tuple[list, dict]:
    """Load per-shard CN bins and validate completeness, resolution, and chr6p coverage (#137)."""
    from magnetar.tumor_profiler import DepthBin, validate_cn_depth_bins

    depth_bins: list[DepthBin] = []
    shard_errors: list[str] = []
    declared_chroms: list[str] = []
    for bf in cn_bin_files:
        raw = json.loads(bf.read_text())
        if isinstance(raw, dict):
            st = raw.get("status")
            sid = raw.get("shard_id", bf.name)
            if st == "error":
                shard_errors.append(f"{sid}: {raw.get('error', 'extraction_failed')}")
                continue
            if st == "empty":
                shard_errors.append(f"{sid}: empty_shard_bins")
            declared_chroms.extend(raw.get("expected_chroms") or ())
            rows = raw.get("bins") or []
        elif isinstance(raw, list):
            if not raw:
                shard_errors.append(f"{bf.name}: empty_shard_bins")
            rows = raw
        else:
            shard_errors.append(f"{bf.name}: invalid_cn_payload")
            continue
        for row in rows:
            depth_bins.append(DepthBin(**row))

    exp_c = expected_chroms or (sorted(set(declared_chroms)) if declared_chroms else None)
    val = validate_cn_depth_bins(
        depth_bins,
        expected_chroms=exp_c,
        max_bin_size_bp=2_000_000,
        require_chr6p_mhc=require_chr6p_mhc,
        genome_build=genome_build,
    )
    all_issues = [*shard_errors, *val["issues"]]
    val["shard_files"] = len(cn_bin_files)
    val["shard_errors"] = shard_errors
    val["issues"] = all_issues
    val["valid"] = len(all_issues) == 0 and len(depth_bins) > 0
    return depth_bins, val


def load_shard_hla_dna_allele_counts(cn_bin_files: list[Path]) -> tuple[dict[str, int] | None, dict[str, int] | None]:
    """Merge allele-specific HLA tumor and normal DNA read counts emitted on the chr6 shard (#289)."""
    tumor_counts: dict[str, int] = {}
    normal_counts: dict[str, int] = {}
    for bf in cn_bin_files:
        try:
            raw = json.loads(bf.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, dict):
            continue
        hla_block = raw.get("hla_dna_allele_counts")
        if not isinstance(hla_block, dict):
            continue
        for allele, cnt in (hla_block.get("tumor") or {}).items():
            tumor_counts[str(allele)] = tumor_counts.get(str(allele), 0) + int(cnt)
        for allele, cnt in (hla_block.get("normal") or {}).items():
            normal_counts[str(allele)] = normal_counts.get(str(allele), 0) + int(cnt)
    return (tumor_counts or None), (normal_counts or None)


def measure_hla_rna_allele_counts(
    typed_alleles: tuple[str, ...],
    *,
    rna_bam: str | Path = "rna.bam",
    reference_fasta: str | Path = "ref.fa",
    genome_build: str = "GRCh38",
    threads: int = 4,
) -> dict[str, int] | None:
    """Measure allele-specific HLA RNA expression counts from ``rna.bam`` using IMGT/HLA FASTA (#289)."""
    from magnetar.tumor_profiler import count_hla_allele_reads_from_bam, discover_imgt_hla_fasta

    if not typed_alleles or not Path(rna_bam).is_file():
        return None
    hla_fa = discover_imgt_hla_fasta()
    if hla_fa is None:
        return None
    counts = count_hla_allele_reads_from_bam(
        rna_bam,
        typed_alleles,
        hla_fa,
        genome_build=genome_build,
        reference_fasta=reference_fasta if Path(reference_fasta).is_file() else None,
        threads=threads,
    )
    return counts or None


def build_ranking_contract(
    *,
    coding_vcf: str | Path,
    germline_context_vcf: str | Path,
    rna_bam: str | Path,
    expression_tsv: str | Path,
    include_sv_fusion_candidates: bool = False,
    sv_vcf: str | Path | None = None,
    sanitized_sv_vcf: str | Path | None = None,
    sv_passed_to_vaxrank: bool | None = None,
    sv_record_count: int | None = None,
    sv_rewritten_count: int | None = None,
    fusions_bed: str | Path | None = None,
    translated_fusions_tsv: str | Path | None = None,
    fusion_reconciliation_path: str | Path | None = None,
    translated_fusion_count: int | None = None,
    dna_rna_concordant_count: int | None = None,
    deduplicated_dna_sv_count: int | None = None,
    fusions_ranked: bool = False,
    cn_measured: bool = False,
    cn_segments_passed_to_vaxrank: bool = False,
    clonality_passed_to_vaxrank: bool = False,
    purity_evidence_passed_to_vaxrank: bool = False,
    hla_alleles: Sequence[str] = (),
    hla_typing_source: str = "manifest",
    tumor_purity: float | None = None,
) -> dict:
    """Emit the explicit versioned ranking candidate & evidence contract (#129, #221)."""
    candidate_sources: list[dict] = [
        {"kind": "coding_small_variants", "path": str(coding_vcf), "ranked": True},
        {"kind": "phased_germline_context", "path": str(germline_context_vcf), "ranked": True},
        {"kind": "rna_alignment", "path": str(rna_bam), "ranked": True},
        {"kind": "gene_expression", "path": str(expression_tsv), "ranked": True},
    ]
    unranked: list[dict] = []
    sanitized_exists = bool(sanitized_sv_vcf and Path(sanitized_sv_vcf).is_file())
    if sv_passed_to_vaxrank is None:
        sv_included = bool(
            include_sv_fusion_candidates
            and sanitized_exists
            and (sv_record_count is None or sv_record_count > 0)
        )
    else:
        sv_included = bool(include_sv_fusion_candidates and sanitized_exists and sv_passed_to_vaxrank)
    if sv_included:
        sv_entry: dict = {
            "kind": "somatic_sv",
            "path": str(sanitized_sv_vcf),
            "ranked": True,
            "passed_to_vaxrank": True,
        }
        if sv_record_count is not None:
            sv_entry["delivered_record_count"] = int(sv_record_count)
        if sv_rewritten_count is not None:
            sv_entry["rewritten_record_count"] = int(sv_rewritten_count)
        candidate_sources.append(sv_entry)
    elif sv_vcf and Path(sv_vcf).is_file():
        if not include_sv_fusion_candidates:
            reason = "coding_small_variants_baseline_scope"
        elif sv_record_count == 0:
            reason = "zero_sv_records_omitted_from_vaxrank_argv"
        elif sv_passed_to_vaxrank is False:
            reason = "sv_not_passed_to_vaxrank_argv"
        else:
            reason = "sv_sanitization_unavailable"
        unranked_entry: dict = {
            "kind": "somatic_sv",
            "path": str(sv_vcf),
            "ranked": False,
            "passed_to_vaxrank": False,
            "reason": reason,
        }
        if sv_record_count is not None:
            unranked_entry["delivered_record_count"] = int(sv_record_count)
        unranked.append(unranked_entry)
    if fusions_bed and Path(fusions_bed).is_file():
        if include_sv_fusion_candidates and fusions_ranked and translated_fusions_tsv and Path(translated_fusions_tsv).is_file():
            fus_entry: dict = {
                "kind": "rna_fusions",
                "path": str(translated_fusions_tsv),
                "breakpoint_source": str(fusions_bed),
                "ranked": True,
                "passed_to_vaxrank": True,
            }
            if fusion_reconciliation_path:
                fus_entry["reconciliation_report"] = str(fusion_reconciliation_path)
            if translated_fusion_count is not None:
                fus_entry["translated_fusion_count"] = int(translated_fusion_count)
            if dna_rna_concordant_count is not None:
                fus_entry["dna_rna_concordant_count"] = int(dna_rna_concordant_count)
            if deduplicated_dna_sv_count is not None:
                fus_entry["deduplicated_dna_sv_count"] = int(deduplicated_dna_sv_count)
            candidate_sources.append(fus_entry)
        elif include_sv_fusion_candidates and fusions_ranked:
            candidate_sources.append({
                "kind": "rna_fusions",
                "path": str(fusions_bed),
                "ranked": True,
            })
        else:
            if not include_sv_fusion_candidates:
                fus_reason = "coding_small_variants_baseline_scope"
            elif translated_fusion_count == 0:
                fus_reason = "zero_translatable_fusions_from_pbfusion"
            else:
                fus_reason = "pbfusion_breakpoint_bed_lacks_translated_sequences"
            unranked_fus: dict = {
                "kind": "rna_fusions",
                "path": str(fusions_bed),
                "ranked": False,
                "passed_to_vaxrank": False,
                "reason": fus_reason,
            }
            if fusion_reconciliation_path:
                unranked_fus["reconciliation_report"] = str(fusion_reconciliation_path)
            if translated_fusion_count is not None:
                unranked_fus["translated_fusion_count"] = int(translated_fusion_count)
            unranked.append(unranked_fus)
    if sv_included and fusions_ranked:
        scope = "comprehensive_small_variant_sv_fusion"
    elif sv_included:
        scope = "small_variants_and_sv"
    elif fusions_ranked:
        scope = "small_variants_and_fusions"
    else:
        scope = "coding_small_variants_baseline"
    return {
        "schema": "magnetar.ranking_contract.v1",
        "scope": scope,
        "candidate_sources": candidate_sources,
        "unranked_evidence_artifacts": unranked,
        "hla_evidence_source": {
            "alleles": [str(a).strip() for a in hla_alleles if str(a).strip()],
            "typing_source": hla_typing_source,
            "measured_cn_loh_available": cn_measured,
        },
        "purity_evidence_source": {
            "vaxrank_cli_parameter": tumor_purity,
            "vaxrank_cli_basis": (
                "manifest_tumor_purity"
                if tumor_purity is not None
                else ("parakeet_purity_evidence" if purity_evidence_passed_to_vaxrank else "default")
            ),
            "measured_cn_purity_available": cn_measured,
            "cn_segments_passed_to_vaxrank": cn_segments_passed_to_vaxrank,
            "clonality_passed_to_vaxrank": clonality_passed_to_vaxrank,
            "purity_evidence_passed_to_vaxrank": purity_evidence_passed_to_vaxrank,
        },
    }


def verify_stage_publication_outputs(
    out: Path,
    *,
    role: str,
    required_files: list[str] | tuple[str, ...],
    metrics_payload: dict | None = None,
    budget_bytes: int | None = None,
) -> dict:
    """Verify all promised stage deliverables exist and total published size (including metrics) fits budget (#174)."""
    max_bytes = budget_bytes if budget_bytes is not None else ((180 if fused_role_key(role) in ("normal", "tumor", "rna") else 10) << 30)
    missing_or_empty = [
        name for name in required_files if not (out / name).is_file() or not (out / name).stat().st_size
    ]
    if missing_or_empty:
        raise RuntimeError(f"Missing or empty required publication output(s) for {role}: {', '.join(missing_or_empty)}")
    from magnetar.yaml_io import dumps_yaml

    existing_bytes = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    metrics_bytes = 0
    if metrics_payload is not None and not (out / "metrics.yaml").is_file():
        metrics_bytes = len(dumps_yaml(metrics_payload).encode("utf-8"))
    total_bytes = existing_bytes + metrics_bytes
    if total_bytes > max_bytes:
        raise ValueError(
            f"Output for {role} exceeds the per-stage publication budget "
            f"({total_bytes} bytes including metrics > {max_bytes} bytes limit)"
        )
    return {"total_bytes": total_bytes, "max_bytes": max_bytes, "verified_files": list(required_files)}


def source_id(config, bindings):
    # Immutable identities of all input files, before allele-specific scoring.
    pctx = resolve_patient_context(config)
    sources = {
        k: [v["version"], v["sha256"]] for k, v in bindings.items()
        if k != "rna-evidence.bin"
    }
    args = rna_args(
        "coding.vcf.gz",
        "germline-context.vcf",
        hla_alleles=pctx["hla_alleles"],
        genome_build=pctx["genome_build"],
        tumor_purity=pctx["tumor_purity"],
    )
    pos = args.index("--mhc-alleles")
    schema = {"files": sources, "references": config["inputs"], "pins": config["pins"],
              "parameters": args[:pos] + args[pos + 2:]}
    return hashlib.sha256(json.dumps(schema, sort_keys=True).encode()).hexdigest()


def extract(out, config, bindings):
    pctx = resolve_patient_context(config)
    filter_for_evidence(out)
    sources = source_id(config, bindings)
    args = rna_args(
        out / "coding.vcf.gz",
        out / "germline-context.vcf",
        hla_alleles=pctx["hla_alleles"],
        genome_build=pctx["genome_build"],
        tumor_purity=pctx["tumor_purity"],
    )
    run(
        sys.executable, BASE / "pins.py", "extract", out, "", sources, out / "extraction.json",
        *args, "--output-csv", "ranking.csv", "--output-isovar-csv", "isovar.csv", "--force-overwrite",
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "4"},
    )
    with (out / "rna-evidence.bin").open("rb") as stream:
        digest = "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "sha256": digest, "sources": sources,
        "rna": {k: bindings[k]["sha256"] for k in ("rna.bam", "rna.bam.bai", "expression.tsv")},
        "ref": config["inputs"]["ref"],
        **json.loads((out / "extraction.json").read_text()),
    }


def rank(out, config, bindings):
    from magnetar.sleuth import run_holistic_sleuth

    pctx = resolve_patient_context(config)
    trusted = bindings["rna-evidence.bin"]["transport"]
    if trusted["ref"] != config["inputs"]["ref"] or any(
        bindings[k]["sha256"] != trusted["rna"][k] for k in ("rna.bam", "rna.bam.bai", "expression.tsv")
    ):
        raise ValueError("RNA or reference changed between extraction and scoring")
    coding = Path("coding.vcf.gz")
    context = Path("germline-context.vcf")
    for path in (coding, context, Path("coding.vcf.gz.tbi")):
        shutil.copyfile(path, out / path.name)

    def score(device):
        folder = out / "vaxrank"
        folder.mkdir()
        args = [
            sys.executable, BASE / "pins.py", "score", Path.cwd(), trusted["sha256"], trusted["sources"],
            folder / "evidence.json",
            *rna_args(
                coding,
                context,
                hla_alleles=pctx["hla_alleles"],
                genome_build=pctx["genome_build"],
                tumor_purity=pctx["tumor_purity"],
            ),
            "--output-dir",
            folder,
            "--output-patient-id",
            pctx["patient_id"],
            "--output-csv",
            folder / "ranked.csv",
            "--output-isovar-csv",
            folder / "isovar.csv",
            "--output-tumor-board-dossier",
            folder / "dossier.json",
            "--output-epitopes",
            folder / "epitopes.tsv",
            "--output-antigens",
            folder / "antigens.json",
            "--output-neoepitope-report",
            folder / "neoepitopes.csv",
            "--output-passing-variants-csv",
            folder / "passing.csv",
            "--output-ascii-report",
            folder / "report.txt",
            "--output-json-file",
            folder / "report.json",
            "--mrna-no-optimize-linkers",
            "--force-overwrite",
        ]
        run(*args, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(device), "OMP_NUM_THREADS": "4"})

    tasks = {"vaxrank": Task(lambda gpu: score(gpu), cpu=8, ram=32, scratch=12, vram=8)}
    run_batch(out, config, tasks, gpu=True)
    info = json.loads((out / "vaxrank" / "evidence.json").read_text())
    if any(info[field] != trusted[field] for field in ("key", "count", "bytes")):
        raise ValueError("Ranking pass did not use the verified evidence")
    audit: dict[str, Any] = {}
    for name in (
        "vaxrank/ranked.csv",
        "vaxrank/isovar.csv",
        "vaxrank/epitopes.tsv",
    ):
        table = out / name
        with table.open(newline="") as handle:
            audit[name] = audit_table(handle, table.name)
        if name.endswith(".tsv"):
            with table.open("rb") as source, gzip.open(str(table) + ".gz", "wb", compresslevel=1) as compressed:
                shutil.copyfileobj(source, compressed)
            table.unlink()
    for stage in ("early", "final"):
        result = run_holistic_sleuth(
            sample=pctx["patient_id"],
            annotated_cancer_type=pctx["cancer_type"],
            specimen_type=pctx["specimen_type"],
            normal_specimen_type=pctx["normal_specimen_type"],
            gene_expression_tsv="expression.tsv",
            output_dir=out / stage,
            assay_somatic_vcfs={"pacbio": coding} if stage == "final" else None,
        )
        audit[stage] = result.verdict
    try:
        from magnetar.parakeet_clonality import ParakeetClonalityConfig, run_parakeet_clonality_fit
        from magnetar.tumor_profiler import (
            TumorProfilerConfig,
            build_clonality_matrix_from_somatic_vcf,
            profile_copy_number_and_loh,
            profile_hla_and_apm,
        )

        prof_dir = out / "tumor_profile"
        cn_bin_files = sorted(Path.cwd().glob("cn_bins_shard_*.json"))
        depth_bins, cn_val = load_and_validate_shard_cn_bins(cn_bin_files, genome_build=pctx["genome_build"])
        cn_result = None
        if cn_val["valid"]:
            cn_result = profile_copy_number_and_loh(
                depth_bins,
                patient_id=pctx["patient_id"],
                specimen_id=pctx["specimen_id"],
                genome_build=pctx["genome_build"],
                config=TumorProfilerConfig(),
                output_dir=prof_dir,
            )
            audit["copy_number_loh"] = {**cn_result.to_dict(), "validation": cn_val}
        else:
            audit["copy_number_loh"] = {"status": "unavailable", "validation": cn_val}
        typed_hla_alleles = pctx["hla_alleles"]
        hla_dna_counts, normal_hla_dna_counts = load_shard_hla_dna_allele_counts(cn_bin_files)
        hla_rna_counts = measure_hla_rna_allele_counts(
            typed_hla_alleles,
            genome_build=pctx["genome_build"],
            threads=min(8, max(2, (os.cpu_count() or 8) // 4)),
        )
        hla_prof = profile_hla_and_apm(
            patient_id=pctx["patient_id"],
            copy_number=cn_result,
            genome_build=pctx["genome_build"],
            typed_alleles=typed_hla_alleles,
            typing_source=pctx["hla_typing_source"],
            hla_dna_allele_counts=hla_dna_counts,
            normal_dna_allele_counts=normal_hla_dna_counts,
            hla_rna_allele_counts=hla_rna_counts,
            somatic_vcf="somatic.vcf.gz",
            gene_expression_tsv="expression.tsv",
            output_dir=prof_dir,
        )
        audit["hla_apm_somatic_variants"] = len(hla_prof.somatic_variants)
        audit["hla_apm_genes_expressed"] = len(hla_prof.apm_gene_tpm)
        audit["hla_apm_summary"] = {
            "cn_evidence_available": hla_prof.cn_evidence_available,
            "chr6p_mhc_loh": hla_prof.chr6p_mhc_loh,
            "b2m_loh": hla_prof.b2m_loh,
            "loh_alleles": list(hla_prof.loh_alleles),
            "retained_alleles": list(hla_prof.retained_alleles),
            "unassessed_alleles": list(hla_prof.unassessed_alleles),
            "allele_statuses": [a.to_dict() for a in hla_prof.allele_statuses],
            "apm_gene_tpm": dict(hla_prof.apm_gene_tpm),
            "somatic_variants": [v.to_dict() for v in hla_prof.somatic_variants],
        }
        if cn_result is not None:
            clone_mat = build_clonality_matrix_from_somatic_vcf(
                "somatic.vcf.gz",
                patient_id=pctx["patient_id"],
                sample_id=pctx["specimen_id"],
                copy_number=cn_result,
                genome_build=pctx["genome_build"],
                max_snvs=2500,
            )
            if clone_mat is not None:
                clone_res = run_parakeet_clonality_fit(
                    clone_mat,
                    config=ParakeetClonalityConfig(num_clusters=8, num_restarts=5, num_grid_points=50),
                    output_dir=prof_dir,
                    export_vaxrank=True,
                )
                audit["parakeet_clonality"] = {
                    "backend_used": clone_res.backend_used,
                    "active_clusters": clone_res.active_clusters,
                    "wall_seconds": clone_res.wall_seconds,
                    "elbo": clone_res.elbo,
                    "fit_health": clone_res.provenance.get("fit_health"),
                    "callable_site_summary": clone_mat.callable_site_summary,
                    "exclusion_counts_by_reason": clone_mat.exclusion_counts_by_reason,
                }
        else:
            audit["parakeet_clonality"] = {"status": "skipped", "reason": "copy_number_unavailable"}
    except Exception as exc:  # noqa: BLE001
        audit["tumor_profile_note"] = f"{type(exc).__name__}: {exc}"
    from magnetar.yaml_io import write_yaml

    write_yaml(audit, out / "audit.yaml")
    return audit["vaxrank/ranked.csv"]["rows"]


def build_sidecar_phasing_windows_bed(
    sidecar_bam: str | Path,
    out_bed: str | Path,
    *,
    pad_bp: int = 10_000,
    merge_gap_bp: int = 1_000,
    threads: int = 4,
) -> int:
    """Derive merged covered genomic intervals from a sparse translocation sidecar BAM (#178, #264, #269).

    Preserves the BAM header contig order and merges intervals separated by <= ``merge_gap_bp``
    so multi-window ``bcftools view -R`` never emits out-of-order or duplicated spanning records
    that break ``tabix -p vcf``.
    """
    from magnetar.rna_subset import cigar_reference_span

    by_chrom: dict[str, list[tuple[int, int]]] = defaultdict(list)
    contig_order: list[str] = []
    try:
        import importlib

        pysam = importlib.import_module("pysam")
    except ImportError:
        pysam = None
    if pysam is not None:
        with pysam.AlignmentFile(str(sidecar_bam), "rb", threads=max(1, threads)) as src:
            refs = tuple(src.references)
            contig_order = list(refs)
            by_tid: list[list[tuple[int, int]]] = [[] for _ in refs]
            for aln in src.fetch(until_eof=True):
                if aln.flag & 0x4 or aln.reference_id < 0:
                    continue
                pos0 = max(0, aln.reference_start)
                ref_end = aln.reference_end
                end0 = ref_end if (ref_end is not None and ref_end > pos0) else pos0 + 1
                by_tid[aln.reference_id].append((max(0, pos0 - pad_bp), end0 + pad_bp))
            for tid, spans in enumerate(by_tid):
                if spans:
                    by_chrom[refs[tid]] = spans
    else:
        hdr = subprocess.run(
            ["samtools", "view", "-H", str(sidecar_bam)],
            capture_output=True,
            text=True,
            check=False,
        )
        if hdr.returncode == 0:
            for hline in hdr.stdout.splitlines():
                if hline.startswith("@SQ\t"):
                    for tok in hline.split("\t")[1:]:
                        if tok.startswith("SN:"):
                            contig_order.append(tok[3:])
                            break
        cmd = ["samtools", "view", "-@", str(max(1, threads)), "-F", "0x4", str(sidecar_bam)]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1 << 20) as proc:
            assert proc.stdout is not None
            for line in proc.stdout:
                fields = line.split("\t", 6)
                if len(fields) < 6:
                    continue
                chrom = fields[2]
                if chrom == "*":
                    continue
                pos0 = max(0, int(fields[3]) - 1)
                span = max(1, cigar_reference_span(fields[5]))
                by_chrom[chrom].append((max(0, pos0 - pad_bp), pos0 + span + pad_bp))
            if proc.wait() != 0:
                raise RuntimeError(f"samtools view failed extracting sidecar intervals from {sidecar_bam}")
    ordered_chroms = [c for c in contig_order if c in by_chrom]
    seen_chroms = set(ordered_chroms)
    ordered_chroms.extend(c for c in sorted(by_chrom) if c not in seen_chroms)
    gap = max(0, int(merge_gap_bp))
    merged_count = 0
    with Path(out_bed).open("w", encoding="utf-8") as fh:
        for chrom in ordered_chroms:
            spans = sorted(by_chrom[chrom])
            a, b = spans[0]
            for s, e in spans[1:]:
                if s > b + gap:
                    fh.write(f"{chrom}\t{a}\t{b}\n")
                    merged_count += 1
                    a, b = s, e
                elif e > b:
                    b = e
            fh.write(f"{chrom}\t{a}\t{b}\n")
            merged_count += 1
    return merged_count


def gather_ultra_sv_and_translocations(
    out: Path,
    cpus: int,
    *,
    recover_translocations: bool = False,
    shard_chrom_map: dict[str, str] | None = None,
    severus_threads: int | None = None,
) -> tuple[int, dict | None]:
    """Gather sharded SV VCFs and run #102 full-pileup cross-shard Severus recovery when requested (#134, #173, #178).

    Window-filters ``phased.vcf.gz`` to the sidecar's covered breakend intervals and omits
    whole-genome ``--output-LOH`` on the sparse translocation BAM so Severus avoids scanning
    2.47 Gb of empty chromosomes (~8m09s -> ~20s; #178).
    """
    from magnetar.translocation_recovery import (
        merge_sharded_and_translocation_sv_vcfs,
        merge_translocation_sidecar_bams,
    )

    sv_vcfs = sorted(str(p) for p in Path.cwd().glob("sv_shard_*.vcf.gz"))
    if not sv_vcfs:
        raise FileNotFoundError("No sharded SV VCFs (sv_shard_*.vcf.gz) found to gather.")
    resolved_map = dict(shard_chrom_map or {})
    if recover_translocations:
        tumor_transloc_bams = sorted(str(p) for p in Path.cwd().glob("tumor_transloc_shard_*.bam"))
        normal_transloc_bams = sorted(str(p) for p in Path.cwd().glob("normal_transloc_shard_*.bam"))
        if len(tumor_transloc_bams) != len(sv_vcfs) or len(normal_transloc_bams) != len(sv_vcfs):
            raise FileNotFoundError(
                f"recover_translocations=True requires paired sidecar BAMs for all {len(sv_vcfs)} shards; "
                f"found tumor={len(tumor_transloc_bams)}, normal={len(normal_transloc_bams)}."
            )

        # Place merged sidecar BAMs inside a dedicated directory using the exact same
        # tumor.ht.bam / normal.ht.bam filenames as per-shard Severus so Severus emits the
        # identical `tumor.ht` VCF sample column and strict merge validation passes (#262).
        transloc_dir = Path("transloc_sidecar")
        transloc_dir.mkdir(exist_ok=True)
        m_threads = min(16, max(4, cpus // 2))
        t_side, n_side = parallel(
            lambda: merge_translocation_sidecar_bams(
                tumor_transloc_bams, transloc_dir / "tumor.ht.bam", threads=m_threads,
            ),
            lambda: merge_translocation_sidecar_bams(
                normal_transloc_bams, transloc_dir / "normal.ht.bam", threads=m_threads,
            ),
        )
        t_bam_path, t_reads = t_side
        n_bam_path, n_reads = n_side
        phasing_windows = 0
        phasing_subset_s = 0.0
        severus_transloc_s = 0.0
        if t_reads > 0:
            t_win0 = time.monotonic()
            win_bed = Path("transloc_phasing_windows.bed")
            phasing_windows = build_sidecar_phasing_windows_bed(
                t_bam_path, win_bed, pad_bp=10_000, threads=m_threads,
            )
            phasing_vcf: Path = out / "phased.vcf.gz"
            if phasing_windows > 0 and phasing_vcf.is_file():
                scoped_phased = Path("transloc_phased.vcf.gz")
                run("bcftools", "view", "--threads", m_threads, "-R", win_bed, "-Oz", "--write-index=tbi", "-o", scoped_phased, phasing_vcf)
                if not Path(f"{scoped_phased}.tbi").is_file():
                    run("tabix", "-p", "vcf", scoped_phased)
                phasing_vcf = scoped_phased
            phasing_subset_s = round(time.monotonic() - t_win0, 3)

            t_sev0 = time.monotonic()
            eff_sev_threads = (
                severus_threads
                if severus_threads is not None
                else max(2, min(48, cpus - 4 if cpus > 8 else cpus))
            )
            run(
                "severus",
                "--target-bam",
                t_bam_path,
                "--control-bam",
                n_bam_path,
                "--out-dir",
                "severus_transloc",
                "--threads",
                eff_sev_threads,
                "--phasing-vcf",
                phasing_vcf,
            )
            severus_transloc_s = round(time.monotonic() - t_sev0, 3)
            transloc_vcf = Path("severus_transloc/somatic_SVs/severus_somatic.vcf")
            merge_stats = merge_sharded_and_translocation_sv_vcfs(
                sv_vcfs,
                transloc_vcf,
                out / "sv.vcf.gz",
                shard_chrom_map=resolved_map,
                pass_only=True,
                require_transloc_vcf=True,
            )
        else:
            merge_stats = merge_sharded_and_translocation_sv_vcfs(
                sv_vcfs,
                None,
                out / "sv.vcf.gz",
                shard_chrom_map=resolved_map,
                pass_only=True,
                require_transloc_vcf=False,
            )
            merge_stats["cross_shard_bnd_scope"] = "recovered_zero_candidate_sidecar_reads"
        for name in ("sv.vcf.gz", "sv.vcf.gz.tbi"):
            dst = Path(name)
            if (out / name).is_file() and not dst.exists():
                os.symlink((out / name).resolve(), dst)
        from magnetar.yaml_io import write_yaml

        sv_cnt = int(merge_stats["total_merged_records"])
        write_yaml(
            {
                "tumor_sidecar_reads": t_reads,
                "normal_sidecar_reads": n_reads,
                "phasing_windows": phasing_windows,
                "phasing_subset_s": phasing_subset_s,
                "severus_transloc_s": severus_transloc_s,
                **merge_stats,
            },
            out / "translocation-recovery.yaml",
        )
        return sv_cnt, merge_stats

    merge_stats = merge_sharded_and_translocation_sv_vcfs(
        sv_vcfs,
        None,
        out / "sv.vcf.gz",
        shard_chrom_map=resolved_map,
        pass_only=True,
        require_transloc_vcf=False,
    )
    for name in ("sv.vcf.gz", "sv.vcf.gz.tbi"):
        dst = Path(name)
        if (out / name).is_file() and not dst.exists():
            os.symlink((out / name).resolve(), dst)
    return int(merge_stats["total_merged_records"]), merge_stats


RANK_DEFERRED_RNA_NAMES = frozenset({"rna.bam", "rna.bam.bai", "rna.cram", "rna.cram.crai"})


def partition_rank_unified_bindings(bindings: dict[str, dict]) -> tuple[dict[str, dict], dict[str, dict]]:
    """Split ``rank_unified`` handoffs into immediate VCF/sidecar inputs and deferred RNA alignment.

    ``gather_small_variants``, ``filter_for_evidence``, ``gather_sv_and_translocations`` (~143s),
    ``fusion_reconcile_and_translate``, and DNA copy-number/clonality/TMB profiling do not touch
    the 10.6 GiB RNA BAM. Fetching ``rna.bam`` + ``rna.bam.bai`` in a background thread overlaps
    ~57% of Wave 3's transfer bytes behind SV recovery and fusion prep with zero tail wait.
    """
    if not bindings:
        return {}, {}
    immediate = {k: v for k, v in bindings.items() if k not in RANK_DEFERRED_RNA_NAMES}
    deferred_rna = {k: v for k, v in bindings.items() if k in RANK_DEFERRED_RNA_NAMES}
    if not immediate or not deferred_rna:
        return dict(bindings), {}
    return immediate, deferred_rna


def rank_unified(
    out,
    config,
    bindings,
    *,
    timing_log: StepTimingLog | None = None,
    rna_fetch_future=None,
):
    """Single-worker RNA extraction, Vaxrank neoantigen ranking, Sleuth QC, and tumor profiling.

    In ultra sharded mode, gathers ``somatic`` and ``phased`` shards up front while overlapping
    deferred ``rna.bam`` download (when provided via ``rna_fetch_future``), ``germline`` shard
    archival gather, holistic Sleuth QC, copy-number/HLA/Parakeet tumor profiling, and TMB/SBS96
    extraction behind SV/translocation recovery and Vaxrank. When ``include_sv_fusion_candidates``
    or ``rna_antigen_subset`` is enabled, awaits #102 cross-shard Severus translocation recovery
    at full host CPU before feeding sanitized SVs and translated fusions into Vaxrank.
    Persists durable line-buffered step timings in ``out / "step-timings.jsonl"`` (#165).
    """
    from magnetar.sleuth import run_holistic_sleuth

    pctx = resolve_patient_context(config)
    tlog = timing_log or StepTimingLog(out / "step-timings.jsonl")
    emit_telemetry("admit", "rank_unified", requested={"cpu": config["cpus"]})
    cpus = int(config["cpus"])
    rna_fetch_tail_wait_s: float | None = None

    def _await_rna_fetch(*, record_tail: bool = False) -> None:
        nonlocal rna_fetch_tail_wait_s
        if rna_fetch_future is None:
            return
        t_wait0 = time.monotonic()
        rna_fetch_future.result()
        waited = round(time.monotonic() - t_wait0, 3)
        if record_tail and rna_fetch_tail_wait_s is None:
            rna_fetch_tail_wait_s = waited

    callset_counts: dict | None = None
    gather_timings: dict = {}
    has_ultra_shards = not Path("somatic.vcf.gz").is_file() and bool(sorted(Path.cwd().glob("somatic_shard_*.vcf.gz")))
    defer_germline_gather = has_ultra_shards and bool(sorted(Path.cwd().glob("germline_shard_*.vcf.gz")))
    if has_ultra_shards:
        active_pats = ("somatic_shard_*.vcf.gz", "phased_shard_*.vcf.gz") if defer_germline_gather else (
            "germline_shard_*.vcf.gz", "somatic_shard_*.vcf.gz", "phased_shard_*.vcf.gz"
        )
        shard_in_bytes = sum(p.stat().st_size for pat in active_pats for p in Path.cwd().glob(pat))
        with tlog.step("gather_small_variants", input_bytes=shard_in_bytes) as st:
            callset_counts = gather_ultra_small_variant_shards(
                out,
                cpus,
                timings=gather_timings,
                families=("somatic", "phased") if defer_germline_gather else ("germline", "somatic", "phased"),
            )
            st["output_bytes"] = sum(
                (out / f"{k}.vcf.gz").stat().st_size for k in callset_counts if (out / f"{k}.vcf.gz").is_file()
            )
            st["details"] = {"families": dict(gather_timings)}

    coding = out / "coding.vcf.gz"
    context = out / "germline-context.vcf"
    # Launch SV/translocation recovery and Sleuth + tumor profiling concurrently with Vaxrank!
    recover_transloc = bool(config.get("recover_translocations"))
    shard_chrom_map = config.get("shard_chrom_map")

    def _run_dna_tumor_profile() -> tuple[dict, object | None, object | None, object | None, object | None, list[Any]]:
        """Phase 1 (DNA-only, zero rna.bam dependency): CN/LOH, clonality (flyby or built-in Parakeet), and TMB/SBS96."""
        dna_audit: dict = {}
        cn_res = None
        clone_res = None
        vqc_pre = None
        sigs_pre = None
        depth_bins: list[Any] = []
        prof_dir = out / "tumor_profile"
        cn_bin_files = sorted(Path.cwd().glob("cn_bins_shard_*.json"))

        try:
            from magnetar.flyby_profile import flyby_available, run_flyby_dna_profile
            from magnetar.parakeet_clonality import ParakeetClonalityConfig, run_parakeet_clonality_fit
            from magnetar.tumor_profiler import (
                TumorProfilerConfig,
                build_clonality_matrix_from_somatic_vcf,
                profile_copy_number_and_loh,
            )

            expected_cn_chroms = list((shard_chrom_map or {}).keys()) or None
            subset_contigs_cfg = tuple(config.get("subset_contigs") or ())
            depth_bins, cn_val = load_and_validate_shard_cn_bins(
                cn_bin_files,
                expected_chroms=expected_cn_chroms,
                genome_build=pctx["genome_build"],
                require_chr6p_mhc=(not subset_contigs_cfg or "chr6" in subset_contigs_cfg),
            )
            if cn_val["valid"] and flyby_available():
                fb_dna = run_flyby_dna_profile(
                    depth_bins,
                    patient_id=pctx["patient_id"],
                    specimen_id=pctx["specimen_id"],
                    somatic_vcf="somatic.vcf.gz",
                    coding_vcf=coding if coding.is_file() else None,
                    genome_build=pctx["genome_build"],
                    output_dir=prof_dir,
                    cn_validation=cn_val,
                )
                cn_res = fb_dna.cn_result
                if fb_dna.copy_number_audit is not None:
                    dna_audit["copy_number_loh"] = fb_dna.copy_number_audit
                else:
                    dna_audit["copy_number_loh"] = {"status": "unavailable", "validation": cn_val}
                if fb_dna.clonality_audit is not None:
                    clone_res = fb_dna
                    dna_audit["parakeet_clonality"] = fb_dna.clonality_audit
                else:
                    dna_audit["parakeet_clonality"] = {"status": "skipped", "reason": "copy_number_unavailable"}
            else:
                if cn_val["valid"]:
                    cn_res = profile_copy_number_and_loh(
                        depth_bins,
                        patient_id=pctx["patient_id"],
                        specimen_id=pctx["specimen_id"],
                        genome_build=pctx["genome_build"],
                        config=TumorProfilerConfig(),
                        output_dir=prof_dir,
                    )
                    dna_audit["copy_number_loh"] = {**cn_res.to_dict(), "validation": cn_val}
                else:
                    cn_res = None
                    dna_audit["copy_number_loh"] = {"status": "unavailable", "validation": cn_val}
                if cn_res is not None:
                    clone_mat = build_clonality_matrix_from_somatic_vcf(
                        "somatic.vcf.gz",
                        patient_id=pctx["patient_id"],
                        sample_id=pctx["specimen_id"],
                        copy_number=cn_res,
                        genome_build=pctx["genome_build"],
                        max_snvs=2500,
                    )
                    if clone_mat is not None:
                        clone_res = run_parakeet_clonality_fit(
                            clone_mat,
                            config=ParakeetClonalityConfig(num_clusters=8, num_restarts=5, num_grid_points=50),
                            output_dir=prof_dir,
                            export_vaxrank=True,
                        )
                        dna_audit["parakeet_clonality"] = {
                            "backend_used": clone_res.backend_used,
                            "active_clusters": clone_res.active_clusters,
                            "wall_seconds": clone_res.wall_seconds,
                            "elbo": clone_res.elbo,
                            "fit_health": clone_res.provenance.get("fit_health"),
                            "callable_site_summary": clone_mat.callable_site_summary,
                            "exclusion_counts_by_reason": clone_mat.exclusion_counts_by_reason,
                        }
                else:
                    dna_audit["parakeet_clonality"] = {"status": "skipped", "reason": "copy_number_unavailable"}
        except Exception as exc:  # noqa: BLE001
            dna_audit["tumor_profile_note"] = f"{type(exc).__name__}: {exc}"

        try:
            from magnetar.genomics_interpretation import (
                compute_variant_qc_and_tmb,
                decompose_mutational_signatures,
                extract_sbs96_spectrum_from_vcf,
            )

            if Path("somatic.vcf.gz").is_file():
                vqc_pre = compute_variant_qc_and_tmb("somatic.vcf.gz", coding_vcf=coding)
                if Path("ref.fa").is_file():
                    c96, _n_snv, uv_dbs = extract_sbs96_spectrum_from_vcf("somatic.vcf.gz", "ref.fa")
                    sigs_pre = decompose_mutational_signatures(c96, uv_dbs1_count=uv_dbs)
        except Exception as exc:  # noqa: BLE001
            dna_audit["variant_qc_note"] = f"{type(exc).__name__}: {exc}"

        return dna_audit, cn_res, clone_res, vqc_pre, sigs_pre, depth_bins

    def _run_rna_sleuth_and_hla(dna_prof_future: Any, sv_prof_future: Any = None) -> dict:
        """Phase 2 (requires rna.bam): RNA fingerprinting, Sleuth QC, and integrated HLA/SV/immune profiling."""
        side_audit: dict = {}
        prof_dir = out / "tumor_profile"
        cn_bin_files = sorted(Path.cwd().glob("cn_bins_shard_*.json"))
        _await_rna_fetch()
        _dna_audit, cn_res, _clone_res, _vqc_pre, _sigs_pre, depth_bins = dna_prof_future.result()
        if sv_prof_future is not None:
            with suppress(Exception):
                sv_prof_future.result()
        germline_vcfs: dict[str, Path | str] | None = None
        normal_coding_vcf = Path("coding-normal.vcf.gz")
        if normal_coding_vcf.is_file() and Path("rna.bam").is_file() and Path("ref.fa").is_file():
            try:
                fp_info = build_rna_fingerprint_vcf(
                    normal_coding_vcf,
                    "rna.bam",
                    "ref.fa",
                    out / "rna-fingerprint.vcf.gz",
                )
                side_audit["rna_fingerprint"] = fp_info
                if fp_info.get("vcf_path") and int(fp_info.get("called_rna_sites", 0)) > 0:
                    germline_vcfs = {
                        "normal_dna": normal_coding_vcf,
                        "tumor_rna": Path(fp_info["vcf_path"]),
                    }
            except Exception as exc:  # noqa: BLE001
                side_audit["rna_fingerprint_note"] = f"{type(exc).__name__}: {exc}"
        # Single unified Sleuth pass with paired DNA/RNA donor identity + matched-normal context (#170, #272).
        final_result = run_holistic_sleuth(
            sample=pctx["patient_id"],
            annotated_cancer_type=pctx["cancer_type"],
            specimen_type=pctx["specimen_type"],
            normal_specimen_type=pctx["normal_specimen_type"],
            germline_vcfs=germline_vcfs,
            gene_expression_tsv="expression.tsv",
            output_dir=out / "final",
            assay_somatic_vcfs={parabricks_dna_mode(config.get("dna_platform", "pacbio_hifi")): coding},
        )
        check_statuses = getattr(final_result, "check_statuses", {}) or {}
        rna_status = (check_statuses.get("rna_expression") or {}).get("status")
        early_verdict = (
            {"passed": "PASS", "warn": "WARN", "failed": "ALERT"}.get(rna_status, final_result.verdict)
            if rna_status
            else final_result.verdict
        )
        side_audit["early"] = early_verdict
        side_audit["final"] = final_result.verdict
        side_audit["sleuth_checks"] = check_statuses
        side_audit["sleuth_findings"] = [
            f.to_dict() if hasattr(f, "to_dict") else dict(f)
            for f in (getattr(final_result, "findings", ()) or ())
        ]
        side_audit["sleuth_identity_verified"] = (
            (check_statuses.get("sample_swap") or {}).get("status") == "passed"
        )
        try:
            from magnetar.flyby_profile import flyby_available, run_flyby_integrated_profile
            from magnetar.tumor_profiler import profile_hla_and_apm

            typed_hla_alleles = pctx["hla_alleles"]
            hla_dna_counts, normal_hla_dna_counts = load_shard_hla_dna_allele_counts(cn_bin_files)
            hla_rna_counts = measure_hla_rna_allele_counts(
                typed_hla_alleles,
                genome_build=pctx["genome_build"],
                threads=min(8, max(2, cpus // 4)),
            )
            if flyby_available():
                sv_for_flyby = (
                    out / "sv.vcf.gz"
                    if (out / "sv.vcf.gz").is_file()
                    else (Path("sv.vcf.gz") if Path("sv.vcf.gz").is_file() else None)
                )
                fb_full = run_flyby_integrated_profile(
                    depth_bins or None,
                    patient_id=pctx["patient_id"],
                    specimen_id=pctx["specimen_id"],
                    somatic_vcf="somatic.vcf.gz",
                    coding_vcf=coding if coding.is_file() else None,
                    sv_vcf=sv_for_flyby,
                    expression_tpm="expression.tsv" if Path("expression.tsv").is_file() else None,
                    cancer_type_hint=pctx["cancer_type"],
                    typed_alleles=typed_hla_alleles,
                    hla_dna_counts=hla_dna_counts,
                    normal_hla_dna_counts=normal_hla_dna_counts,
                    hla_rna_counts=hla_rna_counts,
                    genome_build=pctx["genome_build"],
                    output_dir=out / "flyby",
                )
                if fb_full.mhc_allele_status_json is not None and fb_full.mhc_allele_status_json.is_file():
                    prof_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(
                        fb_full.mhc_allele_status_json,
                        prof_dir / f"{pctx['patient_id']}.mhc_allele_status.json",
                    )
                if fb_full.hla_apm_summary is not None:
                    side_audit["hla_apm_somatic_variants"] = len(fb_full.hla_apm_summary.get("somatic_variants") or ())
                    side_audit["hla_apm_genes_expressed"] = len(fb_full.hla_apm_summary.get("apm_gene_tpm") or ())
                    side_audit["hla_apm_summary"] = fb_full.hla_apm_summary
                side_audit["flyby"] = fb_full.flyby_audit
            else:
                hla_prof = profile_hla_and_apm(
                    patient_id=pctx["patient_id"],
                    copy_number=cn_res,
                    genome_build=pctx["genome_build"],
                    typed_alleles=typed_hla_alleles,
                    typing_source=pctx["hla_typing_source"],
                    hla_dna_allele_counts=hla_dna_counts,
                    normal_dna_allele_counts=normal_hla_dna_counts,
                    hla_rna_allele_counts=hla_rna_counts,
                    somatic_vcf="somatic.vcf.gz",
                    gene_expression_tsv="expression.tsv",
                    output_dir=prof_dir,
                )
                side_audit["hla_apm_somatic_variants"] = len(hla_prof.somatic_variants)
                side_audit["hla_apm_genes_expressed"] = len(hla_prof.apm_gene_tpm)
                side_audit["hla_apm_summary"] = {
                    "cn_evidence_available": hla_prof.cn_evidence_available,
                    "chr6p_mhc_loh": hla_prof.chr6p_mhc_loh,
                    "b2m_loh": hla_prof.b2m_loh,
                    "loh_alleles": list(hla_prof.loh_alleles),
                    "retained_alleles": list(hla_prof.retained_alleles),
                    "unassessed_alleles": list(hla_prof.unassessed_alleles),
                    "allele_statuses": [a.to_dict() for a in hla_prof.allele_statuses],
                    "apm_gene_tpm": dict(hla_prof.apm_gene_tpm),
                    "somatic_variants": [v.to_dict() for v in hla_prof.somatic_variants],
                }
        except Exception as exc:  # noqa: BLE001
            side_audit["tumor_profile_note"] = (
                f"{side_audit['tumor_profile_note']}; {type(exc).__name__}: {exc}"
                if "tumor_profile_note" in side_audit
                else f"{type(exc).__name__}: {exc}"
            )
        return side_audit

    vaxrank_rna_bam: str | Path = "rna.bam"
    rna_subset_summary: dict | None = None
    has_rna_bam = Path("rna.bam").is_file() or "rna.bam" in (bindings or {})
    want_rna_subset = bool(
        config.get("rna_antigen_subset")
        or os.environ.get("MAGNETAR_RNA_ANTIGEN_SUBSET", "").strip().lower() in ("1", "true", "yes")
    ) and has_rna_bam and Path("expression.tsv").is_file()
    include_sv_fusion = bool(config.get("include_sv_fusion_candidates"))
    retain_rna_subset = bool(config.get("retain_rna_subset"))
    strict_rna_subset = bool(config.get("strict_rna_subset"))
    sv_blocks_vaxrank = bool((want_rna_subset or include_sv_fusion) and has_ultra_shards)
    isovar_workers = compute_rank_isovar_workers(cpus, sv_blocks_vaxrank=sv_blocks_vaxrank)

    sv_resolved: tuple[int, dict | None] | None = None
    with ThreadPoolExecutor(max_workers=4) as side_pool:
        def _timed_sv_gather():
            with tlog.step("gather_sv_and_translocations") as st:
                sev_t = max(4, cpus - 4) if sv_blocks_vaxrank else max(2, min(48, cpus // 2))
                res = gather_ultra_sv_and_translocations(
                    out,
                    cpus,
                    recover_translocations=recover_transloc,
                    shard_chrom_map=shard_chrom_map,
                    severus_threads=sev_t,
                )
                if (out / "sv.vcf.gz").is_file():
                    st["output_bytes"] = (out / "sv.vcf.gz").stat().st_size
                return res

        def _timed_germline_gather():
            with tlog.step("gather_germline_archive") as st:
                g_counts = gather_ultra_small_variant_shards(
                    out,
                    max(4, cpus // 4),
                    timings=gather_timings,
                    families=("germline",),
                )
                if (out / "germline.vcf.gz").is_file():
                    st["output_bytes"] = (out / "germline.vcf.gz").stat().st_size
                return g_counts

        def _timed_dna_profile():
            with tlog.step("parakeet_dna_profile"):
                return _run_dna_tumor_profile()

        def _timed_sleuth_and_hla():
            with tlog.step("sleuth_and_profiler"):
                return _run_rna_sleuth_and_hla(dna_profile_future, sv_future)

        sv_future = side_pool.submit(_timed_sv_gather) if has_ultra_shards else None
        germline_future = side_pool.submit(_timed_germline_gather) if defer_germline_gather else None
        # Both gathers read the completed shard inputs independently of
        # coding selection. Start them first, then gate profiling on the
        # filtered VCFs and keep the downstream SV and RNA barriers intact.
        with tlog.step("filter_for_evidence") as st:
            coding_bed_info = filter_for_evidence(out)
            st["details"] = {"coding_bed": coding_bed_info}
            if (out / "coding.vcf.gz").is_file():
                st["output_bytes"] = (out / "coding.vcf.gz").stat().st_size
        dna_profile_future = side_pool.submit(_timed_dna_profile)
        side_future = side_pool.submit(_timed_sleuth_and_hla)

        # Deterministic barrier (#130, #129): wait for SV gather BEFORE building RNA subset or SV candidates!
        if (want_rna_subset or include_sv_fusion) and sv_future is not None:
            sv_resolved = sv_future.result()

        sv_path = out / "sv.vcf.gz" if (out / "sv.vcf.gz").is_file() else (Path("sv.vcf.gz") if Path("sv.vcf.gz").is_file() else None)
        fus_path = Path("pbfusion.breakpoints.groups.bed") if Path("pbfusion.breakpoints.groups.bed").is_file() else None
        gtf_path = Path("genes.gtf") if Path("genes.gtf").is_file() else None

        def _run_rna_antigen_subset() -> tuple[str | Path, dict | None]:
            if not want_rna_subset:
                return "rna.bam", None
            _await_rna_fetch(record_tail=True)
            from magnetar.rna_subset import RnaSubsetPolicy, build_antigen_locus_rna_subset

            missing_required_targets: list[str] = []
            if has_ultra_shards and sv_path is None:
                missing_required_targets.append("sv.vcf.gz")
            if ("pbfusion.breakpoints.groups.bed" in (bindings or {})) and fus_path is None:
                missing_required_targets.append("pbfusion.breakpoints.groups.bed")

            if missing_required_targets:
                if strict_rna_subset:
                    raise FileNotFoundError(
                        f"Missing required RNA subset partner target(s): {', '.join(missing_required_targets)}"
                    )
                return "rna.bam", {
                    "used_subset": False,
                    "fallback_to_full_rna_reason": f"missing_required_targets:{','.join(missing_required_targets)}",
                }
            with tlog.step("rna_antigen_subset", input_bytes=Path("rna.bam").stat().st_size) as st:
                # Keep transient RNA subset BAM in scoped scratch unless retention is explicitly requested (#174).
                if retain_rna_subset:
                    subset_bam_dst = out / "rna_antigen_subset.bam"
                else:
                    scratch_sub = Path.cwd() / "rna_subset_scratch"
                    scratch_sub.mkdir(parents=True, exist_ok=True)
                    subset_bam_dst = scratch_sub / "rna_antigen_subset.bam"
                sub_res = build_antigen_locus_rna_subset(
                    "rna.bam",
                    subset_bam_dst,
                    expression_tsv="expression.tsv",
                    global_stats=None,
                    global_stats_out=out / "rna_global_stats.json",
                    sample_id=pctx["rna_sample_id"],
                    policy=RnaSubsetPolicy(genome_build=pctx["genome_build"], out_format="bam"),
                    somatic_vcf=coding if coding.is_file() else "somatic.vcf.gz",
                    sv_vcf=sv_path,
                    fusions_path=fus_path,
                    annotation_gtf=gtf_path,
                    reference_fasta="ref.fa",
                    threads=min(16, max(2, cpus // 2)),
                    patient_id=pctx["patient_id"],
                    receipt_out=out / "rna_partition_receipt.json",
                    regions_bed_out=out / "rna_antigen_regions.bed",
                    require_sv_targets=bool(has_ultra_shards),
                    require_fusion_targets=bool("pbfusion.breakpoints.groups.bed" in (bindings or {})),
                )
                sub_bam_path = Path(sub_res.artifact.path)
                st["output_bytes"] = getattr(sub_res.artifact, "size_bytes", None) or (
                    sub_bam_path.stat().st_size if sub_bam_path.is_file() else 0
                )
                return sub_bam_path, {
                    "used_subset": True,
                    "retained_in_publication": retain_rna_subset,
                    "skipped_resort": bool(getattr(sub_res, "skipped_resort", False)),
                    "total_input_reads": sub_res.total_input_reads,
                    "total_retained_reads": sub_res.total_retained_reads,
                    "retention_fraction": sub_res.retention_fraction,
                    "retained_by_class": sub_res.retained_by_class,
                    "sv_targets_included": sub_res.sv_targets_included,
                    "fusion_targets_included": sub_res.fusion_targets_included,
                    "expression_sha256": sub_res.expression_sha256,
                }

        def _run_sv_and_fusion_prep() -> tuple[
            tuple[str | Path, ...],
            Path | None,
            int | None,
            int | None,
            Path | None,
            Path | None,
            int | None,
            int | None,
            int | None,
            Path | None,
        ]:
            if not include_sv_fusion:
                return (), None, None, None, None, None, None, None, None, None
            if sv_path is None:
                raise FileNotFoundError(
                    "--include-sv-fusion-candidates was requested for rank_unified, but sv.vcf.gz was not delivered (#221)"
                )
            from magnetar.fusion_reconcile import filter_sv_vcf_excluding_ids, reconcile_and_translate_fusions
            from magnetar.postprocess import sanitize_sv_vcf_for_varcode

            sv_source_for_vaxrank: Path = sv_path
            fus_rep_path: Path | None = None
            trans_fus_tsv: Path | None = None
            trans_fus_cnt: int | None = None
            concordant_cnt: int | None = None
            dedup_sv_cnt: int | None = None
            fus_manifest: Path | None = None
            if fus_path is not None and gtf_path is not None and Path("ref.fa").is_file():
                with tlog.step("fusion_reconcile_and_translate"):
                    fus_res = reconcile_and_translate_fusions(
                        (fus_path,),
                        dna_sv_vcf=sv_path,
                        reference_fasta="ref.fa",
                        annotation_gtf=gtf_path,
                        out_dir=out / "fusions",
                        sample_id=pctx["tumor_sample_id"],
                        specimen_id=pctx["specimen_id"],
                    )
                fus_rep_path = Path(fus_res.report_json_path) if fus_res.report_json_path else None
                trans_fus_cnt = int(fus_res.counts.get("translatable_count", 0))
                concordant_cnt = int(fus_res.counts.get("dna_rna_concordant", 0))
                dedup_sv_cnt = int(fus_res.counts.get("deduplicated_dna_sv_count", 0))
                if fus_res.translated_tsv_path and trans_fus_cnt > 0:
                    trans_fus_tsv = Path(fus_res.translated_tsv_path)
                    fus_manifest = out / "fusions" / "vaxrank_input_manifest.json"
                    fus_manifest.write_text(
                        json.dumps(
                            {
                                "schema": "vaxrank.input_manifest.v1",
                                "patient_id": pctx["patient_id"],
                                "sample_id": pctx["specimen_id"],
                                "reference_assembly": pctx["genome_build"],
                                "mhc_alleles": list(pctx["hla_alleles"]),
                                "inputs": [{"format": "fusions", "path": str(trans_fus_tsv)}],
                                "direct": {},
                            },
                            indent=2,
                        )
                        + "\n",
                        encoding="utf-8",
                    )
                    if fus_res.deduplicated_dna_sv_ids:
                        sv_source_for_vaxrank, _, _ = filter_sv_vcf_excluding_ids(
                            sv_path,
                            fus_res.deduplicated_dna_sv_ids,
                            Path.cwd() / "sv_dedup.vcf.gz",
                        )

            san_sv, rw_n, tot_n = sanitize_sv_vcf_for_varcode(
                sv_source_for_vaxrank, Path.cwd() / "sv_sanitized.vcf.gz",
            )
            ex_vcfs: tuple[str | Path, ...] = (san_sv,) if tot_n > 0 else ()
            return (
                ex_vcfs,
                san_sv,
                tot_n,
                rw_n,
                trans_fus_tsv,
                fus_rep_path,
                trans_fus_cnt,
                concordant_cnt,
                dedup_sv_cnt,
                fus_manifest,
            )

        # Both RNA antigen subsetting and fusion reconciliation depend only on immutable
        # sv.vcf.gz + pbfusion.breakpoints.groups.bed and write to disjoint paths (#264).
        if want_rna_subset and include_sv_fusion:
            (vaxrank_rna_bam, rna_subset_summary), sv_fus_prep = parallel(
                _run_rna_antigen_subset,
                _run_sv_and_fusion_prep,
            )
        else:
            vaxrank_rna_bam, rna_subset_summary = _run_rna_antigen_subset()
            sv_fus_prep = _run_sv_and_fusion_prep()
        (
            extra_vcfs,
            sanitized_sv_path,
            sv_tot,
            sv_rw,
            translated_fusions_tsv,
            fusion_reconciliation_path,
            translated_fusion_count,
            dna_rna_concordant_count,
            deduplicated_dna_sv_count,
            fusion_input_manifest,
        ) = sv_fus_prep

        _await_rna_fetch(record_tail=True)
        # Phase 1 DNA CN/LOH & clonality finishes long before SV/fusion prep; wire validated files into Vaxrank (#314).
        dna_audit, cn_result, clone_result, vqc_pre, sigs_pre, _depth_bins_pre = dna_profile_future.result()
        vx_cn_segments: Path | None = None
        vx_purity_evidence: Path | None = None
        vx_clonality_input: Path | None = None
        if cn_result is not None:
            cn_tsv = getattr(cn_result, "cn_segments_tsv", None)
            if cn_tsv and Path(cn_tsv).is_file():
                vx_cn_segments = Path(cn_tsv)
            pe_json = getattr(cn_result, "purity_evidence_json", None)
            if pctx["tumor_purity"] is None and pe_json and Path(pe_json).is_file():
                vx_purity_evidence = Path(pe_json)
        if clone_result is not None:
            fb_clonality_tsv = getattr(clone_result, "clonality_tsv", None)
            fb_clonality_audit = getattr(clone_result, "clonality_audit", None)
            if isinstance(fb_clonality_audit, dict) and fb_clonality_tsv and Path(fb_clonality_tsv).is_file():
                if (fb_clonality_audit.get("fit_health") or {}).get("healthy"):
                    vx_clonality_input = Path(fb_clonality_tsv)
            else:
                c_health = (getattr(clone_result, "provenance", {}) or {}).get("fit_health") or {}
                c_export = getattr(clone_result, "vaxrank_export", None)
                c_tsv = getattr(c_export, "results_tsv", None) if c_export is not None else None
                if c_health.get("healthy") and c_tsv and Path(c_tsv).is_file():
                    vx_clonality_input = Path(c_tsv)

        vaxrank_cmd = [sys.executable, "-c", "import sys; from vaxrank.cli.entry_point import main; main(sys.argv[1:])"]
        vaxrank_dir = out / "vaxrank"
        vaxrank_dir.mkdir()
        from magnetar.cloud_pipeline.pins import rank_unified_epitopes_relpath

        target_vaxrank_ver = (config.get("pins") or {}).get("vaxrank")
        epitopes_relpath = str(
            config.get("epitopes_relpath") or rank_unified_epitopes_relpath(target_vaxrank_ver)
        )
        epitopes_path = out / epitopes_relpath
        vaxrank_args = [
            *vaxrank_cmd,
            *rna_args(
                coding,
                context,
                hla_alleles=pctx["hla_alleles"],
                genome_build=pctx["genome_build"],
                tumor_purity=pctx["tumor_purity"],
                purity_evidence=vx_purity_evidence,
                cn_segments=vx_cn_segments,
                clonality_input=vx_clonality_input,
                rna_bam=vaxrank_rna_bam,
                extra_vcfs=extra_vcfs,
                input_manifest=fusion_input_manifest,
            ),
            "--num-workers", str(isovar_workers),
            "--output-dir", vaxrank_dir,
            "--output-patient-id", pctx["patient_id"],
            "--output-csv", vaxrank_dir / "ranked.csv",
            "--output-isovar-csv", vaxrank_dir / "isovar.csv",
            "--output-tumor-board-report", vaxrank_dir / "tumor_board_report.yaml",
            "--output-epitopes", epitopes_path,
            "--output-antigens", vaxrank_dir / "antigens.json",
            "--output-neoepitope-report", vaxrank_dir / "neoepitopes.csv.gz",
            "--output-passing-variants-csv", vaxrank_dir / "passing.csv",
            "--output-ascii-report", vaxrank_dir / "report.txt",
            "--output-json-file", vaxrank_dir / "report.json",
            "--duplicate-candidates", "best",
            "--mrna-no-optimize-linkers",
            "--force-overwrite",
        ]
        rna_in_bytes = Path(vaxrank_rna_bam).stat().st_size if Path(vaxrank_rna_bam).is_file() else None
        with tlog.step("vaxrank", input_bytes=rna_in_bytes) as st:
            run(*vaxrank_args, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "OMP_NUM_THREADS": "4"})
            if epitopes_path.is_file():
                st["output_bytes"] = epitopes_path.stat().st_size

        if sv_future is not None:
            sv_cnt, transloc_stats = sv_resolved if sv_resolved is not None else sv_future.result()
            assert callset_counts is not None
            callset_counts["sv"] = sv_cnt
            if transloc_stats is not None:
                callset_counts["translocation_recovery"] = transloc_stats
        if germline_future is not None:
            g_counts = germline_future.result()
            assert callset_counts is not None
            callset_counts.update(g_counts)
        rna_side_audit = side_future.result()
        side_audit = {**dna_audit, **rna_side_audit}
        if "tumor_profile_note" in dna_audit and "tumor_profile_note" in rna_side_audit:
            side_audit["tumor_profile_note"] = f"{dna_audit['tumor_profile_note']}; {rna_side_audit['tumor_profile_note']}"

    audit: dict[str, Any] = {}
    if callset_counts is not None:
        audit["callset_counts"] = callset_counts
    if rna_subset_summary is not None:
        audit["rna_antigen_subset"] = rna_subset_summary
    audit["ranking_contract"] = build_ranking_contract(
        coding_vcf=coding,
        germline_context_vcf=context,
        rna_bam=vaxrank_rna_bam,
        expression_tsv="expression.tsv",
        include_sv_fusion_candidates=include_sv_fusion,
        sv_vcf=sv_path,
        sanitized_sv_vcf=sanitized_sv_path,
        sv_passed_to_vaxrank=bool(extra_vcfs),
        sv_record_count=sv_tot,
        sv_rewritten_count=sv_rw,
        fusions_bed=fus_path,
        translated_fusions_tsv=translated_fusions_tsv,
        fusion_reconciliation_path=fusion_reconciliation_path,
        translated_fusion_count=translated_fusion_count,
        dna_rna_concordant_count=dna_rna_concordant_count,
        deduplicated_dna_sv_count=deduplicated_dna_sv_count,
        fusions_ranked=fusion_input_manifest is not None,
        cn_measured=cn_result is not None,
        cn_segments_passed_to_vaxrank=vx_cn_segments is not None,
        clonality_passed_to_vaxrank=vx_clonality_input is not None,
        purity_evidence_passed_to_vaxrank=vx_purity_evidence is not None,
        hla_alleles=pctx["hla_alleles"],
        hla_typing_source=pctx["hla_typing_source"],
        tumor_purity=pctx["tumor_purity"],
    )
    for name in ("vaxrank/ranked.csv", "vaxrank/isovar.csv"):
        table = out / name
        with table.open(newline="") as handle:
            audit[name] = audit_table(handle, table.name)
    ep_target = epitopes_path if epitopes_path.is_file() else resolve_epitopes_artifact(vaxrank_dir)
    if ep_target is None:
        raise FileNotFoundError(f"Missing Vaxrank epitope output: {epitopes_path}")
    ep_audit_key = "vaxrank/epitopes.parquet" if ep_target.suffix.lower() == ".parquet" else "vaxrank/epitopes.tsv"
    audit[ep_audit_key] = audit_epitopes_file(ep_target)
    report_path = out / "vaxrank/tumor_board_report.yaml"
    if report_path.is_file():
        audit["vaxrank/tumor_board_report.yaml"] = audit_vaxrank_report(report_path)
    from magnetar.assemble import requested_design_files

    expected_design = requested_design_files([str(tok) for tok in vaxrank_args[len(vaxrank_cmd) :]])
    design_files: dict[str, int] = {}
    missing_design: list[str] = []
    for dpath in expected_design:
        rel = str(dpath.relative_to(out))
        if dpath.is_file() and dpath.stat().st_size > 0:
            design_files[rel] = dpath.stat().st_size
        else:
            missing_design.append(rel)
    audit["vaccine_design"] = {
        "verified": len(expected_design) > 0 and not missing_design,
        "files": design_files,
        "missing_or_empty": missing_design,
    }
    audit.update(side_audit)
    subset_contigs_cfg = tuple(config.get("subset_contigs") or ())
    if subset_contigs_cfg:
        audit["subset_contigs"] = list(subset_contigs_cfg)
    audit["correctness_gates"] = evaluate_ranking_audit(
        audit,
        vaxrank_dir="vaxrank",
        expected_cancer_type=pctx["cancer_type"],
        subset_contigs=subset_contigs_cfg or None,
    )

    # Emit static zero-JS HTML/SVG + YAML 'Make Sense of the Sample' Report (#95 §4, #139, #272)
    try:
        from magnetar.genomics_interpretation import (
            compute_hrd_scar_scores,
            compute_variant_qc_and_tmb,
            decompose_mutational_signatures,
            extract_sbs96_spectrum_from_vcf,
        )
        from magnetar.sample_report import (
            build_sample_report,
            load_vaxrank_ranked_candidates,
            write_sample_report,
        )

        vqc = (
            vqc_pre
            if vqc_pre is not None
            else (compute_variant_qc_and_tmb("somatic.vcf.gz", coding_vcf=coding) if Path("somatic.vcf.gz").is_file() else None)
        )
        sigs = sigs_pre
        if sigs is None and Path("somatic.vcf.gz").is_file() and Path("ref.fa").is_file():
            c96, _n_snv, uv_dbs = extract_sbs96_spectrum_from_vcf("somatic.vcf.gz", "ref.fa")
            sigs = decompose_mutational_signatures(c96, uv_dbs1_count=uv_dbs)
        cn_segs = getattr(cn_result, "segments", ()) if cn_result is not None else ()
        hrd_scores = compute_hrd_scar_scores(cn_segs) if cn_segs else None
        cands = (
            load_vaxrank_ranked_candidates(
                vaxrank_dir / "ranked.csv",
                epitopes_tsv=ep_target,
                limit=25,
            )
            if (vaxrank_dir / "ranked.csv").is_file()
            else []
        )
        prof_summary = (
            {"copy_number": audit.get("copy_number_loh"), "hla_apm": audit.get("hla_apm_summary")}
            if ("copy_number_loh" in audit or "hla_apm_summary" in audit)
            else None
        )
        sample_rep = build_sample_report(
            patient_id=pctx["patient_id"],
            specimen_id=pctx["specimen_id"],
            genome_build=pctx["genome_build"],
            cancer_type=pctx["cancer_type"],
            tumor_profile=prof_summary,
            cn_segments=cn_segs,
            variant_qc=vqc,
            signatures=sigs,
            hrd=hrd_scores,
            vaccine_candidates=cands,
        )
        report_paths = write_sample_report(sample_rep, out)
        audit["sample_report"] = {k: str(v.name) for k, v in report_paths.items()}
    except Exception as exc:  # noqa: BLE001
        audit["sample_report_note"] = f"{type(exc).__name__}: {exc}"

    from magnetar.yaml_io import write_yaml

    audit["step_timings_s"] = tlog.timings
    if rna_fetch_tail_wait_s is not None:
        audit["rna_fetch_tail_wait_s"] = rna_fetch_tail_wait_s
    audit["coding_bed"] = coding_bed_info
    if gather_timings:
        audit["gather_family_timings"] = gather_timings
    write_yaml(audit, out / "audit.yaml")
    emit_telemetry("release", "rank_unified")
    gates = audit.get("correctness_gates") or {}
    if not gates.get("passed", False) and not config.get("allow_failed_correctness_gates"):
        raise RuntimeError(
            f"{pctx['patient_id']} correctness gates failed (audit.yaml preserved): {gates.get('failed_gates')}"
        )
    return audit["vaxrank/ranked.csv"]["rows"]


def verify(out):
    names = []
    for role in ("tumor", "normal", "rna"):
        bam = role + ".bam"
        run("samtools", "quickcheck", "-v", bam)
        reads = subprocess.check_output(["samtools", "view", bam, "chr1"], text=True).splitlines()
        if len(reads) != 8 or any("MM:Z:" not in x or "ML:B:C,200" not in x for x in reads):
            raise RuntimeError("Incomplete synthetic alignment or missing modification tags")
        names += [r.split("\t")[0] for r in reads]
    if sorted(names) != sorted(f"{role}_{i}" for role in ("tumor", "normal", "rna") for i in range(8)):
        raise RuntimeError("Incorrect read identity")
    (out / "verified.txt").write_text("\n".join(names) + "\n")
    return len(names)


def run_batch(
    out,
    config,
    tasks,
    *,
    gpu=False,
    tmpfs_reserved_gib: int = 0,
    scratch_budget_gib: int = 800,
):
    # Keep process memory and tmpfs reservations within ONE unified host RAM budget (#175).
    devices = {i: config["gpu_gib"] * 4 // 5 for i in range(config["devices"])} if gpu else {}
    admitted_ram = max(8, (int(config["host_gib"]) * 4 // 5) - max(0, int(tmpfs_reserved_gib)))
    admitted_scratch = max(8, int(scratch_budget_gib))
    with (out / "admission.jsonl").open("a") as log:
        return schedule(
            tasks,
            cpu=config["cpus"] - 2,
            ram=admitted_ram,
            scratch=admitted_scratch,
            transfers=8,
            devices=devices,
            log=log,
        )


def slice_remote_input_bam(
    item: dict,
    bai_item: dict | None,
    regions: list[tuple[str, int, int]] | tuple[tuple[str, int, int], ...],
    target: str | Path,
    *,
    cpus: int = 8,
) -> dict:
    """Fetch only the BAI-guided BGZF byte ranges for ``regions`` and filter strictly to those intervals.

    Used by ``--subset-contigs`` (e.g. ``chr20``) so Wave 1 downloads ~2% of a remote WGS/RNA BAM
    at full native sequencing depth and feeds the exact same alignment/calling/ranking stages.
    """
    t0 = time.monotonic()
    from magnetar.cloud_pipeline import sharding as _sharding

    target_p = Path(target)
    work_dir = target_p.parent
    work_dir.mkdir(parents=True, exist_ok=True)
    bai_path = work_dir / f"{target_p.name}.source.bai"
    raw_slice = work_dir / f"{target_p.name}.raw_slice.bam"
    bed_path = work_dir / f"{target_p.name}.subset.bed"

    if "uri" not in item:
        local_raw = Path(item["local"])
        local_bam = local_raw if local_raw.is_absolute() else (BASE / local_raw)
        if bai_item and "local" in bai_item:
            bai_raw = Path(bai_item["local"])
            local_bai = bai_raw if bai_raw.is_absolute() else (BASE / bai_raw)
        else:
            local_bai = Path(f"{local_bam}.bai")
        if not local_bai.is_file():
            raise FileNotFoundError(f"Missing BAI index required for --subset-contigs: {local_bai}")
        bai_bytes = local_bai.read_bytes()
        source_size = int(item.get("size") or local_bam.stat().st_size)

        def read_at(offset: int, length: int, _p: Path = local_bam) -> bytes:
            with _p.open("rb") as src:
                src.seek(offset)
                return src.read(length)
    else:
        from runplz import storage
        from runplz.storage.errors import StorageTransientError

        if bai_item is not None:
            checked_fetch(bai_item, bai_path)
        else:
            bai_ref = storage.ref(f"{item['uri']}.bai", kind="file")
            with bai_ref.open("rb") as src, bai_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        bai_bytes = bai_path.read_bytes()
        source_size = int(item["size"])
        bam_ref = storage.ref(item["uri"], version=item.get("version"), kind="file")

        def read_at(offset: int, length: int, _ref=bam_ref) -> bytes:
            for attempt in range(3):
                try:
                    with _ref.open("rb", offset=offset, length=length) as src:
                        return src.read(length)
                except (StorageTransientError, ConnectionError, TimeoutError):
                    if attempt == 2:
                        raise
                    time.sleep(2**attempt)
            raise RuntimeError("Unreachable BAI slice retry exit")

    try:
        slice_stats = _sharding.slice_bam_by_bai(read_at, source_size, bai_bytes, list(regions), raw_slice)
        bed_path.write_text(
            "".join(f"{chrom}\t{int(start)}\t{int(end)}\n" for chrom, start, end in regions),
            encoding="utf-8",
        )
        view_threads = max(2, min(16, cpus // 2))
        run("samtools", "view", "-b", "-@", view_threads, "-L", bed_path, "-o", target_p, raw_slice)
        run("samtools", "quickcheck", "-v", target_p)
        sliced_bytes = target_p.stat().st_size
        if sliced_bytes == 0:
            raise RuntimeError(f"Subset BAM slice is empty for regions={list(regions)}")
        return {
            **slice_stats,
            "subset_contigs": [str(r[0]) for r in regions],
            "source_bytes": source_size,
            "sliced_bytes": sliced_bytes,
            "elapsed_s": round(time.monotonic() - t0, 3),
        }
    finally:
        for tmp_p in (bai_path, raw_slice, bed_path):
            tmp_p.unlink(missing_ok=True)


def slice_shard_bams(bindings, regions, dest_dir: Path, *, cpus: int = 8) -> dict:
    """Fetch only the BAI-guided BGZF byte ranges for normal.bam and tumor.bam."""
    from runplz import storage
    from runplz.storage.errors import StorageTransientError

    from magnetar.cloud_pipeline import sharding

    def _slice_one(prefix: str) -> tuple[str, dict]:
        bam_name = f"{prefix}.bam"
        bai_name = f"{prefix}.bam.bai"
        if bam_name not in bindings or bai_name not in bindings:
            raise ValueError(f"Missing {bam_name} or {bai_name} binding for BAI BAM slicing")
        bai_path = dest_dir / f"{prefix}.source.bai"
        checked_fetch(bindings[bai_name], bai_path)
        bai_bytes = bai_path.read_bytes()
        item = bindings[bam_name]
        if "uri" not in item:
            local_bam = BASE / item["local"]

            def read_at(offset, length, _p=local_bam):
                with _p.open("rb") as src:
                    src.seek(offset)
                    return src.read(length)
        else:
            ref = storage.ref(item["uri"], version=item["version"], kind="file")

            def read_at(offset, length, _ref=ref):
                for attempt in range(3):
                    try:
                        with _ref.open("rb", offset=offset, length=length) as src:
                            return src.read(length)
                    except (StorageTransientError, ConnectionError, TimeoutError):
                        if attempt == 2:
                            raise
                        time.sleep(2**attempt)

        out_bam = dest_dir / bam_name
        st = sharding.slice_bam_by_bai(read_at, int(item["size"]), bai_bytes, regions, out_bam)
        run("samtools", "index", "-@", max(4, cpus // 4), out_bam)
        bai_path.unlink(missing_ok=True)
        return bam_name, st

    return dict(parallel(lambda: _slice_one("normal"), lambda: _slice_one("tumor")))


def prepare_nvme_scratch(mount_point: str = "/mnt/magnetar-nvme", *, dev_dir: Path = Path("/dev/disk/by-id")) -> str | None:
    """Mount bundled GCE Local NVMe SSDs (e.g. c3-standard-176-lssd) as RAID-0 scratch if unmounted."""
    existing = os.getenv("RUNPLZ_SCRATCH")
    if existing and Path(existing).is_dir():
        return existing
    if not dev_dir.is_dir():
        return None
    disks = sorted(str(p) for p in dev_dir.glob("google-local-nvme-ssd-*") if not re.search(r"-part\d+$", p.name))
    if not disks:
        return None
    target = Path(mount_point)
    if target.is_dir() and os.path.ismount(target):
        return str(target)
    try:
        run("sudo", "mkdir", "-p", target)
        if len(disks) == 1:
            device = disks[0]
        else:
            device = "/dev/md0"
            if not Path(device).exists():
                run("sudo", "mdadm", "--create", "--run", device, "--level=0", f"--raid-devices={len(disks)}", *disks)
        run("sudo", "mkfs.ext4", "-F", "-m", "0", "-E", "lazy_itable_init=0,lazy_journal_init=0,nodiscard", device)
        run("sudo", "mount", "-o", "discard,defaults,noatime", device, target)
        run("sudo", "chmod", "a+rwx", target)
        return str(target)
    except (OSError, subprocess.SubprocessError):
        return None


def read_meminfo_available_gib(meminfo_path: Path = Path("/proc/meminfo")) -> float | None:
    """Read live Linux ``MemAvailable`` in GiB (or None if unavailable on non-Linux hosts; #175)."""
    if not meminfo_path.is_file():
        return None
    try:
        for line in meminfo_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                kb = int(line.split()[1])
                return round(kb / (1024 * 1024), 2)
    except (OSError, ValueError, IndexError):
        return None
    return None


def _path_free_gib(path: Path) -> float | None:
    probe = path
    while not probe.exists() and probe.parent != probe:
        probe = probe.parent
    try:
        usage = shutil.disk_usage(probe)
        return round(usage.free / (1 << 30), 2)
    except OSError:
        return None


def evaluate_ramdisk_budget(
    host_gib: int,
    *,
    role: str,
    available_ram_gib: float | None = None,
    mount_free_gib: float | None = None,
    fallback_free_gib: float | None = None,
    estimated_scratch_gib: int = 180,
    process_reserve_gib: int = 192,
    os_headroom_gib: int = 48,
) -> dict:
    """Decide tmpfs vs disk scratch using one unified RAM + filesystem capacity budget (#175)."""
    nominal = max(0, int(host_gib))
    effective_ram = min(float(nominal), float(available_ram_gib)) if available_ram_gib is not None else float(nominal)
    default_process_ram = max(8, int(effective_ram * 4 // 5))
    disk_scratch = int(fallback_free_gib) if fallback_free_gib is not None else 800

    if role != "rna" or nominal < 448:
        return {
            "use_ramdisk": False,
            "tmpfs_gib": 0,
            "process_ram_budget_gib": default_process_ram,
            "scratch_budget_gib": disk_scratch,
            "effective_ram_gib": round(effective_ram, 2),
            "reason": f"ineligible role={role!r} or host_gib={nominal} < 448",
        }
    if mount_free_gib is not None and mount_free_gib < estimated_scratch_gib:
        return {
            "use_ramdisk": False,
            "tmpfs_gib": 0,
            "process_ram_budget_gib": default_process_ram,
            "scratch_budget_gib": disk_scratch,
            "effective_ram_gib": round(effective_ram, 2),
            "reason": f"existing mount free {mount_free_gib:.1f} GiB < required {estimated_scratch_gib} GiB; falling back to disk",
        }
    max_safe_tmpfs = int(effective_ram - process_reserve_gib - os_headroom_gib)
    if max_safe_tmpfs < estimated_scratch_gib:
        return {
            "use_ramdisk": False,
            "tmpfs_gib": 0,
            "process_ram_budget_gib": default_process_ram,
            "scratch_budget_gib": disk_scratch,
            "effective_ram_gib": round(effective_ram, 2),
            "reason": (
                f"insufficient live RAM headroom ({effective_ram:.1f} GiB avail - {process_reserve_gib} GiB process - "
                f"{os_headroom_gib} GiB OS = {max_safe_tmpfs} GiB < {estimated_scratch_gib} GiB scratch demand); using disk"
            ),
        }
    tmpfs_gib = min(280, max(estimated_scratch_gib, min(max_safe_tmpfs, nominal // 3)))
    unified_cap = int(effective_ram * 0.85)
    process_budget = max(process_reserve_gib, unified_cap - tmpfs_gib)
    if tmpfs_gib + process_budget > unified_cap:
        tmpfs_gib = max(0, unified_cap - process_budget)
    if tmpfs_gib < estimated_scratch_gib:
        return {
            "use_ramdisk": False,
            "tmpfs_gib": 0,
            "process_ram_budget_gib": default_process_ram,
            "scratch_budget_gib": disk_scratch,
            "effective_ram_gib": round(effective_ram, 2),
            "reason": "unified 85% host RAM budget cannot satisfy both process RAM and tmpfs scratch; using disk",
        }
    return {
        "use_ramdisk": True,
        "tmpfs_gib": tmpfs_gib,
        "process_ram_budget_gib": process_budget,
        "scratch_budget_gib": tmpfs_gib,
        "effective_ram_gib": round(effective_ram, 2),
        "reason": f"mounted {tmpfs_gib} GiB tmpfs within unified {unified_cap} GiB RAM budget (process={process_budget} GiB)",
    }


def prepare_ramdisk_scratch(
    host_gib: int,
    *,
    role: str,
    mount_point: str = "/mnt/magnetar-ramdisk",
    available_ram_gib: float | None = None,
    fallback_dir: Path | None = None,
    estimated_scratch_gib: int = 180,
    budget_out: dict | None = None,
) -> str | None:
    """Mount a bounded tmpfs RAM-disk only when live RAM + scratch demand fit one unified budget (#175)."""
    target = Path(mount_point)
    already_mounted = target.is_dir() and os.path.ismount(target)
    live_avail = available_ram_gib if available_ram_gib is not None else read_meminfo_available_gib()
    mount_free = _path_free_gib(target) if already_mounted else None
    fb_free = _path_free_gib(fallback_dir or Path(os.getenv("RUNPLZ_SCRATCH") or Path.home()))
    plan = evaluate_ramdisk_budget(
        host_gib,
        role=role,
        available_ram_gib=live_avail,
        mount_free_gib=mount_free,
        fallback_free_gib=fb_free,
        estimated_scratch_gib=estimated_scratch_gib,
    )
    if budget_out is not None:
        budget_out.update(plan)
    if not plan["use_ramdisk"]:
        return None
    if already_mounted:
        if budget_out is not None:
            budget_out["mounted_by_worker"] = False
        return str(target)
    size_gib = int(plan["tmpfs_gib"])
    try:
        run("sudo", "mkdir", "-p", target)
        run("sudo", "mount", "-t", "tmpfs", "-o", f"size={size_gib}G,noatime", "tmpfs", target)
        run("sudo", "chmod", "a+rwx", target)
        if budget_out is not None:
            budget_out["mounted_by_worker"] = True
        return str(target)
    except (OSError, subprocess.SubprocessError) as exc:
        if budget_out is not None:
            budget_out["use_ramdisk"] = False
            budget_out["tmpfs_gib"] = 0
            budget_out["reason"] = f"tmpfs mount failed ({exc}); fell back to disk"
        return None


def _activate_prebaked_environment(
    *,
    tools_dir: Path = Path("/opt/magnetar-tools"),
    venv_dir: Path = Path("/opt/magnetar-venv"),
    prebaked_dir: Path = Path("/opt/magnetar-prebaked"),
) -> None:
    """Expose pre-baked binaries and reference/model caches to non-login SSH workers."""
    extra_bins = [str(p) for p in (tools_dir / "tools" / "bin", venv_dir / "bin") if p.is_dir()]
    if extra_bins:
        current = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
        merged = [*[b for b in extra_bins if b not in current], *current]
        os.environ["PATH"] = os.pathsep.join(merged)
    if prebaked_dir.is_dir():
        os.environ.setdefault("MAGNETAR_PREBAKED_DIR", str(prebaked_dir))
        pyensembl_cache = prebaked_dir / "cache" / "pyensembl"
        mhcflurry_cache = prebaked_dir / "cache" / "mhcflurry"
        vaxrank_cache = prebaked_dir / "cache" / "vaxrank"
        if pyensembl_cache.is_dir():
            os.environ.setdefault("PYENSEMBL_CACHE_DIR", str(pyensembl_cache))
        if mhcflurry_cache.is_dir():
            os.environ.setdefault("MHCFLURRY_DATA_DIR", str(mhcflurry_cache))
        if vaxrank_cache.is_dir():
            if not os.access(vaxrank_cache, os.W_OK):
                with suppress(OSError, subprocess.SubprocessError):
                    subprocess.run(["sudo", "chmod", "-R", "a+rwX", str(vaxrank_cache)], check=False, timeout=10)
            os.environ.setdefault("VAXRANK_REF_PEPTIDES_DIR", str(vaxrank_cache))


def _ensure_worker_dns(host: str = "storage.googleapis.com") -> None:
    """Verify cloud DNS resolution before staging; fall back to public DNS via NAT if stub/peered DNS fails."""
    import socket

    for attempt in range(3):
        try:
            socket.getaddrinfo(host, 443)
            return
        except OSError:
            if attempt < 2:
                time.sleep(2)
    with suppress(OSError, subprocess.SubprocessError):
        subprocess.run(
            [
                "sudo",
                "bash",
                "-c",
                "rm -f /etc/resolv.conf && printf 'nameserver 8.8.8.8\\nnameserver 8.8.4.4\\nnameserver 169.254.169.254\\n' > /etc/resolv.conf",
            ],
            check=False,
            timeout=10,
        )
    socket.getaddrinfo(host, 443)


def execute(config, bindings):
    """Bind only declared immutable inputs and write only within the assigned worker."""
    role = config["role"]
    base_role = fused_role_key(role)
    if is_align_chunk_role(role) and (
        config["wave1_chunk_stride"] < 2 or role != f"{base_role}_chunk_{config['wave1_chunk_offset']}"
    ):
        raise ValueError("Wave 1 chunk configuration disagrees with stage ID")
    tiny = config["tiny"]
    n = config["devices"]
    cpus = config["cpus"]
    inputs = config["inputs"]
    subset_contigs = tuple(config.get("subset_contigs") or ())
    stream = inputs["reads"] if (config.get("stream_reads") and not subset_contigs) else None
    prebaked = bool(config.get("native_prebaked"))
    if prebaked and not tiny:
        _activate_prebaked_environment()
    if not tiny:
        _ensure_worker_dns()
    out = Path(os.environ["RUNPLZ_OUT"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    tlog = StepTimingLog(out / "step-timings.jsonl")
    started = time.monotonic()
    monitor = None
    record: dict[str, Any] = {
        "role": role,
        "started": time.time(),
        "tool_image": PARABRICKS_IMAGE if (role in ("germline", "somatic", "somatic_shard", "call_phase_shard") or (n and role in ("normal", "tumor", "rna"))) else None,
    }
    with suppress(Exception):
        from runplz import hardware as rp_hardware

        record["hardware"] = rp_hardware.discover()
    ramdisk_budget: dict = {}
    ramdisk_path: str | None = None
    nvme_path = None if tiny else prepare_nvme_scratch()
    if not tiny and not nvme_path:
        ramdisk_path = prepare_ramdisk_scratch(
            config.get("host_gib", 0),
            role=role,
            budget_out=ramdisk_budget,
        )
    scratch_base = nvme_path or ramdisk_path or os.getenv("RUNPLZ_SCRATCH") or str(Path.home())
    if ramdisk_budget:
        record["scratch_budget"] = dict(ramdisk_budget)
    os.environ["TMPDIR"] = scratch_base
    orig_cwd = Path.cwd()
    with ExitStack() as scratch_stack:
        if ramdisk_path and ramdisk_budget.get("mounted_by_worker"):
            scratch_stack.callback(
                lambda p=ramdisk_path: subprocess.run(["sudo", "umount", p], check=False, timeout=15)
            )
        root = scratch_stack.enter_context(tempfile.TemporaryDirectory(dir=scratch_base, ignore_cleanup_errors=True))
        # LIFO order: leave `root` BEFORE TemporaryDirectory cleanup and ramdisk umount!
        scratch_stack.callback(lambda d=orig_cwd: os.chdir(d))
        os.chdir(root)
        try:
            if not tiny:
                if not prebaked:
                    run(
                        "sudo",
                        "apt-get",
                        "install",
                        "-y",
                        "-q",
                        "curl",
                        "gpg",
                        "libpango-1.0-0",
                        "libpangoft2-1.0-0",
                        "libharfbuzz-subset0",
                        "fonts-dejavu-core",
                    )
                if n:
                    monitor = subprocess.Popen(
                        [
                            "nvidia-smi",
                            "--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total",
                            "--format=csv",
                            "-l",
                            "10",
                            "-f",
                            str(out / "gpu.csv"),
                        ],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
            def prepare_reference(_):
                if not tiny and not prebaked:
                    run("bash", BASE / "bootstrap.sh", root, BASE / "linux-64.txt")
                    shutil.copy("versions.json", out / "versions.json")
                    os.environ["PATH"] = str(Path(root) / "tools" / "bin") + ":" + os.environ["PATH"]
                if role not in ("verify", "probe"):
                    reference(inputs, tiny)

            record["fetch_started"] = time.time()
            tasks = {}
            shard_call_regions = config.get("shard_padded_regions") or config.get("shard_regions")
            slice_bams = (
                role == "somatic_shard"
                and bool(shard_call_regions)
                and not tiny
                and "normal.bam" in bindings
                and "normal.bam.bai" in bindings
                and "tumor.bam" in bindings
                and "tumor.bam.bai" in bindings
            )
            defer_tumor_fetch = (
                role == "call_phase_shard"
                and not tiny
                and (should_overlap_hiphase(config, cpus) or bool(config.get("overlap_tumor_fetch")))
                and bool(bindings)
            )
            defer_rank_rna_fetch = (
                role == "rank_unified"
                and not tiny
                and bool(bindings)
            )
            deferred_tumor_bindings: dict = {}
            deferred_rna_bindings: dict = {}
            if bindings and slice_bams:
                # Fetch only the shard's BGZF byte ranges via BAI (~16-20 GiB vs 129 GiB full BAMs).
                other_bindings = {k: v for k, v in bindings.items() if k not in ("normal.bam", "normal.bam.bai", "tumor.bam", "tumor.bam.bai")}
                if other_bindings:
                    record["handoff_metrics"] = {}
                    tasks["handoff-meta"] = Task(
                        lambda _: fetch_handoff(other_bindings, Path(root), workers=2, metrics=record["handoff_metrics"]),
                        2, 4, scratch=4, transfers=2, priority=3,
                    )
                regions = [tuple(r) for r in shard_call_regions]
                tasks["slice-bams"] = Task(
                    lambda _: record.setdefault("slice_stats", slice_shard_bams(bindings, regions, Path(root), cpus=cpus)),
                    4, 8, scratch=40, transfers=2, priority=3,
                )
            elif bindings and defer_tumor_fetch:
                # Validate both assays before DeepVariant while overlapping the bulky tumor data.
                deferred_tumor_bindings = {
                    k: v for k, v in bindings.items()
                    if k.startswith("tumor_") and not k.endswith(".shard-counts.json")
                }
                normal_bindings = {k: v for k, v in bindings.items() if k not in deferred_tumor_bindings}
                normal_handoff_metrics: dict = {}
                tumor_handoff_metrics: dict = {}
                record["handoff_batches"] = {"normal": normal_handoff_metrics, "tumor": tumor_handoff_metrics}
                if normal_bindings:
                    total = sum(item["size"] for item in normal_bindings.values())
                    tasks["handoff-normal"] = Task(
                        lambda _: fetch_handoff(
                            normal_bindings, Path(root), workers=min(8, max(2, len(normal_bindings))), metrics=normal_handoff_metrics
                        ),
                        4, 8, scratch=(total >> 30) + 1, transfers=2, priority=3,
                    )
            elif bindings and defer_rank_rna_fetch:
                immediate_bindings, deferred_rna_bindings = partition_rank_unified_bindings(bindings)
                if deferred_rna_bindings:
                    immediate_metrics: dict = {}
                    rna_metrics: dict = {}
                    record["handoff_batches"] = {"immediate": immediate_metrics, "rna": rna_metrics}
                    total = sum(item["size"] for item in immediate_bindings.values())
                    tasks["handoff-immediate"] = Task(
                        lambda _: fetch_handoff(
                            immediate_bindings,
                            Path(root),
                            workers=min(8, max(2, len(immediate_bindings))),
                            metrics=immediate_metrics,
                        ),
                        4, 8, scratch=(total >> 30) + 1, transfers=2, priority=3,
                    )
                else:
                    total = sum(item["size"] for item in bindings.values())
                    record["handoff_metrics"] = {}
                    tasks["handoff"] = Task(
                        lambda _: fetch_handoff(
                            bindings, Path(root), workers=min(8, max(2, len(bindings))), metrics=record["handoff_metrics"]
                        ), 4, 8,
                        scratch=(total >> 30) + 1, transfers=2, priority=3,
                    )
            elif bindings:
                total = sum(item["size"] for item in bindings.values())
                record["handoff_metrics"] = {}
                tasks["handoff"] = Task(
                    lambda _: fetch_handoff(
                        bindings, Path(root), workers=min(8, max(2, len(bindings))), metrics=record["handoff_metrics"]
                    ), 4, 8,
                    scratch=(total >> 30) + 1, transfers=2, priority=3,
                )
            tasks["tools-reference"] = Task(prepare_reference, 6, 12, 32, 1, priority=2)
            if "reads" in inputs and not stream:
                if subset_contigs and base_role in ("normal", "tumor", "rna"):
                    from magnetar.cloud_pipeline import sharding as _sharding

                    subset_regions = _sharding.subset_contig_regions(subset_contigs)
                    tasks["reads"] = Task(
                        lambda _: record.setdefault(
                            "subset_slice_stats",
                            slice_remote_input_bam(
                                inputs["reads"],
                                inputs.get("reads_bai"),
                                subset_regions,
                                "input.bam",
                                cpus=cpus,
                            ),
                        ),
                        4,
                        8,
                        16,
                        1,
                    )
                else:
                    tasks["reads"] = Task(
                        lambda _: checked_fetch(inputs["reads"], "input.bam"),
                        2,
                        4,
                        (inputs["reads"].get("size", 0) >> 30) + 1,
                        1,
                    )
            if "gtf" in inputs and role != "probe":
                tasks["annotation"] = Task(
                    lambda _: prepare_gtf_input(inputs["gtf"], prebaked=prebaked),
                    1, 2, 2, 1,
                )
            if n:
                tasks["gpu-setup"] = Task(
                    lambda _: prepare_gpu(out, n, role not in ("rank", "rank_unified") and PARABRICKS_IMAGE, config["gpu"]),
                    4, 8, 60, 1, priority=2,
                )
            if role in ("rank", "evidence", "rank_unified"):
                if not prebaked:
                    tasks["models"] = Task(lambda _: prepare_rank(out, config), 6, 28, 80, 2, priority=2)
                elif not tiny:
                    def _verify_prebaked_rank(_):
                        verified_pins = verify_installed_ranking_pins(config.get("pins") or {})
                        (out / "ranking-pins-verified.json").write_text(
                            json.dumps(verified_pins, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8",
                        )
                        with (out / "ranking-versions.txt").open("w") as versions:
                            run(sys.executable, "-m", "pip", "freeze", stdout=versions)
                        if config["devices"]:
                            run(sys.executable, "-c", "import torch; assert torch.cuda.is_available()")
                    tasks["models"] = Task(_verify_prebaked_rank, 1, 2, 1, 0, priority=2)
            with tlog.step("setup_and_transfer") as st:
                if tiny:
                    for task in tasks.values():
                        task.run(None)
                else:
                    run_batch(
                        out,
                        config,
                        tasks,
                        tmpfs_reserved_gib=int(ramdisk_budget.get("tmpfs_gib", 0)) if ramdisk_path else 0,
                        scratch_budget_gib=int(ramdisk_budget.get("scratch_budget_gib", 800)) if ramdisk_budget else 800,
                    )
                if bindings:
                    st["input_bytes"] = sum(int(item.get("size", 0)) for item in bindings.values())
            record["ready"] = time.time()
            if base_role in ("normal", "tumor", "rna"):
                substep_timings: dict[str, Any] = {}
                if base_role == "rna" and not tiny:
                    with tlog.step("annotation"):
                        t_ann = time.monotonic()
                        genes = annotation()
                        substep_timings["annotation_s"] = round(time.monotonic() - t_ann, 3)
                else:
                    genes = {}
                record["stream_reads"] = bool(stream)
                quant_fastq = None
                if base_role == "rna" and config.get("reuse_rna_reads"):
                    quant_fastq = Path(root) / "primary-rna.fq"
                    scratch_stack.callback(quant_fastq.unlink, missing_ok=True)
                emit_telemetry("admit", f"align_{role}", requested={"cpu": cpus, **({"gpu": n} if n else {})})
                with tlog.step(f"align_{role}") as st:
                    t_aln = time.monotonic()
                    count = align(
                        base_role,
                        out,
                        cpus,
                        tiny,
                        stream,
                        devices=n,
                        emit_chr_shards=config.get("emit_chr_shards"),
                        use_gds=config.get("use_gds"),
                        out_format=config.get("wgs_format", "bam"),
                        gpu_align_chunks=int(config.get("gpu_align_chunks", 1) or 1),
                        patient=config.get("patient"),
                        read_stride=int(config.get("wave1_chunk_stride", 1) or 1),
                        read_offset=int(config.get("wave1_chunk_offset", 0) or 0),
                        dna_platform=config.get("dna_platform", "pacbio_hifi"),
                        quant_fastq=quant_fastq,
                    )
                    substep_timings["align_s"] = round(time.monotonic() - t_aln, 3)
                    st["details"] = {"reads": count}
                emit_telemetry("release", f"align_{role}")
                if not tiny and base_role == "rna":
                    with tlog.step("quantify_rna") as st:
                        q_timings = quantify(out, genes, cpus, quant_fastq=quant_fastq)
                        substep_timings.update(q_timings or {})
                        st["details"] = dict(q_timings or {})
                    shutil.copy(out / "expression.tsv", out / "gene-expression.tsv")
                record["substep_timings"] = substep_timings
            elif role == "call_phase_shard":
                if deferred_tumor_bindings:
                    with ThreadPoolExecutor(max_workers=1) as fetch_pool:
                        tumor_fut = fetch_pool.submit(
                            fetch_handoff,
                            deferred_tumor_bindings,
                            Path(root),
                            workers=2,
                            metrics=record["handoff_batches"]["tumor"],
                        )
                        count = call_phase_shard(out, config, bindings, tumor_fetch_future=tumor_fut)
                    record["handoff_metrics"] = combine_handoff_metrics(record["handoff_batches"])
                else:
                    count = call_phase_shard(out, config, bindings)
                summary_path = out / f"shard-summary-{config['shard_id']}.json"
                if summary_path.is_file():
                    record["shard_summary"] = json.loads(summary_path.read_text())
            elif role == "probe":
                probe_dir = os.environ.get("MAGNETAR_PREBAKED_DIR") if prebaked else None
                probe_report = run_worker_probe_canary(out, inputs, config, prebaked_dir=probe_dir)
                record["probe"] = probe_report
                count = max(1, n)
            elif role == "verify":
                count = verify(out)
            elif role == "phase":
                count = phase(out, cpus, config.get("phase_checkpoint"), patient=config.get("patient"))
            elif role in ("germline", "somatic", "somatic_shard"):
                interval_bed = None
                out_vcf_name = None
                if role == "somatic_shard":
                    regions = config.get("shard_padded_regions") or config.get("shard_regions") or []
                    if not regions:
                        raise ValueError("somatic_shard requires non-empty shard_regions")
                    interval_bed = Path("shard.bed")
                    interval_bed.write_text("".join(f"{c}\t{s}\t{e}\n" for c, s, e in regions))
                    out_vcf_name = f"{config['shard_id']}.vcf.gz" if config.get("shard_id") else "somatic.vcf.gz"
                decode_threads = max(4, min(24, cpus // 4))
                if role == "germline":
                    in_normal = resolve_alignment_for_tool("normal", reference_fasta="ref.fa", decode_threads=decode_threads)
                    in_tumor = "tumor.bam"
                else:
                    bed_for_cram = interval_bed if (role == "somatic_shard" and Path("normal.cram").is_file()) else None
                    in_normal, in_tumor = parallel(
                        lambda: resolve_alignment_for_tool(
                            "normal", reference_fasta="ref.fa", decode_threads=decode_threads, interval_bed=bed_for_cram,
                        ),
                        lambda: resolve_alignment_for_tool(
                            "tumor", reference_fasta="ref.fa", decode_threads=decode_threads, interval_bed=bed_for_cram,
                        ),
                    )
                count = call(
                    role, n, out, tiny, config["host_gib"], config["max_partitions"],
                    gpu=config["gpu"], cpus=cpus, interval_bed=interval_bed, output_vcf_name=out_vcf_name,
                    in_normal=in_normal,
                    in_tumor=in_tumor,
                )
                record["caller_s"] = json.loads((out / "caller-timing.json").read_text())["elapsed_s"]
                if role == "somatic":
                    record["fingerprint"] = json.loads((out / "somatic-fingerprint.json").read_text())
            elif role == "somatic_gather":
                shard_vcfs = sorted(str(p) for p in Path.cwd().glob("*.vcf.gz"))
                count = gather_somatic_shards(
                    shard_vcfs,
                    out,
                    cpus,
                    shard_specs=config.get("shard_specs"),
                    contig_order=config.get("contig_order"),
                )
                record["fingerprint"] = json.loads((out / "somatic-fingerprint.json").read_text())
            elif role == "evidence":
                record["transport"] = extract(out, config, bindings)
                count = record["transport"]["count"]
            elif role == "rank":
                count = rank(out, config, bindings)
            elif role == "rank_unified":
                if deferred_rna_bindings:
                    with ThreadPoolExecutor(max_workers=1) as fetch_pool:
                        rna_fut = fetch_pool.submit(
                            fetch_handoff,
                            deferred_rna_bindings,
                            Path(root),
                            workers=min(2, len(deferred_rna_bindings)),
                            metrics=record["handoff_batches"]["rna"],
                        )
                        count = rank_unified(
                            out,
                            config,
                            bindings,
                            timing_log=tlog,
                            rna_fetch_future=rna_fut,
                        )
                    record["handoff_metrics"] = combine_handoff_metrics(record["handoff_batches"])
                else:
                    count = rank_unified(out, config, bindings, timing_log=tlog)
            else:
                raise ValueError("Unknown benchmark role")
            if not count and role != "somatic_shard":
                raise RuntimeError(f"Empty {role} result")
            with tlog.step("publication") as st:
                record.update(elapsed_s=round(time.monotonic() - started, 3), count=count, ended=time.time())
                record["step_timings"] = tlog.timings
                pub_check = verify_stage_publication_outputs(
                    out,
                    role=role,
                    required_files=config["required"],
                    metrics_payload=record,
                )
                from magnetar.yaml_io import write_yaml

                record["publication_bytes"] = pub_check["total_bytes"]
                st["output_bytes"] = pub_check["total_bytes"]
                write_yaml(record, out / "metrics.yaml")
            # runplz can publish the full trace remotely without copying it
            # to the driver. Return just this bounded batch's scheduling events.
            if (out / "admission.jsonl").is_file():
                record["admission"] = [json.loads(line) for line in (out / "admission.jsonl").read_text().splitlines()]
            if role == "phase" and config.get("phase_checkpoint"):
                record["checkpoint_receipt"] = json.loads((out / "phase-checkpoint.json").read_text())
            return record
        finally:
            if monitor:
                monitor.terminate()
                monitor.wait(timeout=20)
            os.chdir(BASE)
