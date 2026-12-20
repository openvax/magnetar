"""Run the specific COLO829 comparison with the Magnetar scheduler and runplz."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import runpy
import shutil
import subprocess
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from runplz import FlexStart, storage
from runplz.storage import publication

import magnetar
from examples.colo829 import evidence, worker
from magnetar.dispatch import dispatch_ready, observe_run
from magnetar.handoff import ReceiptHandoff, checkpoint_prefix, plan_handoff
from magnetar.io import named_run_metadata
from magnetar.locality import Flow, Locality, Route, Site
from magnetar.manifest import load_patient_manifest
from magnetar.matching import capability_rank_key, plan_dag_locality
from magnetar.operations import worker_decision
from magnetar.placement import PlacementPool
from magnetar.preflight import run_preflight_checks
from magnetar.workflow import BackendRuntimeConfig, ResourceProfile, StageSpec, WorkflowSpec, save_workflow_spec

HERE = Path(__file__).resolve().parent
# CPU, host memory, GPU model, GPU count, hourly USD before disk.
SHAPES = {
    "c3-standard-176": (176, 704, None, 0, 8.88),
    "c3-standard-176-lssd": (176, 704, None, 0, 10.20),
    # Include the four attached T4s ($0.35 per GPU-hour).
    "n1-highmem-32": (32, 208, "T4", 2, 2.60),
    "n1-highmem-64": (64, 416, "T4", 4, 5.19),
    "n1-highmem-96": (96, 624, "T4", 4, 7.08),
    "n2-standard-64": (64, 256, None, 0, 3.11),
    "a3-highgpu-2g": (52, 468, "H100", 2, 14.00),
    "a2-highgpu-4g": (48, 340, "A100", 4, 14.70),
    "g2-standard-96": (96, 384, "L4", 8, 8.01),
    "g2-standard-24": (24, 96, "L4", 2, 2.01),
    # RTX PRO 6000 Blackwell (48 Turin vCPUs/GPU, Parabricks 4.6 SM120 supported).
    "g4-standard-96": (96, 360, "G4", 2, 7.80),
    "g4-standard-192": (192, 720, "G4", 4, 15.60),
}
# Highest observed COLO829 cgroup memory.peak (GiB) for this release,
# stage, machine, process count and CPU threads per GPU stream.
MEASURED_IMAGE = "nvcr.io/nvidia/clara/clara-parabricks:4.6.0-1"
MEASURED_PEAK_GIB = {
    ("germline", "n1-highmem-96", 2, 8): 300.93,
    ("germline", "n1-highmem-64", 2, 8): 273.84,
    ("germline", "n1-highmem-96", 4, 8): 318.93,
    ("somatic", "n1-highmem-64", 1, 8): 236.13,
}
ALIGN = ("normal", "tumor", "rna")
TEMP = (*ALIGN, "evidence")
READS = {role: [role + ".bam", role + ".bam.bai"] for role in ALIGN}
DEPS = {
    "normal": (),
    "tumor": (),
    "rna": (),
    "germline": ("normal",),
    "somatic": ("normal", "tumor"),
    "phase": ("normal", "tumor", "germline"),
    "evidence": ("somatic", "phase", "rna"),
    "rank": ("evidence", "rna"),
    "verify": ALIGN,
    "probe": (),
}
FILES = {
    **READS,
    "rna": READS["rna"] + ["expression.tsv"],
    "germline": ["germline.vcf.gz", "germline.vcf.gz.tbi"],
    "somatic": ["somatic.vcf.gz", "somatic.vcf.gz.tbi"],
    "phase": ["phased.vcf.gz", "phased.vcf.gz.tbi", "sv.vcf.gz", "sv.vcf.gz.tbi", "phase.tsv"],
    "evidence": ["rna-evidence.bin", "coding.vcf.gz", "coding.vcf.gz.tbi", "germline-context.vcf"],
    "rank": [
        "all-five/ranked.csv",
        "all-five/epitopes.tsv.gz",
        "all-five/isovar.csv",
        "all-five/dossier.json",
        "unc-loh/ranked.csv",
        "unc-loh/isovar.csv",
        "audit.json",
    ],
    "verify": ["verified.txt"],
    "probe": ["devices.txt", "image.json"],
}


# Hardware preferences are per stage. A low-memory ranking worker is
# never a substitute for a paired whole-genome caller.
PROFILES = {
    "somatic": ("A100", "L4", "T4"),
    "probe": ("A100", "L4", "T4"),
    "germline": ("T4", "L4"),
    "rank": ("T4", "L4"),
}


def profiles(role, allow_remote):
    if allow_remote and role in ("somatic", "probe"):
        return (*PROFILES[role], "H100")
    return PROFILES[role]


def allocations(accelerator, *, deepvariant_t4_cpus=None):
    if deepvariant_t4_cpus is not None and (accelerator != "T4" or deepvariant_t4_cpus not in (64, 96)):
        raise ValueError("DeepVariant T4 CPU selection requires --accelerator T4 and 64 or 96 vCPUs")
    if accelerator == "auto":
        primary = allocations("A100")
        for role, preferences in PROFILES.items():
            primary[role] = allocations(preferences[0])[role]
        return primary
    # No VM reuse, job retries or preemptible capacity. Per-worker duration is a hard GCE deadline.
    cpu = "c3-standard-176"
    gpu = {
        "H100": "a3-highgpu-2g",
        "G4": "g4-standard-192",
        "A100": "a2-highgpu-4g",
        "L4": "g2-standard-96",
        "T4": "n1-highmem-64",
    }[accelerator]
    t4 = accelerator == "T4"
    return {
        "normal": (cpu, 115),
        "tumor": (cpu, 115),
        "rna": ("n2-standard-64", 155),
        "germline": (
            "g4-standard-192"
            if accelerator == "G4"
            else (f"n1-highmem-{deepvariant_t4_cpus or 96}" if accelerator != "L4" else "g2-standard-96"),
            110,
        ),
        "somatic": (gpu, 240 if t4 else 210),
        "phase": (cpu, 110),
        "evidence": ("n2-standard-64", 100),
        # The two concurrent HLA conditions each use exactly one CUDA device.
        "rank": ("n1-highmem-32" if accelerator not in ("L4", "G4") else "g2-standard-24", 155),
        "rank_unified": ("g2-standard-24", 60),
        "probe": (gpu, 25),
        "verify": ("n2-standard-64", 15),
    }


def budget(roles, accelerator, prior, limit, *, deepvariant_t4_cpus=None, allow_remote=False):
    if not all(math.isfinite(x) and x >= 0 for x in (prior, limit)) or limit > 200:
        raise ValueError("Invalid spending limit")
    sizes = allocations(accelerator, deepvariant_t4_cpus=deepvariant_t4_cpus)

    def upper(shape, minutes):
        return math.ceil((SHAPES[shape][4] + 0.24) * (minutes + 2) / 60 * 100) / 100

    # A fallback is allowed only when no worker was created.
    costs = {
        k: max(upper(*allocations(gpu)[k]) for gpu in profiles(k, allow_remote))
        if accelerator == "auto" and k in PROFILES else upper(*sizes[k])
        for k in roles
    }
    total = round(sum(costs.values()) + prior + 25, 2)
    if total > limit:
        raise ValueError(f"Plan including earlier spend and reserve exceeds limit ({total:.2f} USD)")
    return {
        "workers_usd": costs,
        "prior_usd": prior,
        "storage_network_and_contingency_usd": 25,
        "planned_upper_usd": total,
        "limit_usd": limit,
    }


def fixture(folder):
    ref = "".join(random.Random(321).choices("ACGT", k=20000))
    (folder / "ref.fa").write_text(">chr1\n" + ref + "\n")
    for role in ALIGN:
        sam = "@HD\tVN:1.6\tSO:unknown\n"
        for i in range(8):
            sam += f"{role}_{i}\t4\t*\t0\t0\t*\t*\t0\t0\t{ref[3000:5000]}\t{'I' * 2000}\tMM:Z:C+m,0;\tML:B:C,200\n"
        subprocess.run(
            ["samtools", "view", "-bo", str(folder / (role + ".bam")), "-"], input=sam, text=True, check=True
        )
    return {
        k: {
            "local": p,
            "size": (folder / p).stat().st_size,
            "sha256": hashlib.sha256((folder / p).read_bytes()).hexdigest(),
        }
        for k, p in {"ref": "ref.fa", **{s: s + ".bam" for s in ALIGN}}.items()
    }


def source(uri):
    if not uri.startswith("gs://") or any(c in uri for c in "#?*[]"):
        raise ValueError("Require concrete GCS input objects")
    info = json.loads(
        subprocess.check_output(
            [
                "gcloud",
                "storage",
                "objects",
                "describe",
                uri,
                "--format=json(generation,size,crc32c_hash)",
            ],
            timeout=45,
        )
    )
    if not info["generation"] or int(info["size"]) <= 0:
        raise ValueError("Expected nonempty versioned input")
    return {
        "uri": uri,
        "size": int(info["size"]),
        "version": str(info["generation"]),
        "crc32c": info.get("crc32c_hash"),
    }


def verify_sources(path, dest):
    manifest = load_patient_manifest(path)
    if manifest.patient_id != "COLO829" or len(manifest.assays) != 3:
        raise ValueError("This benchmark only supports the three COLO829 v7 inputs")
    reads = {("rna" if a.assay_type == "bulk_rna" else a.role): a.bam or a.ubam for a in manifest.assays}
    if set(reads) != set(ALIGN) or any(not a.realign for a in manifest.assays):
        raise ValueError("Expected normal, tumor and RNA with explicit realignment")
    data = {**reads, "ref": manifest.reference_fasta, "gtf": manifest.annotation_gtf}
    for bucket in {s.split("/")[2] for s in [*data.values(), dest]}:
        location = (
            subprocess.check_output(
                ["gcloud", "storage", "buckets", "describe", "gs://" + bucket, "--format=value(location)"],
                text=True,
                timeout=45,
            )
            .strip()
            .lower()
        )
        if location != "us-east1":
            raise ValueError("All source and destination buckets must be in us-east1")
    checked = {name: source(uri) for name, uri in reads.items()}
    report = run_preflight_checks(manifest, strict=True, allow_realign=True)
    if not report.ok or report.headers_checked != 3 or report.skipped_checks:
        raise ValueError("Incomplete input verification")
    pinned = {name: source(uri) for name, uri in data.items()}
    if any(pinned[name] != item for name, item in checked.items()):
        raise ValueError("BAM generation changed during preflight")
    return pinned


def build(root, roles, args, metadata):
    local = args.mode == "fixture"
    prefix = "/workspace/published" if local else args.storage.rstrip("/") + "/scratch"
    rt = BackendRuntimeConfig(
        backend="local" if local else "gcp",
        handoff_root=prefix,
        max_workers=4,
        handoff_grace_seconds=0,
        gcp_project=args.project,
        gcp_zone=args.zone,
        gcp_boot_disk_type="pd-ssd",
        max_gpus=16,
    )
    sizes = allocations(args.accelerator, deepvariant_t4_cpus=getattr(args, "deepvariant_t4_cpus", None))
    stages = []
    for role in roles:
        shape, minutes = sizes[role]
        cpu, memory, model, n, _ = SHAPES[shape]
        deps = DEPS[role]
        required = READS[role] if local and role in ALIGN else FILES[role]
        inputs = []
        for parent in deps:
            if role == "evidence" and parent == "phase":
                inputs.extend(worker.PHASE_INPUTS)
            else:
                inputs.extend(READS[parent] if local else FILES[parent])
        if model == "H100" and not local and (
            role not in ("somatic", "probe") or not getattr(args, "h100_subnet", None)
        ):
            raise ValueError("A remote H100 needs an approved private subnet")
        resources = ResourceProfile(
            min_cpu=2 if local else cpu,
            min_memory_gb=2 if local else memory,
            gpu=model,
            min_gpus=max(1, n),
            min_disk_gb=1000,
            timeout_seconds=minutes * 60,
        )
        params = {"shape": shape}
        if model == "H100" and not local:
            params["compute_region"] = "us-central1"
        if args.accelerator == "auto" and not local and role in PROFILES:
            options = profiles(role, bool(getattr(args, "h100_subnet", None)))
            params["placement_shapes"] = ",".join(allocations(g)[role][0] for g in options)
        if role == "germline" and not local:
            params["max_partitions"] = str(getattr(args, "deepvariant_max_partitions", worker.DEFAULT_DV_PARTITIONS))
        stages.append(
            StageSpec(
                role,
                tool=role,
                container_image=args.image if local else "ubuntu:24.04",
                resources=resources,
                depends_on=deps,
                inputs={p: p for p in inputs},
                outputs={p: p for p in required},
                temp_outputs=tuple(required) if role in TEMP else (),
                params=params,
                command_template=("python", "job.py", role),
            )
        )
    return WorkflowSpec(
        "magnetar-colo829", "COLO829", stages=tuple(stages), runtime=rt, metadata=metadata, output_uri=str(root)
    )


def prepare_code(folder, stream_reads=False):
    folder.mkdir()
    # Ship only the package, the checked-in recipe and public fixture data.
    package = Path(magnetar.__file__).parent
    shutil.copytree(package, folder / "magnetar", ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".*"))
    for name in ("worker.py", "evidence.py", "sharding.py", "fusion_input.py", "bootstrap.sh", "gpu.sh", "linux-64.txt"):
        shutil.copyfile(HERE / name, folder / name)
    deps = ["runplz==5.15.0"]
    if stream_reads:
        deps.append("google-crc32c==1.9.1")
    (folder / "pyproject.toml").write_text(
        '[build-system]\nrequires=["setuptools>=68"]\nbuild-backend="setuptools.build_meta"\n'
        '[project]\nname="magnetar-benchmark"\nversion="0.1"\nrequires-python=">=3.11"\n'
        f'dependencies={json.dumps(deps)}\n[tool.setuptools.packages.find]\ninclude=["magnetar*"]\n'
    )


def stage_accelerator(role: str):
    """Capability-based runplz 5.15+ Accelerator request for COLO829 GPU stages."""
    from runplz import Accelerator

    if role in ("somatic", "probe"):
        # Parabricks 4.6 DeepSomatic benefits from Ampere+/Blackwell bf16/tf32 with >=24 GB VRAM.
        return Accelerator(
            kind="gpu",
            runtimes=("cuda",),
            min_memory_gb=24,
            count=2,
            features=("bf16",),
            min_cuda_cc=(8, 0),
        )
    if role == "germline":
        return Accelerator(
            kind="gpu",
            runtimes=("cuda",),
            min_memory_gb=16,
            count=2,
            min_cuda_cc=(7, 5),
        )
    if role in ("rank", "rank_unified"):
        return Accelerator(
            kind="gpu",
            runtimes=("cuda",),
            min_memory_gb=16,
            count=1 if role == "rank_unified" else 2,
            min_cuda_cc=(7, 5),
        )
    return None


def plan_colo829_locality(
    spec,
    data,
    *,
    home_region="us-east1",
    remote_region="us-central1",
    rate_usd_per_gib=0.02,
    max_usd=5.32,
):
    """Compare local alignment + remote BAM transfer vs. streaming raw DNA to a GPU-rich region."""
    home = f"gcp/{home_region}"
    remote = f"gcp/{remote_region}"
    routes = (
        Route(Site("gcp", home_region), Site("gcp", remote_region), rate_usd_per_gib),
        Route(Site("gcp", remote_region), Site("gcp", home_region), rate_usd_per_gib),
    )
    stage_ids = {s.stage_id for s in spec.stages}
    # Somatic targets GPU-rich region; DNA alignments + germline + phase can colocate with it.
    candidates = {}
    for sid in stage_ids:
        if sid == "somatic":
            candidates[sid] = (remote,)
        elif sid in ("normal", "tumor", "germline", "phase"):
            candidates[sid] = (home, remote)
        else:
            candidates[sid] = (home,)
    normal_raw = int(data.get("normal", {}).get("size", 58 << 30))
    tumor_raw = int(data.get("tumor", {}).get("size", 55 << 30))
    ref_size = int(data.get("ref", {}).get("size", 3 << 30))
    # Aligned HiFi BAMs are ~1.15x raw uBAM size; VCFs are <300 MiB.
    normal_bam = int(normal_raw * 1.15)
    tumor_bam = int(tumor_raw * 1.15)
    vcf_bytes = 300 << 20
    external_reads = {
        sid: size
        for sid, size in (
            ("normal", normal_raw + ref_size),
            ("tumor", tumor_raw + ref_size),
            ("germline", ref_size),
            ("somatic", ref_size),
            ("phase", ref_size),
        )
        if sid in stage_ids
    }
    edge_bytes = {
        edge: size
        for edge, size in (
            (("normal", "germline"), normal_bam),
            (("normal", "somatic"), normal_bam),
            (("tumor", "somatic"), tumor_bam),
            (("normal", "phase"), normal_bam),
            (("tumor", "phase"), tumor_bam),
            (("germline", "phase"), vcf_bytes),
            (("somatic", "evidence"), vcf_bytes),
            (("phase", "evidence"), vcf_bytes),
            (("somatic", "rank_unified"), vcf_bytes),
            (("phase", "rank_unified"), vcf_bytes),
        )
        if edge[0] in stage_ids and edge[1] in stage_ids
    }
    final_writes = {
        sid: vcf_bytes for sid in ("germline", "somatic", "phase") if sid in stage_ids
    }
    return plan_dag_locality(
        spec,
        home=home,
        candidate_regions=candidates,
        external_reads=external_reads,
        edge_bytes=edge_bytes,
        final_writes=final_writes,
        routes=routes,
        max_usd=max_usd,
    )


def check_gcs_soft_delete(bucket_uri: str) -> int:
    """Return GCS bucket soft-delete retention in seconds (0 = safe for parallel composite uploads)."""
    bucket = bucket_uri.split("/")[2]
    raw = subprocess.check_output(
        ["gcloud", "storage", "buckets", "describe", "gs://" + bucket, "--format=value(softDeletePolicy.retentionDurationSeconds)"],
        text=True,
        timeout=30,
    ).strip()
    return int(raw) if raw.isdigit() else 0


def result_prefix(spec, args, role):
    base = "/workspace/published" if spec.runtime.backend == "local" else args.storage.rstrip("/")
    return base + "/" + spec.metadata["run_id"] + "/" + role


def handoffs(stages, spec, args):
    plans = plan_handoff(stages, spec.runtime.handoff_root, spec.metadata["run_id"])
    for role, plan in plans.items():
        # Callsets feed downstream stages directly from their retained publication.
        if role not in TEMP:
            plan["prefix"] = result_prefix(spec, args, role)
    # Only this worker publishes an immutable subset before the rest of its
    # outputs. A scatter or a retry would need a distinct marker per attempt.
    needed = plans.get("phase", {}).get("files", {}).get("evidence", {})
    if (
        spec.runtime.backend == "gcp"
        and spec.runtime.max_workers > 1
        and needed.keys() == {"None"}
        and set(needed["None"]) == set(worker.PHASE_INPUTS)
        and all(
            stages[key]["tool"] == key
            and not stages[key].get("scatter_by")
            and not stages[key].get("scatter_items")
            and not stages[key].get("retries")
            for key in ("phase", "evidence")
        )
    ):
        plans["phase"]["checkpoint"] = {
            "prefix": checkpoint_prefix(spec.runtime.handoff_root, "phase"),
            "run_id": spec.metadata["run_id"],
            "attempt_id": uuid.uuid4().hex,
        }
    return plans


def bind_stage(folder, spec, stage, args, data, links, stages):
    """Compile independent jobs, then admit a single placement at a time."""
    if "placement_shapes" not in stage.params:
        return bind(folder, spec, stage, args, data, links)
    role = stage.stage_id
    choices = []
    request = stages[role]["resources"]
    options = profiles(role, bool(getattr(args, "h100_subnet", None)))
    for gpu in options:
        shape, minutes = allocations(gpu)[role]
        cpu, ram, model, n, _ = SHAPES[shape]
        params = {**stage.params, "shape": shape}
        if gpu == "H100":
            params["compute_region"] = "us-central1"
        variant = replace(
            stage, params=params,
            resources=replace(stage.resources, min_cpu=cpu, min_memory_gb=ram, gpu=model,
                              min_gpus=n, timeout_seconds=minutes * 60),
        )
        fn = bind(folder, spec, variant, args, data, links, suffix="_" + gpu)
        plan = json.loads((folder.parent / f"{role}_{gpu}.plan.json").read_text())
        choices.append((fn, plan))
        # Charge the maximum in each dimension, including while moving
        # between configurations. The concrete jobs keep their exact sizes.
        for key in ("min_cpu", "min_memory_gb", "min_gpus"):
            request[key] = max(request[key], getattr(variant.resources, key))
    path = folder.parent / f"{role}.placements.jsonl"
    discover = args.mode in ("probe", "full")
    fast_profile = getattr(args, "pipeline_profile", "legacy") == "fast"
    rank_key = (
        (lambda candidate, _plan: capability_rank_key(candidate, bottleneck="cpu_bound"))
        if fast_profile and role in ("somatic", "probe")
        else None
    )
    if "H100" not in options:
        return PlacementPool(choices, path, discover=discover, rank_key=rank_key)
    home, remote = Site("gcp", "us-east1"), Site("gcp", "us-central1")
    # Bound return traffic using the worker's publication ceiling. Reserve
    # the same conservative per-GiB allowance in both directions.
    output_limit = 10 << 30
    policy = Locality(
        (home, remote), (Route(home, remote, 0.02), Route(remote, home, 0.02)),
        REMOTE_LIMIT + output_limit, 5.32,
    )

    def inventory(bindings):
        yield Flow(home, data["ref"]["size"])
        for item in bindings.values():
            yield Flow(home, item["size"])
        yield Flow(home, output_limit, "write")

    def authorize(plan, bindings):
        if plan["candidates"][0]["region"] == "us-central1":
            if "regional_transfer" not in plan:
                raise ValueError("Missing remote data contract")
            if role == "somatic":
                record_transfer(folder.parent, bindings, data["ref"])
            elif bindings or not data["ref"].get("version"):
                raise ValueError("Unexpected probe inputs")

    return PlacementPool(
        choices, path, locality=policy, flows=inventory, before_submit=authorize, discover=discover, rank_key=rank_key,
    )


def bind(folder, spec, stage, args, data, links, *, suffix=""):
    role = stage.stage_id
    local = spec.runtime.backend == "local"
    gpu = stage.resources.gpu
    uses_gpu = stage.resources.uses_gpu
    shape = stage.params.get("shape", "")
    is_g4 = gpu == "G4" or shape.startswith("g4-")
    family = "ubuntu-accelerator-2404-amd64-with-nvidia-580" if uses_gpu else "ubuntu-2404-lts-amd64"
    gcp = {
        "project": args.project,
        "zone": "us-east1-b" if gpu == "A100" else args.zone,
        "subnet": args.subnet,
        "no_address": True,
        "iap_tunnel": True,
        "scopes": "storage-rw",
        "machine_type": shape or None,
        "image_family": family,
        "image_project": "ubuntu-os-accelerator-images" if uses_gpu else "ubuntu-os-cloud",
        "use_docker": False,
        "boot_disk_type": "hyperdisk-balanced" if is_g4 else "pd-ssd",
        "boot_disk_gb": 1000,
        # Retry confirmed placement shortages only, never a started job.
        "capacity_wait_seconds": 120 if uses_gpu and role != "probe" and not suffix else 0,
        "fallback_zones": tuple(
            z for z in ("us-east1-b", "us-east1-c", "us-east1-d") if z != args.zone and gpu != "A100"
        ),
    }
    remote = stage.params.get("compute_region")
    if remote:
        if (
            local or remote != "us-central1" or gpu != "H100"
            or role not in ("somatic", "probe") or not args.h100_subnet
        ):
            raise ValueError("Unapproved regional worker")
        provision = getattr(args, "h100_provisioning", "flex_start")
        if provision not in ("spot", "flex_start"):
            raise ValueError("Unsupported H100 provisioning")
        gcp.update(
            zone="us-central1-a", fallback_zones=("us-central1-b", "us-central1-c"),
            subnet=args.h100_subnet, spot=provision == "spot", capacity_wait_seconds=0,
            flex_start=FlexStart(660, stage.resources.timeout_seconds) if provision == "flex_start" else None,
        )
    results = result_prefix(spec, args, role)
    primary = links[role]["prefix"] if role in links else results
    if role in TEMP:
        rules = storage.RetentionProfile("magnetar", {"default": (primary, 0), "reports": (results, None)})
        names = tuple(stage.outputs.values())
        outputs = [rules.output("default", include=names), rules.output("reports", exclude=names)]
    else:
        outputs = [storage.output(primary)]
    inputs = data.copy() if role == "probe" and not remote else {}
    if remote and role == "probe":
        inputs["ref"] = data["ref"]
    if role in ALIGN:
        inputs["reads"] = data[role]
    if role not in ("verify", "probe"):
        inputs["ref"] = data["ref"]
    if not local and role in ("rna", "evidence"):
        inputs["gtf"] = data["gtf"]
    config = {
        "role": role,
        "tiny": local,
        "inputs": inputs,
        "required": list(stage.outputs.values()),
        "devices": stage.resources.min_gpus if gpu else 0,
        "gpu": gpu,
        "gpu_gib": {"T4": 15, "L4": 22, "A100": 40, "H100": 80, "G4": 96, None: 0}[gpu],
        "cpus": stage.resources.min_cpu,
        "host_gib": stage.resources.min_memory_gb,
        "stream_reads": role in ALIGN and getattr(args, "stream_reads", False),
    }
    if role in ("rank", "evidence", "rank_unified"):
        use_latest = getattr(args, "pipeline_profile", "legacy") == "fast"
        config["pins"] = evidence.LATEST_PINS if use_latest else evidence.PINS
    if getattr(args, "native_image", None):
        config["native_prebaked"] = True
    worker_env = {}
    if getattr(args, "pipeline_profile", "legacy") == "fast":
        worker_env["RUNPLZ_TELEMETRY"] = "1"
    composite_parts = getattr(args, "gcs_composite_parts", 0)
    if composite_parts and not local:
        worker_env["RUNPLZ_GCS_COMPOSITE_PARTS"] = str(composite_parts)
    if role == "phase" and links.get(role, {}).get("checkpoint"):
        config["phase_checkpoint"] = links[role]["checkpoint"]
    caller = None
    if not local and role in ("germline", "somatic"):
        tool = "deepvariant" if role == "germline" else "deepsomatic"
        max_partitions = int(stage.params.get("max_partitions", worker.DEFAULT_DV_PARTITIONS))
        caller = worker.caller_plan(
            tool, stage.resources.min_gpus, stage.resources.min_memory_gb, max_partitions,
            gpu=gpu, cpus=stage.resources.min_cpu,
        )
        config["max_partitions"] = max_partitions
    # runplz loads decorated functions by file path on both sides.
    fn_options = dict(stage.resources.runplz_options())
    if worker_env:
        fn_options["env"] = worker_env
    entry = folder / ("job_" + role + suffix + ".py")
    entry.write_text(f"""from runplz import Accelerator, App, FlexStart, GcpConfig, Image, storage
app = App("magnetar-{role}",gcp_config={("GcpConfig(**" + repr(gcp) + ")") if not local else "None"})
outputs = [storage.OutputDestination.from_dict(d) for d in {[d.to_dict() for d in outputs]!r}]
@app.function(image=Image.from_registry({stage.container_image!r}), stage={role!r}, outputs=outputs,
              **{fn_options!r})
def execute(bindings):
    import worker
    return worker.execute({config!r}, bindings)
""")
    mod = runpy.run_path(str(entry))
    app, fn = mod["app"], mod["execute"]
    lifetime = None if local else stage.resources.timeout_seconds
    app.bind(
        spec.runtime.backend,
        repo_root=folder,
        outputs_dir="out",
        group_id=spec.metadata["run_id"],
        worker_lifetime_seconds=lifetime,
    )
    if not local:
        plan = fn.plan("gcp", worker_lifetime_seconds=lifetime)
        bound = plan["worker"]["lifetime"]
        if remote:
            for c in plan["candidates"]:
                if (
                    c["machine"] != "a3-highgpu-2g" or c["gpu"] != "H100" or c["gpu_count"] != 2
                    or c["provisioning"] != provision
                ):
                    raise ValueError("Unexpected remote GPU placement")
            expected = sorted(READS["normal"] + READS["tumor"]) if role == "somatic" else []
            if sorted(stage.inputs) != expected or set(inputs) != {"ref"}:
                raise ValueError("Unexpected remote inputs")
            plan["regional_transfer"] = {
                "source": "us-east1", "destination": remote, "files": [*expected, "ref"],
                "reference_bytes": inputs["ref"]["size"], "max_bytes": REMOTE_LIMIT,
            }
        if (
            bound["termination_action"] != "DELETE"
            or bound["worker_lifetime_seconds"] != lifetime
            or not bound["survives_launcher_loss"]
            or not plan["ok"]
            or any(c["gpu_count"] != stage.resources.min_gpus for c in plan["candidates"] if gpu)
            or plan["worker"].get("error")
            or not plan["candidates"]
            or any(c["machine"] != stage.params["shape"] or c["region"] != (remote or "us-east1") for c in plan["candidates"])
        ):
            raise ValueError(str(plan["worker"]))
        # runplz may leave CPU and RAM unknown for pinned N1 highmem.
        # Fill only from the exact shape after confirming the machine ID.
        cpu, ram, _, _, _ = SHAPES[stage.params["shape"]]
        for c in plan["candidates"]:
            if c["vcpus"] not in (None, cpu) or c["memory_gb"] not in (None, ram):
                raise ValueError("Pinned shape disagrees with runplz")
            if c["vcpus"] is None or c["memory_gb"] is None:
                c.update(vcpus=cpu, memory_gb=ram, hardware_source="recipe")
        if "phase_checkpoint" in config:
            plan["checkpoint"] = {"consumer": "evidence", "files": list(worker.PHASE_INPUTS)}
        if caller:
            key = (role, stage.params["shape"], caller["partitions"], caller["cpu_threads_per_stream"])
            peak = MEASURED_PEAK_GIB.get(key) if worker.IMAGE == MEASURED_IMAGE else None
            plan["caller"] = {**caller, "image": worker.IMAGE, "prior_peak_gib": peak}
        (folder.parent / (role + suffix + ".plan.json")).write_text(json.dumps(plan, indent=2))
    return fn


def read_phase_manifest(marker):
    # The GCP driver authenticates with gcloud for preflight. It may have no
    # application-default credentials. Never forward its token to the worker.
    if marker.uri.startswith("gs://"):
        try:
            result = subprocess.run(
                ["gcloud", "storage", "cat", marker.uri], capture_output=True, timeout=15, check=False,
            )
        except subprocess.TimeoutExpired:
            return None
        # Missing or unreadable checkpoint: wait for the ordinary stage receipt.
        if result.returncode:
            return None
        return json.loads(result.stdout)
    try:
        with marker.open() as stream:
            return json.load(stream)
    except storage.StorageNotFoundError:
        return None


REMOTE_LIMIT = 256 << 30


def remote_bytes(selected, reference):
    """Require the exact verified, immutable file set before crossing regions."""
    if set(selected) != set(READS["normal"] + READS["tumor"]):
        raise ValueError("Unexpected remote files")
    for item in selected.values():
        if not item.get("verified") or not re.fullmatch("sha256:[0-9a-f]{64}", item.get("sha256", "")):
            raise ValueError("Unverified remote input")
    items = [*selected.values(), reference]
    for item in items:
        if (
            not item.get("version") or not item["uri"].startswith("gs://")
            or type(item["size"]) is not int or item["size"] <= 0
        ):
            raise ValueError("Unpinned remote input")
    size = sum(item["size"] for item in items)
    if size > REMOTE_LIMIT:
        raise ValueError("Regional transfer exceeds byte limit")
    return size


def record_transfer(root, selected, reference):
    size = remote_bytes(selected, reference)
    (root / "regional-transfer.json").write_text(json.dumps({
        "stage": "somatic", "source": "us-east1", "destination": "us-central1",
        "input_bytes": size, "max_bytes": REMOTE_LIMIT, "files": [*sorted(selected), "ref"],
        "estimated_read_transfer_usd": round(size / (1 << 30) * 0.02, 4),
    }, indent=2))


class Delivery(ReceiptHandoff):
    def __init__(self, root, plans, stages, local):
        super().__init__(plans, stages)
        self.root = root
        self.local = local
        self.metrics = {}
        self.early_phase = {}

    def inputs(self, key, shard):
        selected = super().inputs(key, shard)
        if key == "somatic" and self.stages[key].get("params", {}).get("compute_region"):
            reference = json.loads((self.root / "inputs.json").read_text())["ref"]
            record_transfer(self.root, selected, reference)
        if key == "rank":
            # Only this invocation's successful CPU result can authorize
            # transport. Never derive the digest from a bucket or a cache.
            trusted = self.metrics["evidence"]["transport"]
            item = selected["rna-evidence.bin"]
            if item["sha256"] != trusted["sha256"] or not item.get("version"):
                raise ValueError("Unexpected evidence publication")
            selected["rna-evidence.bin"] = {**item, "transport": trusted}
        return selected

    def try_early_handoff(self, parent, child):
        if (parent, child) != ("phase", "evidence"):
            return False
        checkpoint = self.plans.get(parent, {}).get("checkpoint")
        if not checkpoint:
            return False
        dest = worker.phase_destination(checkpoint["prefix"])
        root = dest.attempt_root(checkpoint["run_id"], checkpoint["attempt_id"])
        marker = root.join(publication.MANIFEST_FILENAME, kind="file")
        manifest = read_phase_manifest(marker)
        if manifest is None:
            return False
        if (
            manifest.get("schema_version") != 1
            or manifest.get("run_id") != checkpoint["run_id"]
            or manifest.get("attempt_id") != checkpoint["attempt_id"]
            or manifest.get("destination") != dest.name
            or manifest.get("complete") is not True
            or manifest.get("compute_status") != "succeeded"
        ):
            raise ValueError("Invalid phased VCF checkpoint")
        files = {}
        for item in manifest["files"]:
            name = item["path"]
            if (
                name not in worker.PHASE_INPUTS
                or name in files
                or item["uri"] != root.join(name, kind="file").uri
                or item.get("profile") is not None
                or item.get("verified") is not True
                or not item.get("version")
                or not re.fullmatch(r"sha256:[0-9a-f]{64}", item["sha256"])
                or item["size"] <= 0
            ):
                raise ValueError("Invalid phased VCF checkpoint file")
            files[name] = item
        needed = self.plans[parent]["files"][child]["None"]
        if set(files) != set(needed) or set(files) != set(worker.PHASE_INPUTS):
            raise ValueError("Incomplete phased VCF checkpoint")
        (self.root / "phase-early.json").write_text(json.dumps(manifest, indent=2))
        self.early_phase = files
        self.artifacts.update(files)
        return True

    def commit(self, key, shard, future):
        if key == "phase":
            for name in self.early_phase:
                self.artifacts.pop(name)
        super().commit(key, shard, future)
        if key == "phase" and any(
            self.artifacts[name][field] != item[field]
            for name, item in self.early_phase.items()
            for field in ("size", "sha256")
        ):
            raise ValueError("Final phased callset differs from the ranking checkpoint")
        receipt = publication.read_publication_receipt(
            Path(future.outputs_dir) / publication.PUBLICATION_RECEIPT_RELPATH
        )
        if (
            not receipt.delivery_ok
            or receipt.compute_status != "succeeded"
            or any(
                d.status != "published" or not d.manifest_uri or (not self.local and not d.manifest_version)
                for d in receipt.destinations
            )
        ):
            raise ValueError("Worker delivery failed")
        files = {f.path: f for dest in receipt.destinations for f in dest.files}
        expected = set(self.stages[key]["outputs"].values()) | {"metrics.json"}
        if expected - files.keys() or any(
            not f.verified or not f.sha256 or (not self.local and not f.version) for f in files.values()
        ):
            raise ValueError(f"Incomplete {key} delivery")
        if any(not files[name].size for name in expected):
            raise ValueError("Empty output")
        (self.root / (key + ".receipt.json")).write_text(receipt.to_json())
        self.metrics[key] = dict(future.result())
        if key == "phase":
            # Record the scratch copy even if somatic calling finished too
            # late to use it. Cleanup must never target the retained results.
            checkpoint = self.metrics[key].pop("checkpoint_receipt", None)
            if checkpoint and checkpoint["delivery_ok"]:
                expected_id = self.plans[key]["checkpoint"]
                if any(checkpoint[k] != expected_id[k] for k in ("run_id", "attempt_id")):
                    raise ValueError("Unexpected phase checkpoint identity")
                self.receipts.append({"stage": key, "checkpoint_for": "evidence", "receipt": checkpoint})
        if self.metrics[key]["count"] <= 0:
            raise ValueError("No verified records")
        admission = self.metrics[key].pop("admission", [])
        if admission:
            with (self.root / "decisions.jsonl").open("a", encoding="utf-8") as trace:
                for entry in admission:
                    print(json.dumps(worker_decision(self.root.name, key, entry)), file=trace)
        print("VERIFIED", key, self.metrics[key], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("fixture", "plan", "probe", "full"))
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--image", default="magnetar-smoke:local")
    parser.add_argument("--project")
    parser.add_argument("--storage")
    parser.add_argument("--subnet")
    parser.add_argument("--zone", choices=["us-east1-b", "us-east1-c", "us-east1-d"], default="us-east1-b")
    parser.add_argument("--accelerator", choices=("auto", "G4", "L4", "A100", "T4", "H100"), default="auto")
    parser.add_argument(
        "--pipeline-profile", choices=("legacy", "fast"), default="legacy",
        help="legacy preserves Dec 20 split evidence/rank pins; fast enables latest pins, telemetry, and unified rank.",
    )
    parser.add_argument(
        "--gcs-composite-parts", type=int, default=0,
        help="Enable runplz 5.13 parallel GCS composite uploads (2-32) when scratch bucket soft-delete is 0.",
    )
    parser.add_argument("--native-image", help="Pre-baked GCE NativeEnvironment image name (runplz 5.12+).")
    parser.add_argument("--native-image-id", help="Immutable numeric GCE source image ID for NativeEnvironment.")
    parser.add_argument("--native-python", default="/opt/magnetar-venv/bin/python", help="Interpreter path inside NativeEnvironment.")
    parser.add_argument(
        "--deepvariant-max-partitions",
        type=int,
        choices=(2, 4),
        default=worker.DEFAULT_DV_PARTITIONS,
        help="Limit simultaneous DeepVariant processes (default 2) while keeping all GPUs assigned.",
    )
    parser.add_argument(
        "--deepvariant-t4-cpus",
        type=int,
        choices=(64, 96),
        help="Select the four-T4 germline worker (default 96 vCPUs). The 64-vCPU host fits two processes.",
    )
    parser.add_argument(
        "--h100-subnet",
        help="Authorize us-central1 H100 for a pinned job or as a final auto fallback. Max 256 GiB of inputs.",
    )
    parser.add_argument(
        "--h100-provisioning", choices=("flex_start", "spot"), default="flex_start",
        help="Use bounded Flex-start queues (660 seconds per zone), or explicitly allow interruptible Spot.",
    )
    parser.add_argument("--prior-usd", type=float, default=0)
    parser.add_argument("--limit-usd", type=float, default=0)
    parser.add_argument("--fixture-receipt", type=Path)
    parser.add_argument(
        "--stream-reads",
        action="store_true",
        help="Read generation-pinned ranges into samtools reset with whole-object verification.",
    )
    args = parser.parse_args()
    if (
        (args.accelerator == "H100" and not args.h100_subnet)
        or (args.h100_subnet and (args.accelerator not in ("H100", "auto") or args.mode == "fixture"))
    ):
        parser.error("The H100 profile requires --h100-subnet and a cloud mode")
    if args.deepvariant_t4_cpus and args.accelerator != "T4":
        parser.error("--deepvariant-t4-cpus requires --accelerator T4")
    local = args.mode == "fixture"
    roles = (
        (*ALIGN, "verify")
        if local
        else (("probe",) if args.mode == "probe" else (*ALIGN, "germline", "somatic", "phase", "evidence", "rank"))
    )
    meta = named_run_metadata("pacbio-" + args.mode, sample="colo829")
    root = args.directory.resolve() / meta["run_id"]
    folder = root / "code"
    root.mkdir(parents=True, exist_ok=False)
    print(root, flush=True)
    prepare_code(folder, args.stream_reads)
    if local:
        data = fixture(folder)
    else:
        if not (args.project and args.subnet and args.storage and args.storage.startswith("gs://") and args.manifest):
            parser.error("GCP requires --project, --subnet, --storage and --manifest")
        if args.accelerator == "A100" and args.zone != "us-east1-b":
            parser.error("A100 requires us-east1-b")
        cap = budget(
            roles, args.accelerator, args.prior_usd, args.limit_usd, deepvariant_t4_cpus=args.deepvariant_t4_cpus,
            allow_remote=bool(args.h100_subnet),
        )
        print(cap, flush=True)
        (root / "budget.json").write_text(json.dumps(cap, indent=2))
        data = verify_sources(args.manifest, args.storage)
        if args.stream_reads and any(not data[role]["crc32c"] for role in ALIGN):
            raise ValueError("Streaming requires CRC32C on every BAM")
        if args.mode != "plan":
            if not args.fixture_receipt:
                parser.error("Supply a successful paired --fixture-receipt before cloud submission")
            check = json.loads(args.fixture_receipt.read_text())
            if check["state"] != "completed" or check["metrics"]["verify"]["count"] != 24:
                raise ValueError("No verified paired handoff")
            if any(check["metrics"][role].get("stream_reads", False) != args.stream_reads for role in ALIGN):
                raise ValueError("Run the paired fixture with the requested streaming mode")
    (root / "inputs.json").write_text(json.dumps(data, indent=2))
    spec = build(root, roles, args, meta)
    save_workflow_spec(spec, root / "workflow_spec.json")
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    links = handoffs(stages, spec, args)
    functions = {s.stage_id: bind_stage(folder, spec, s, args, data, links, stages) for s in spec.stages}
    if args.mode == "plan":
        return
    delivery = Delivery(root, links, stages, local)
    invocation = uuid.uuid4().hex
    progress = {"invocation": invocation, "started_at": datetime.now(UTC).isoformat(), "state": "running"}
    record = root / "submission.json"
    record.write_text(json.dumps(progress))
    start = time.monotonic()
    try:
        observe_run(dispatch_ready, stages, functions, None, 4, root, meta["run_id"], delivery, (None, 16, None))
        delivery.save(root, invocation)
        progress.update(state="completed", metrics=delivery.metrics)
        first_read = min(v["fetch_started"] for v in delivery.metrics.values())
        progress["first_download_to_delivery_s"] = round(time.time() - first_read, 3)
    except BaseException:
        progress["state"] = "failed"
        raise
    finally:
        progress.update(ended_at=datetime.now(UTC).isoformat(), elapsed_seconds=round(time.monotonic() - start, 3))
        record.write_text(json.dumps(progress, indent=2))
        print(progress, flush=True)


if __name__ == "__main__":
    main()
