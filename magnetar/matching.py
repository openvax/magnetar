"""Read-only stage comparisons, capability matching, and whole-DAG locality planning."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .locality import Flow, Locality, Route, Site


@dataclass(frozen=True)
class GpuCapabilities:
    cuda_cc: tuple[int, int]
    vram_gb: int
    tflops_fp16: float


# Known GPU arithmetic capabilities (CUDA compute capability, VRAM GiB, dense FP16/BF16 TFLOPS).
# Used for capability-driven flexible scheduling rather than rigid GPU SKU allowlists.
GPU_CAPABILITIES: dict[str, GpuCapabilities] = {
    "V100": GpuCapabilities((7, 0), 16, 125.0),
    "T4": GpuCapabilities((7, 5), 16, 65.0),
    "A10G": GpuCapabilities((8, 6), 24, 125.0),
    "A10": GpuCapabilities((8, 6), 24, 125.0),
    "L4": GpuCapabilities((8, 9), 24, 121.0),
    "L40S": GpuCapabilities((8, 9), 48, 362.0),
    "A100": GpuCapabilities((8, 0), 40, 312.0),
    "A100-40GB": GpuCapabilities((8, 0), 40, 312.0),
    "A100-80GB": GpuCapabilities((8, 0), 80, 312.0),
    "H100": GpuCapabilities((9, 0), 80, 989.0),
    "H200": GpuCapabilities((9, 0), 141, 989.0),
    "B200": GpuCapabilities((10, 0), 180, 2250.0),
    "G4": GpuCapabilities((12, 0), 96, 495.0),
    "RTX PRO 6000": GpuCapabilities((12, 0), 96, 495.0),
}


def _parse_cuda_cc(raw: str | None) -> tuple[int, int] | None:
    if not raw:
        return None
    parts = str(raw).strip().split(".")
    if len(parts) != 2 or not all(p.isdigit() for p in parts):
        raise ValueError(f"Expected CUDA compute capability like '8.0', got {raw!r}")
    return int(parts[0]), int(parts[1])


def gpu_capabilities(label: str | None) -> GpuCapabilities | None:
    if not label:
        return None
    if label in GPU_CAPABILITIES:
        return GPU_CAPABILITIES[label]
    upper = label.upper()
    for key, caps in GPU_CAPABILITIES.items():
        if key.upper() == upper:
            return caps
    return None


def capability_rank_key(
    candidate: dict,
    *,
    bottleneck: str = "balanced",
    target_cpu: int | None = None,
) -> tuple:
    """Sort key (smaller is better) ranking eligible shapes by bottleneck fitness.

    Supports flexible scheduling over cores, FLOPS, host memory, and local NVMe
    without hardcoding GPU marketing names.
    """
    vcpus = int(candidate.get("vcpus") or 0)
    memory_gb = int(candidate.get("memory_gb") or 0)
    nvme_gb = int(candidate.get("bundled_nvme_gb") or 0)
    gpu_count = int(candidate.get("gpu_count") or 0)
    caps = gpu_capabilities(candidate.get("gpu"))
    total_tflops = (caps.tflops_fp16 * gpu_count) if (caps and gpu_count) else 0.0
    vcpu_per_gpu = (vcpus / gpu_count) if gpu_count else float(vcpus)
    capped_vcpus = min(vcpus, target_cpu) if target_cpu else vcpus
    if bottleneck == "cpu_bound":
        # Prefer high host vCPUs (and vCPU-per-GPU feeding ratio), then total FLOPS, then RAM.
        return (-capped_vcpus, -round(vcpu_per_gpu, 2), -total_tflops, -memory_gb, -nvme_gb)
    if bottleneck == "gpu_bound":
        return (-total_tflops, -capped_vcpus, -memory_gb, -nvme_gb)
    if bottleneck == "memory_bound":
        return (-memory_gb, -capped_vcpus, -nvme_gb, -total_tflops)
    if bottleneck == "io_bound":
        return (-nvme_gb, -capped_vcpus, -memory_gb, -total_tflops)
    # Balanced default: preserve caller order unless comparing distinct capability shapes.
    return (0,)


def _site(value):
    if not isinstance(value, str) or len(value.split("/")) not in (2, 3):
        raise ValueError("Expected provider/region or provider/region/zone")
    return Site(*value.split("/"))


def _policy(home, workers, config):
    if not isinstance(config, dict) or set(config) - {"flows", "routes", "max_bytes", "max_usd"}:
        raise ValueError("Invalid stage transfer policy")
    flows = []
    for item in config.get("flows", []):
        if not isinstance(item, dict) or set(item) - {"storage", "size", "direction"}:
            raise ValueError("Expected storage, size and direction")
        flows.append(Flow(_site(item["storage"]) if "storage" in item else home, item["size"], item["direction"]))
    if not flows:
        if config:
            raise ValueError("Remote comparison requires read and write bounds")
        return None, ()
    if {f.direction for f in flows} != {"read", "write"}:
        raise ValueError("Specify both read and write bounds, including explicit zeros")
    routes = []
    for item in config.get("routes", []):
        if not isinstance(item, dict) or set(item) != {"source", "destination", "usd_per_gib"}:
            raise ValueError("Expected source, destination and usd_per_gib")
        routes.append(Route(_site(item["source"]), _site(item["destination"]), item["usd_per_gib"]))
    return Locality(workers, tuple(routes), config.get("max_bytes", 0), config.get("max_usd", 0)), flows


def _models(row):
    if row.get("gpu") and row.get("gpu_bundled"):
        yield row["gpu"], row.get("gpu_count"), row.get("gpu_memory_gb")
    for model in row.get("accelerators", ()):
        if model.get("gpu") and not row.get("gpu"):
            yield model["gpu"], model["gpu_count"], model.get("gpu_memory_gb")
    for model in row.get("attached", ()):
        for count in model["counts"]:
            yield model["gpu"], count, model.get("gpu_memory_gb")


def _gce_supported(scope, catalog, row, model, scratch):
    from runplz import FlexStart, GcpConfig
    from runplz.backends import gcp
    from runplz.backends.provisioning import GCP_GPUS

    mode = catalog["provisioning"]
    cfg = GcpConfig(
        project=scope["account"], zone=row["zone"], spot=mode == "spot",
        flex_start=FlexStart(0, catalog["worker_lifetime_seconds"]) if mode == "flex_start" else None,
    )
    accelerator = None
    if model and not row.get("gpu_bundled"):
        entry = GCP_GPUS.get(model[0])
        if not entry or not entry.attached:
            return False
        accelerator = f"type={entry.accelerator},count={model[1]}"
    try:
        gcp.placement_policy(cfg, row["machine"], accelerator, scratch)
    except ValueError:
        return False
    return True


def _hardware(request, row, model, lifetime, *, params=None):
    params = params or {}
    if (row.get("vcpus") or 0) < request.min_cpu:
        return "insufficient or unknown CPU"
    if (row.get("memory_gb") or 0) < request.min_memory_gb:
        return "insufficient or unknown host RAM"
    if lifetime is not None and lifetime < request.timeout_seconds:
        return "worker lifetime below stage timeout"
    if request.local_nvme_gb and (row.get("bundled_nvme_gb") or 0) < request.local_nvme_gb:
        return "insufficient or unverified local NVMe"
    if not request.uses_gpu:
        return "GPU bundled with CPU placement" if row.get("gpu_bundled") else None
    if not model:
        return "GPU support unverified"
    label, count, vram = model
    if request.gpu and request.gpu != label and not (
        request.gpu == "A100" and label in ("A100-40GB", "A100-80GB")
    ) and not (
        request.gpu in ("G4", "RTX PRO 6000") and label in ("G4", "RTX PRO 6000")
    ):
        return "different GPU model"
    if (count or 0) < request.min_gpus:
        return "insufficient or unknown GPU count"
    if request.min_gpu_memory_gb and (vram or 0) < request.min_gpu_memory_gb:
        return "insufficient or unknown per-device VRAM"
    caps = gpu_capabilities(label)
    min_cc = _parse_cuda_cc(params.get("min_cuda_cc"))
    if min_cc is not None and (not caps or caps.cuda_cc < min_cc):
        return "insufficient or unknown CUDA compute capability"
    min_tflops_raw = params.get("min_gpu_tflops")
    if min_tflops_raw is not None:
        min_tflops = float(min_tflops_raw)
        total_tflops = (caps.tflops_fp16 * (count or 0)) if caps else 0.0
        if total_tflops < min_tflops:
            return "insufficient or unknown GPU FLOPS"
    min_vcpu_per_gpu_raw = params.get("min_vcpu_per_gpu")
    if min_vcpu_per_gpu_raw is not None and count and (row.get("vcpus") or 0) / count < float(min_vcpu_per_gpu_raw):
        return "insufficient vCPU-to-GPU ratio"
    return None


def match_workflow(spec, catalogs, *, home, stages=None):
    """Explain fit and movement for each stage. No access to object contents or launch APIs."""
    from runplz import inventory

    home = _site(home)
    if stages is None:
        stages = {}
    if not isinstance(stages, dict) or set(stages) - set(spec.stage_map()):
        raise ValueError("Unknown workflow stage in placement policy")
    workers = tuple(
        Site(c["scope"]["provider"], c["scope"]["region"], z)
        for c in catalogs for z in c["scope"]["zones"]
    )
    report = {}
    for stage in spec.stages:
        key, request = stage.stage_id, stage.resources
        policy, flows = _policy(home, workers, stages.get(key, {}))
        shape = stage.params.get("shape")
        region = stage.params.get("compute_region")
        eligible, excluded = [], []
        for index, catalog in enumerate(catalogs):
            scope = catalog["scope"]
            status = inventory.status(catalog)
            offers = {(v["machine"], v["zone"]): v for v in catalog["offerings"]}
            for machine in catalog["machines"]:
                for zone in scope["zones"]:
                    site = Site(scope["provider"], scope["region"], zone)
                    base = {
                        "catalog": index, "provider": site.provider, "region": site.region,
                        "zone": zone, "machine": machine, "provisioning": catalog["provisioning"],
                    }
                    row = offers.get((machine, zone))
                    if status != "observed" or not row:
                        excluded.append({**base, "reason": "catalog " + (status if status != "observed" else "unlisted")})
                        continue
                    if shape and machine != shape:
                        excluded.append({**base, "reason": "outside declared stage shape"})
                        continue
                    if region and region != site.region:
                        excluded.append({**base, "reason": "outside declared compute region"})
                        continue
                    quote = policy.assess(base, flows) if policy else None
                    models = list(_models(row)) if request.uses_gpu else []
                    for model in models or [None]:
                        candidate = base.copy()
                        candidate.update(
                            vcpus=row.get("vcpus"),
                            memory_gb=row.get("memory_gb"),
                            bundled_nvme_gb=row.get("bundled_nvme_gb"),
                        )
                        if model:
                            candidate.update(gpu=model[0], gpu_count=model[1], gpu_memory_gb=model[2])
                            caps = gpu_capabilities(model[0])
                            if caps and model[1]:
                                candidate["gpu_tflops_fp16"] = round(caps.tflops_fp16 * model[1], 1)
                        reason = _hardware(
                            request, row, model, catalog.get("worker_lifetime_seconds"), params=stage.params,
                        )
                        if (
                            not reason
                            and site.provider == "aws"
                            and stage.params.get("require_independent_expiry") == "true"
                            and stage.params.get("allow_launcher_bound_expiry") != "true"
                        ):
                            reason = "EC2 cannot enforce worker expiry after launcher loss"
                        if not reason and shape and model and model[1] != request.min_gpus:
                            reason = "different GPU count for pinned shape"
                        if not reason and site.provider == "gcp" and not _gce_supported(
                            scope, catalog, row, model, request.local_nvme_gb,
                        ):
                            reason = "unsupported GCE provisioning or storage configuration"
                        if reason:
                            excluded.append({**candidate, "reason": reason})
                        elif quote is None and not home.contains(site):
                            excluded.append({**candidate, "reason": "outside data site, no transfer policy"})
                        elif quote and not quote.allowed:
                            excluded.append({**candidate, "reason": quote.reason, "read_bytes": quote.read_bytes,
                                             "write_bytes": quote.write_bytes, "transfer_usd": quote.usd})
                        else:
                            candidate.update(
                                reason=quote.reason if quote else "local data",
                                transfer_usd=quote.usd if quote else 0,
                                read_bytes=quote.read_bytes if quote else 0,
                                write_bytes=quote.write_bytes if quote else 0,
                            )
                            bottleneck = stage.params.get("bottleneck", "balanced")
                            target_cpu = int(stage.params["target_cpu"]) if "target_cpu" in stage.params else None
                            sort_key = (
                                quote.priority if quote else (0, 0),
                                capability_rank_key(candidate, bottleneck=bottleneck, target_cpu=target_cpu),
                            )
                            eligible.append((sort_key, candidate))
        eligible.sort(key=lambda pair: pair[0])
        report[key] = {
            "matches": [candidate for _, candidate in eligible], "excluded": excluded,
            "required_disk_gb": request.min_disk_gb, "quota": "unchecked", "capacity": "unreserved",
            "shape": shape, "compute_region": region,
        }
    return report


def plan_dag_locality(
    spec,
    *,
    home: str,
    candidate_regions: dict[str, tuple[str, ...]],
    external_reads: dict[str, int] | None = None,
    edge_bytes: dict[tuple[str, str], int] | None = None,
    final_writes: dict[str, int] | None = None,
    routes: tuple[Route, ...] = (),
    max_usd: float = 0.0,
    max_bytes: int | None = None,
) -> dict:
    """Choose a regional placement for every DAG stage minimizing total cross-region egress.

    Compares keeping upstream stages at ``home`` versus streaming raw reads directly
    into a GPU-rich compute region so downstream callers share intermediate BAMs at $0
    transfer cost. Any route without a single explicit rate is treated as disallowed
    (fail closed), keeping stages local.
    """
    home_site = _site(home)
    stage_ids = [s.stage_id for s in spec.stages]
    stage_set = set(stage_ids)
    ext_reads = dict(external_reads or {})
    edges = dict(edge_bytes or {})
    writes = dict(final_writes or {})

    for sid in set(ext_reads) | set(writes) | set(candidate_regions):
        if sid not in stage_set:
            raise ValueError(f"Unknown stage {sid!r} in DAG locality plan")
    for src, dst in edges:
        if src not in stage_set or dst not in stage_set:
            raise ValueError(f"Unknown edge ({src!r}, {dst!r}) in DAG locality plan")

    region_options: dict[str, tuple[Site, ...]] = {}
    for sid in stage_ids:
        raw = candidate_regions.get(sid) or (home,)
        sites = tuple(dict.fromkeys(_site(r) for r in raw))
        region_options[sid] = sites

    def route_rate(src: Site, dst: Site) -> float | None:
        if src.contains(dst) or dst.contains(src):
            return 0.0
        matches = [r.usd_per_gib for r in routes if r.source.contains(src) and r.destination.contains(dst)]
        return matches[0] if len(matches) == 1 else None

    # Exact search over candidate regional assignments (small DAGs like 8-12 stages).
    # Prune branches immediately when a disallowed route or cost/byte cap is exceeded.
    # For stages with only 1 option, branching factor is 1.
    best: dict | None = None
    compared: list[dict] = []

    def evaluate(assignment: dict[str, Site]) -> dict | None:
        total_bytes = 0
        costs: list[float] = []
        transfers: list[dict] = []

        def charge(label: str, src: Site, dst: Site, nbytes: int) -> bool:
            nonlocal total_bytes
            if not nbytes or src.contains(dst) or dst.contains(src):
                return True
            rate = route_rate(src, dst)
            if rate is None:
                return False
            usd = rate * (nbytes / (1 << 30))
            total_bytes += nbytes
            costs.append(usd)
            transfers.append({
                "flow": label,
                "source": f"{src.provider}/{src.region}",
                "destination": f"{dst.provider}/{dst.region}",
                "bytes": nbytes,
                "usd": round(usd, 6),
            })
            return True

        for sid in stage_ids:
            site = assignment[sid]
            if not charge(f"home->{sid}", home_site, site, ext_reads.get(sid, 0)):
                return None
            if not charge(f"{sid}->home", site, home_site, writes.get(sid, 0)):
                return None
        for (src_id, dst_id), nbytes in edges.items():
            if not charge(f"{src_id}->{dst_id}", assignment[src_id], assignment[dst_id], nbytes):
                return None
        total_usd = math.fsum(costs)
        if total_usd > max_usd:
            return None
        if max_bytes is not None and total_bytes > max_bytes:
            return None
        remote_stages = sum(1 for sid in stage_ids if not home_site.contains(assignment[sid]))
        return {
            "selected_regions": {sid: f"{assignment[sid].provider}/{assignment[sid].region}" for sid in stage_ids},
            "total_transfer_usd": round(total_usd, 6),
            "total_transfer_bytes": total_bytes,
            "remote_stages": remote_stages,
            "transfers": transfers,
        }

    def search(index: int, current: dict[str, Site]) -> None:
        nonlocal best
        if index == len(stage_ids):
            plan = evaluate(current)
            if plan is None:
                return
            compared.append(plan)
            key = (plan["total_transfer_usd"], plan["total_transfer_bytes"], plan["remote_stages"])
            best_key = (
                (best["total_transfer_usd"], best["total_transfer_bytes"], best["remote_stages"])
                if best is not None
                else None
            )
            if best_key is None or key < best_key:
                best = plan
            return
        sid = stage_ids[index]
        for site in region_options[sid]:
            current[sid] = site
            search(index + 1, current)
        current.pop(sid, None)

    search(0, {})
    if best is None:
        raise RuntimeError("No DAG regional placement fits the transfer price and budget policy")
    return {
        **best,
        "home": f"{home_site.provider}/{home_site.region}",
        "alternatives_evaluated": len(compared),
    }
