"""Read-only stage comparisons, capability matching, and whole-DAG locality planning."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .locality import Flow, Locality, Route, Site
from .requirements import get_tool_requirement


@dataclass(frozen=True)
class GpuCapabilities:
    cuda_cc: tuple[int, int]
    vram_gb: int
    tflops_fp16: float
    tensor_cores: int = 0
    tensor_core_gen: int = 0
    memory_bandwidth_gbps: float = 0.0
    architecture: str = ""


# Known GPU arithmetic & memory capabilities:
#   (CUDA compute capability, per-GPU VRAM GiB, dense FP16/BF16 Tensor TFLOPS,
#    Tensor Cores per GPU, Tensor Core generation [1=Volta..5=Blackwell], VRAM BW GB/s).
# Used for property-based equivalence reasoning instead of rigid GPU SKU allowlists.
GPU_CAPABILITIES: dict[str, GpuCapabilities] = {
    "V100": GpuCapabilities((7, 0), 16, 125.0, tensor_cores=640, tensor_core_gen=1, memory_bandwidth_gbps=900.0, architecture="volta"),
    "T4": GpuCapabilities((7, 5), 16, 65.0, tensor_cores=320, tensor_core_gen=2, memory_bandwidth_gbps=320.0, architecture="turing"),
    "A10G": GpuCapabilities((8, 6), 24, 125.0, tensor_cores=336, tensor_core_gen=3, memory_bandwidth_gbps=600.0, architecture="ampere"),
    "A10": GpuCapabilities((8, 6), 24, 125.0, tensor_cores=336, tensor_core_gen=3, memory_bandwidth_gbps=600.0, architecture="ampere"),
    "L4": GpuCapabilities((8, 9), 24, 121.0, tensor_cores=240, tensor_core_gen=4, memory_bandwidth_gbps=300.0, architecture="ada"),
    "L40S": GpuCapabilities((8, 9), 48, 362.0, tensor_cores=568, tensor_core_gen=4, memory_bandwidth_gbps=864.0, architecture="ada"),
    "A100": GpuCapabilities((8, 0), 40, 312.0, tensor_cores=432, tensor_core_gen=3, memory_bandwidth_gbps=1555.0, architecture="ampere"),
    "A100-40GB": GpuCapabilities((8, 0), 40, 312.0, tensor_cores=432, tensor_core_gen=3, memory_bandwidth_gbps=1555.0, architecture="ampere"),
    "A100-80GB": GpuCapabilities((8, 0), 80, 312.0, tensor_cores=432, tensor_core_gen=3, memory_bandwidth_gbps=2039.0, architecture="ampere"),
    "H100": GpuCapabilities((9, 0), 80, 989.0, tensor_cores=528, tensor_core_gen=4, memory_bandwidth_gbps=3350.0, architecture="hopper"),
    "H200": GpuCapabilities((9, 0), 141, 989.0, tensor_cores=528, tensor_core_gen=4, memory_bandwidth_gbps=4800.0, architecture="hopper"),
    "B200": GpuCapabilities((10, 0), 180, 2250.0, tensor_cores=640, tensor_core_gen=5, memory_bandwidth_gbps=8000.0, architecture="blackwell"),
    "G4": GpuCapabilities((12, 0), 96, 495.0, tensor_cores=752, tensor_core_gen=5, memory_bandwidth_gbps=1792.0, architecture="blackwell"),
    "RTX PRO 6000": GpuCapabilities((12, 0), 96, 495.0, tensor_cores=752, tensor_core_gen=5, memory_bandwidth_gbps=1792.0, architecture="blackwell"),
}

_GPU_ALIASES: dict[str, str] = {
    "RTX PRO 6000": "G4",
    "RTX PRO 6000 BLACKWELL": "G4",
    "NVIDIA-RTX-PRO-6000": "G4",
    "A100": "A100-40GB",
    "NVIDIA-TESLA-A100": "A100-40GB",
    "NVIDIA-A100-80GB": "A100-80GB",
    "NVIDIA-TESLA-T4": "T4",
    "NVIDIA-L4": "L4",
    "NVIDIA-H100-80GB": "H100",
    "NVIDIA-TESLA-V100": "V100",
}


def canonical_gpu_name(label: str | None) -> str | None:
    """Normalize marketing/provider GPU labels into canonical capability keys."""
    if not label:
        return None
    cleaned = label.strip()
    upper = cleaned.upper()
    if upper in _GPU_ALIASES:
        return _GPU_ALIASES[upper]
    for key in GPU_CAPABILITIES:
        if key.upper() == upper:
            return _GPU_ALIASES.get(key.upper(), key)
    return cleaned


def gpu_models_match(requested: str | None, candidate: str | None) -> bool:
    """Return True when two GPU names refer to the same physical family/alias."""
    if not requested or not candidate:
        return False
    if requested.strip().upper() == candidate.strip().upper():
        return True
    if requested.strip().upper() == "A100" and candidate.strip().upper() in ("A100-40GB", "A100-80GB"):
        return True
    return canonical_gpu_name(requested) == canonical_gpu_name(candidate)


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
    canon = canonical_gpu_name(label)
    if canon and canon in GPU_CAPABILITIES:
        return GPU_CAPABILITIES[canon]
    upper = label.upper()
    for key, caps in GPU_CAPABILITIES.items():
        if key.upper() == upper:
            return caps
    return None


def candidate_properties(candidate: dict) -> dict[str, int | float | str | None]:
    """Derive normalized compute, memory, VRAM, tensor-core, and bandwidth properties for one candidate."""
    vcpus = int(candidate.get("vcpus") or 0)
    memory_gb = int(candidate.get("memory_gb") or 0)
    nvme_gb = max(int(candidate.get("bundled_nvme_gb") or 0), int(candidate.get("local_ssd_gb") or 0))
    gpu_label = candidate.get("gpu")
    gpu_count = int(candidate.get("gpu_count") or 0) if gpu_label else 0
    caps = gpu_capabilities(gpu_label)
    per_gpu_vram = int(candidate.get("gpu_memory_gb") or (caps.vram_gb if caps else 0)) if gpu_count else 0
    total_vram_gb = per_gpu_vram * gpu_count
    total_tensor_cores = (caps.tensor_cores * gpu_count) if (caps and gpu_count) else 0
    tensor_core_gen = caps.tensor_core_gen if (caps and gpu_count) else 0
    total_tflops_fp16 = round((caps.tflops_fp16 * gpu_count), 1) if (caps and gpu_count) else 0.0
    total_vram_bw_gbps = round((caps.memory_bandwidth_gbps * gpu_count), 1) if (caps and gpu_count) else 0.0
    vcpu_per_gpu = round(vcpus / gpu_count, 2) if gpu_count else float(vcpus)
    return {
        "vcpus": vcpus,
        "memory_gb": memory_gb,
        "bundled_nvme_gb": nvme_gb,
        "gpu": gpu_label,
        "canonical_gpu": canonical_gpu_name(gpu_label),
        "gpu_count": gpu_count,
        "per_gpu_vram_gb": per_gpu_vram,
        "total_vram_gb": total_vram_gb,
        "tensor_cores": total_tensor_cores,
        "tensor_core_gen": tensor_core_gen,
        "gpu_tflops_fp16": total_tflops_fp16,
        "vram_bandwidth_gbps": total_vram_bw_gbps,
        "vcpu_per_gpu": vcpu_per_gpu,
    }


def evaluate_property_equivalence(profile, candidate: dict) -> dict:
    """Assess whether ``candidate`` satisfies ``profile`` properties and explain equivalence to ``preferred_gpu``.

    Returns a structured dict with ``eligible`` (bool), ``reasons`` (list of exclusion strings),
    ``preferred_match`` (bool), ``meets_desired`` (bool), ``properties`` (derived metrics),
    and ``summary`` (concise human-readable reasoning suitable for dashboards/decision logs).
    """
    props = candidate_properties(candidate)
    reasons: list[str] = []
    vcpus = int(props["vcpus"] or 0)
    memory_gb = int(props["memory_gb"] or 0)
    nvme_gb = int(props["bundled_nvme_gb"] or 0)
    gpu_label = props["gpu"]
    gpu_count = int(props["gpu_count"] or 0)
    per_gpu_vram = int(props["per_gpu_vram_gb"] or 0)
    total_vram = int(props["total_vram_gb"] or 0)
    tensor_cores = int(props["tensor_cores"] or 0)
    tc_gen = int(props["tensor_core_gen"] or 0)
    tflops = float(props["gpu_tflops_fp16"] or 0.0)
    vcpu_per_gpu = float(props["vcpu_per_gpu"] or 0.0)

    if vcpus < profile.min_cpu:
        reasons.append(f"vCPUs {vcpus} < min {profile.min_cpu}")
    if memory_gb < profile.min_memory_gb:
        reasons.append(f"RAM {memory_gb} GiB < min {profile.min_memory_gb} GiB")
    if profile.local_nvme_gb and nvme_gb < profile.local_nvme_gb:
        reasons.append(f"local NVMe {nvme_gb} GiB < min {profile.local_nvme_gb} GiB")
    max_hourly = getattr(profile, "max_hourly_usd", None)
    hourly_usd = candidate.get("hourly_usd")
    if (
        max_hourly is not None
        and isinstance(hourly_usd, (int, float))
        and not isinstance(hourly_usd, bool)
        and float(hourly_usd) > float(max_hourly)
    ):
        reasons.append(f"hourly rate ${float(hourly_usd):.2f}/hr > max ${float(max_hourly):.2f}/hr")

    uses_accel = getattr(profile, "uses_accelerator", getattr(profile, "uses_gpu", False))
    if uses_accel:
        if not gpu_label or gpu_count < 1:
            reasons.append("no accelerator attached")
        else:
            if profile.gpu and not gpu_models_match(profile.gpu, str(gpu_label)):
                reasons.append(f"GPU {gpu_label} != pinned {profile.gpu}")
            if gpu_count < profile.min_gpus:
                reasons.append(f"GPU count {gpu_count} < min {profile.min_gpus}")
            if profile.min_gpu_memory_gb and per_gpu_vram < profile.min_gpu_memory_gb:
                reasons.append(f"per-GPU VRAM {per_gpu_vram} GiB < min {profile.min_gpu_memory_gb} GiB")
            min_total_vram = getattr(profile, "min_total_vram_gb", None)
            if min_total_vram and total_vram < min_total_vram:
                reasons.append(f"total VRAM {total_vram} GiB < min {min_total_vram} GiB")
            min_tc = getattr(profile, "min_tensor_cores", None)
            if min_tc and tensor_cores < min_tc:
                reasons.append(f"tensor cores {tensor_cores} < min {min_tc}")
            min_tc_gen = getattr(profile, "min_tensor_core_gen", None)
            if min_tc_gen and tc_gen < min_tc_gen:
                reasons.append(f"tensor core gen {tc_gen} < min {min_tc_gen}")
            min_tflops = getattr(profile, "min_gpu_tflops", None)
            if min_tflops and tflops < min_tflops:
                reasons.append(f"FP16 TFLOPS {tflops:.0f} < min {min_tflops:.0f}")
            min_vpg = getattr(profile, "min_vcpu_per_gpu", None)
            if min_vpg and vcpu_per_gpu < min_vpg:
                reasons.append(f"vCPU/GPU {vcpu_per_gpu:.1f} < min {min_vpg:.1f}")
            caps = gpu_capabilities(str(gpu_label))
            min_cc = getattr(profile, "min_cuda_cc", None)
            if min_cc and (caps is None or caps.cuda_cc < min_cc):
                reasons.append(f"CUDA CC {caps.cuda_cc if caps else None} < min {min_cc}")
            req_feats = getattr(profile, "accelerator_features", ()) or ()
            if req_feats:
                avail_feats = set(_cuda_features_for(caps.cuda_cc) if caps else ())
                missing = [f for f in req_feats if f not in avail_feats]
                if missing:
                    reasons.append("missing features: " + ", ".join(missing))
    elif gpu_count > 0:
        reasons.append("GPU attached to CPU-only stage")

    preferred_gpu = getattr(profile, "preferred_gpu", None)
    preferred_match = bool(preferred_gpu and gpu_label and gpu_models_match(preferred_gpu, str(gpu_label)))

    desired_cpu = getattr(profile, "desired_cpu", None)
    desired_mem = getattr(profile, "desired_memory_gb", None)
    desired_vram = getattr(profile, "desired_gpu_memory_gb", None)
    desired_gpus = getattr(profile, "desired_gpus", None)
    meets_desired = (
        (not desired_cpu or vcpus >= desired_cpu)
        and (not desired_mem or memory_gb >= desired_mem)
        and (not desired_vram or per_gpu_vram >= desired_vram)
        and (not desired_gpus or gpu_count >= desired_gpus)
    )

    if reasons:
        summary = "excluded: " + "; ".join(reasons)
    elif not uses_accel:
        tag = "meets desired" if meets_desired else "meets minimum"
        summary = f"{tag}: {vcpus} vCPU, {memory_gb} GiB RAM" + (f", {nvme_gb} GiB NVMe" if nvme_gb else "")
    else:
        role = (
            f"preferred {preferred_gpu}"
            if preferred_match
            else (f"equivalent to {preferred_gpu}" if preferred_gpu else "eligible")
        )
        summary = (
            f"{role}: {gpu_count}x{gpu_label} "
            f"({total_vram} GiB VRAM, {tensor_cores} TC gen{tc_gen}, {tflops:.0f} TF, {vcpus} vCPU/{memory_gb} GiB RAM)"
        )

    return {
        "eligible": not reasons,
        "reasons": reasons,
        "preferred_match": preferred_match,
        "meets_desired": meets_desired,
        "properties": props,
        "summary": summary,
    }


def capability_rank_key(
    candidate: dict,
    *,
    bottleneck: str | None = None,
    target_cpu: int | None = None,
    profile=None,
    preferred_gpu: str | None = None,
) -> tuple:
    """Sort key (smaller is better) ranking eligible shapes by property fitness & soft preferences.

    Evaluates cores, host memory, local NVMe, per-GPU & total VRAM, Tensor Cores,
    FP16/BF16 TFLOPS, empirical ``runplz`` observations, and optional soft ``preferred_gpu``
    without disqualifying property-equivalent GPUs.
    """
    eff_bottleneck = bottleneck or (getattr(profile, "bottleneck", "balanced") if profile is not None else "balanced")
    eff_target_cpu = target_cpu or (getattr(profile, "desired_cpu", None) if profile is not None else None)
    eff_desired_mem = getattr(profile, "desired_memory_gb", None) if profile is not None else None
    eff_desired_vram = getattr(profile, "desired_gpu_memory_gb", None) if profile is not None else None
    eff_desired_gpus = getattr(profile, "desired_gpus", None) if profile is not None else None
    eff_preferred = preferred_gpu or (getattr(profile, "preferred_gpu", None) if profile is not None else None)

    props = candidate_properties(candidate)
    vcpus = int(props["vcpus"] or 0)
    memory_gb = int(props["memory_gb"] or 0)
    nvme_gb = int(props["bundled_nvme_gb"] or 0)
    gpu_count = int(props["gpu_count"] or 0)
    per_gpu_vram = int(props["per_gpu_vram_gb"] or 0)
    total_vram = int(props["total_vram_gb"] or 0)
    total_tflops = float(props["gpu_tflops_fp16"] or 0.0)
    total_tc = int(props["tensor_cores"] or 0)
    vcpu_per_gpu = float(props["vcpu_per_gpu"] or 0.0)

    capped_vcpus = min(vcpus, eff_target_cpu) if eff_target_cpu else vcpus
    capped_mem = min(memory_gb, eff_desired_mem) if eff_desired_mem else memory_gb
    capped_vram = min(per_gpu_vram, eff_desired_vram) if eff_desired_vram else per_gpu_vram
    meets_desired = (
        (not eff_target_cpu or vcpus >= eff_target_cpu)
        and (not eff_desired_mem or memory_gb >= eff_desired_mem)
        and (not eff_desired_vram or per_gpu_vram >= eff_desired_vram)
        and (not eff_desired_gpus or gpu_count >= eff_desired_gpus)
    )
    desired_miss = 0 if meets_desired else 1
    preferred_miss = (
        0 if (eff_preferred and props["gpu"] and gpu_models_match(eff_preferred, str(props["gpu"]))) else 1
    )
    # Soft preference tier when desired/preferred guidance is declared:
    #   (0, 0): preferred GPU meeting all desired targets
    #   (0, 1): equivalent GPU meeting all desired targets
    #   (1, 0): preferred GPU meeting hard minimums
    #   (1, 1): equivalent GPU meeting hard minimums
    has_guidance = any(x is not None for x in (eff_target_cpu, eff_desired_mem, eff_desired_vram, eff_desired_gpus, eff_preferred))
    guidance_prefix = (desired_miss, preferred_miss) if has_guidance else ()

    # Prefer right-sized machines (less unused GPU/CPU/RAM overprovision) when tied on desired fitness.
    over_gpus = max(0, gpu_count - eff_desired_gpus) if eff_desired_gpus else 0
    over_cpu = max(0, vcpus - eff_target_cpu) if eff_target_cpu else 0
    over_mem = max(0, memory_gb - eff_desired_mem) if eff_desired_mem else 0

    perf = candidate.get("performance")
    measured_s = (
        float(perf["median_seconds"])
        if isinstance(perf, dict) and perf.get("status") == "estimated" and perf.get("median_seconds")
        else None
    )
    if eff_bottleneck == "empirical":
        return (
            0 if measured_s is not None else 1,
            measured_s if measured_s is not None else math.inf,
            *guidance_prefix,
            -capped_vcpus,
            -total_tflops,
            -capped_mem,
            over_cpu,
        )
    if eff_bottleneck == "cpu_bound":
        # Prefer meeting desired targets + high host vCPUs & vCPU/GPU feeding ratio, then TFLOPS, Tensor Cores, RAM.
        return (
            *guidance_prefix,
            -capped_vcpus,
            -round(vcpu_per_gpu, 2),
            -total_tflops,
            -total_tc,
            -capped_mem,
            -nvme_gb,
            over_cpu,
            over_mem,
        )
    if eff_bottleneck == "gpu_bound":
        return (
            *guidance_prefix,
            -total_tflops,
            -total_tc,
            -total_vram,
            -capped_vram,
            -capped_vcpus,
            -capped_mem,
            over_cpu,
        )
    if eff_bottleneck == "memory_bound":
        return (
            *guidance_prefix,
            -capped_mem,
            -total_vram,
            -capped_vcpus,
            -nvme_gb,
            -total_tflops,
            over_mem,
        )
    if eff_bottleneck == "io_bound":
        return (
            *guidance_prefix,
            -nvme_gb,
            -capped_vcpus,
            -capped_mem,
            -total_tflops,
            over_cpu,
        )
    if has_guidance:
        return (*guidance_prefix, over_gpus, over_cpu, over_mem, -capped_vcpus, -capped_mem, -total_tflops)
    # Balanced default with no soft guidance: preserve caller order.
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


@dataclass(frozen=True)
class _OfferingDevice:
    name: str
    count: int | None
    memory_gb: float | None
    kind: str = "gpu"
    runtime: str = "cuda"
    features: tuple[str, ...] = ()
    cuda_cc: tuple[int, int] | None = None


def _cuda_features_for(cc: tuple[int, int] | None) -> tuple[str, ...]:
    if cc is None:
        return ()
    try:
        from runplz.accelerators import cuda_features

        return tuple(cuda_features(cc))
    except ImportError:
        feats: list[str] = []
        if cc >= (7, 0):
            feats.append("fp16")
        if cc >= (8, 0):
            feats.extend(["bf16", "tf32"])
        if cc >= (8, 9):
            feats.append("fp8")
        return tuple(feats)


def _offering_device(
    name: str,
    count: int | None,
    memory_gb: float | None,
    *,
    kind: str = "gpu",
    runtime: str = "cuda",
    features: tuple[str, ...] = (),
    cuda_cc: tuple[int, int] | None = None,
) -> _OfferingDevice:
    cc = cuda_cc
    if cc is None and runtime == "cuda":
        caps = gpu_capabilities(name)
        cc = caps.cuda_cc if caps else None
    eff_features = tuple(features) if features else (_cuda_features_for(cc) if runtime == "cuda" else ())
    return _OfferingDevice(
        name=name,
        count=count,
        memory_gb=memory_gb,
        kind=kind.lower(),
        runtime=runtime.lower(),
        features=tuple(f.lower() for f in eff_features),
        cuda_cc=cc,
    )


def _models(row):
    for dev in row.get("devices", ()):
        if dev.get("name"):
            raw_cc = dev.get("cuda_cc")
            cc = tuple(raw_cc) if raw_cc is not None else None
            yield _offering_device(
                dev["name"],
                dev.get("count", 1),
                dev.get("memory_gb"),
                kind=dev.get("kind", "gpu"),
                runtime=dev.get("runtime", "cuda"),
                features=tuple(dev.get("features") or ()),
                cuda_cc=cc,
            )
    if row.get("devices"):
        return
    if row.get("gpu") and row.get("gpu_bundled"):
        yield _offering_device(row["gpu"], row.get("gpu_count"), row.get("gpu_memory_gb"))
    for model in row.get("accelerators", ()):
        if model.get("gpu") and not row.get("gpu"):
            yield _offering_device(model["gpu"], model["gpu_count"], model.get("gpu_memory_gb"))
    for model in row.get("attached", ()):
        for count in model["counts"]:
            yield _offering_device(model["gpu"], count, model.get("gpu_memory_gb"))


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
        entry = GCP_GPUS.get(model.name)
        if not entry or not entry.attached:
            return False
        accelerator = f"type={entry.accelerator},count={model.count}"
    try:
        gcp.placement_policy(cfg, row["machine"], accelerator, scratch)
    except ValueError:
        return False
    return True


def _capability_mismatches(request, model: _OfferingDevice, params: dict) -> tuple[str, ...]:
    """Validate capability requirements via runplz 5.15+ Accelerator/Device when installed."""
    accel_kw = request.accelerator_kwargs() if hasattr(request, "accelerator_kwargs") else None
    min_cc_param = _parse_cuda_cc(params.get("min_cuda_cc"))
    if accel_kw is None and min_cc_param is None and not params.get("accelerator_features") and not params.get("accelerator_runtimes"):
        return ()
    kind = (accel_kw or {}).get("kind") or params.get("accelerator_kind") or "gpu"
    runtimes = tuple((accel_kw or {}).get("runtimes") or (
        tuple(v.strip().lower() for v in params["accelerator_runtimes"].split(",") if v.strip())
        if params.get("accelerator_runtimes")
        else ()
    ))
    features = tuple((accel_kw or {}).get("features") or (
        tuple(v.strip().lower() for v in params["accelerator_features"].split(",") if v.strip())
        if params.get("accelerator_features")
        else ()
    ))
    min_memory_gb = (accel_kw or {}).get("min_memory_gb", request.min_gpu_memory_gb)
    count = (accel_kw or {}).get("count", request.min_gpus)
    min_cc = (accel_kw or {}).get("min_cuda_cc") or min_cc_param
    try:
        from runplz import Accelerator, Device

        req = Accelerator(
            kind=kind,
            runtimes=runtimes,
            min_memory_gb=min_memory_gb,
            count=count,
            features=features,
            min_cuda_cc=min_cc,
        )
        dev = Device(
            name=model.name,
            runtime=model.runtime,
            memory_gb=model.memory_gb,
            count=model.count or 1,
            kind=model.kind,
            features=model.features,
            cuda_cc=model.cuda_cc if model.runtime == "cuda" else None,
        )
        return req.mismatches(dev)
    except ImportError:
        reasons: list[str] = []
        if kind != model.kind:
            reasons.append("kind")
        if runtimes and model.runtime not in runtimes:
            reasons.append("runtime")
        if count > (model.count or 0):
            reasons.append("count")
        if min_memory_gb and (model.memory_gb is None or model.memory_gb < min_memory_gb):
            reasons.append("per-device memory")
        if min_cc and (model.cuda_cc is None or model.cuda_cc < min_cc):
            reasons.append("CUDA compute capability")
        reasons.extend(f"feature {f}" for f in features if f not in model.features)
        return tuple(reasons)


def _hardware(request, row, model: _OfferingDevice | None, lifetime, *, params=None):
    params = params or {}
    if (row.get("vcpus") or 0) < request.min_cpu:
        return "insufficient or unknown CPU"
    if (row.get("memory_gb") or 0) < request.min_memory_gb:
        return "insufficient or unknown host RAM"
    if lifetime is not None and lifetime < request.timeout_seconds:
        return "worker lifetime below stage timeout"
    if request.local_nvme_gb and (row.get("bundled_nvme_gb") or 0) < request.local_nvme_gb:
        return "insufficient or unverified local NVMe"
    uses_accel = getattr(request, "uses_accelerator", request.uses_gpu)
    if not uses_accel:
        return "GPU bundled with CPU placement" if (row.get("gpu_bundled") or row.get("gpu")) else None
    if not model:
        return "accelerator support unverified" if getattr(request, "uses_accelerator_spec", False) else "GPU support unverified"
    label, count, vram = model.name, model.count, model.memory_gb
    if request.gpu and not gpu_models_match(request.gpu, label):
        return "different GPU model"
    if (count or 0) < request.min_gpus:
        return "insufficient or unknown GPU count"
    if request.min_gpu_memory_gb and (vram or 0) < request.min_gpu_memory_gb:
        return "insufficient or unknown per-device VRAM"
    caps = gpu_capabilities(label)
    eff_vram = vram if vram is not None else (caps.vram_gb if caps else None)
    min_total_vram = getattr(request, "min_total_vram_gb", None)
    if min_total_vram and ((eff_vram or 0) * (count or 0)) < min_total_vram:
        return "insufficient or unknown aggregate VRAM"
    min_tc = getattr(request, "min_tensor_cores", None)
    if min_tc and ((caps.tensor_cores * (count or 0)) if caps else 0) < min_tc:
        return "insufficient or unknown Tensor Cores"
    min_tc_gen = getattr(request, "min_tensor_core_gen", None)
    if min_tc_gen and (caps.tensor_core_gen if caps else 0) < min_tc_gen:
        return "insufficient or unknown Tensor Core generation"
    mismatches = _capability_mismatches(request, model, params)
    if mismatches:
        return "accelerator capability mismatch: " + ", ".join(mismatches)
    min_tflops_raw = params.get("min_gpu_tflops")
    min_tflops = float(min_tflops_raw) if min_tflops_raw is not None else getattr(request, "min_gpu_tflops", None)
    if min_tflops is not None:
        total_tflops = (caps.tflops_fp16 * (count or 0)) if caps else 0.0
        if total_tflops < min_tflops:
            return "insufficient or unknown GPU FLOPS"
    min_vcpu_per_gpu_raw = params.get("min_vcpu_per_gpu")
    min_vpg = float(min_vcpu_per_gpu_raw) if min_vcpu_per_gpu_raw is not None else getattr(request, "min_vcpu_per_gpu", None)
    if min_vpg is not None and count and (row.get("vcpus") or 0) / count < min_vpg:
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
        tool_req = get_tool_requirement(stage.tool)
        override_reason = stage.params.get("allow_gpu_override_reason")
        uses_accel = getattr(request, "uses_accelerator", request.uses_gpu)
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
                    if tool_req.operating_mode == "cpu_only" and uses_accel and not override_reason:
                        excluded.append({**base, "reason": "CPU-only tool refused GPU worker placement"})
                        continue
                    if tool_req.operating_mode == "required_gpu" and not uses_accel:
                        excluded.append({**base, "reason": "required-GPU tool lacks GPU resource request"})
                        continue
                    if shape and machine != shape:
                        excluded.append({**base, "reason": "outside declared stage shape"})
                        continue
                    if region and region != site.region:
                        excluded.append({**base, "reason": "outside declared compute region"})
                        continue
                    quote = policy.assess(base, flows) if policy else None
                    uses_accel = getattr(request, "uses_accelerator", request.uses_gpu)
                    models = list(_models(row)) if uses_accel else []
                    for model in models or [None]:
                        candidate = base.copy()
                        candidate.update(
                            vcpus=row.get("vcpus"),
                            memory_gb=row.get("memory_gb"),
                            bundled_nvme_gb=row.get("bundled_nvme_gb"),
                        )
                        if model:
                            candidate.update(
                                gpu=model.name,
                                gpu_count=model.count,
                                gpu_memory_gb=model.memory_gb,
                                accelerator_kind=model.kind,
                                accelerator_runtime=model.runtime,
                            )
                            if model.features:
                                candidate["accelerator_features"] = list(model.features)
                            caps = gpu_capabilities(model.name)
                            if caps and model.count:
                                candidate["gpu_tflops_fp16"] = round(caps.tflops_fp16 * model.count, 1)
                                candidate["total_vram_gb"] = int((model.memory_gb or caps.vram_gb) * model.count)
                                candidate["tensor_cores"] = caps.tensor_cores * model.count
                                candidate["tensor_core_gen"] = caps.tensor_core_gen
                                candidate["vram_bandwidth_gbps"] = round(caps.memory_bandwidth_gbps * model.count, 1)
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
                        if not reason and shape and model and model.count != request.min_gpus:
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
                            bottleneck = stage.params.get("bottleneck") or getattr(request, "bottleneck", "balanced")
                            target_cpu = (
                                int(stage.params["target_cpu"])
                                if "target_cpu" in stage.params
                                else getattr(request, "desired_cpu", None)
                            )
                            sort_key = (
                                quote.priority if quote else (0, 0),
                                capability_rank_key(
                                    candidate,
                                    bottleneck=bottleneck,
                                    target_cpu=target_cpu,
                                    profile=request,
                                ),
                            )
                            equiv = evaluate_property_equivalence(request, candidate)
                            candidate["equivalence"] = equiv["summary"]
                            eligible.append((sort_key, candidate))
        eligible.sort(key=lambda pair: pair[0])
        report[key] = {
            "matches": [candidate for _, candidate in eligible], "excluded": excluded,
            "required_disk_gb": request.min_disk_gb, "quota": "unchecked", "capacity": "unreserved",
            "shape": shape, "compute_region": region,
            "operating_mode": tool_req.operating_mode,
            "reservation_scope": tool_req.effective_reservation_scope,
            "memory_headroom_fraction": tool_req.effective_memory_headroom_fraction,
            "measured": tool_req.measured,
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
