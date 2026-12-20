"""Read-only stage comparisons across scoped runplz inventories."""

from __future__ import annotations

from .locality import Flow, Locality, Route, Site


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


def _hardware(request, row, model, lifetime):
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
    ):
        return "different GPU model"
    if (count or 0) < request.min_gpus:
        return "insufficient or unknown GPU count"
    if request.min_gpu_memory_gb and (vram or 0) < request.min_gpu_memory_gb:
        return "insufficient or unknown per-device VRAM"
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
                        if model:
                            candidate.update(gpu=model[0], gpu_count=model[1], gpu_memory_gb=model[2])
                        reason = _hardware(request, row, model, catalog.get("worker_lifetime_seconds"))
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
                            eligible.append((quote.priority if quote else (0, 0), candidate))
        eligible.sort(key=lambda pair: pair[0])
        report[key] = {
            "matches": [candidate for _, candidate in eligible], "excluded": excluded,
            "required_disk_gb": request.min_disk_gb, "quota": "unchecked", "capacity": "unreserved",
            "shape": shape, "compute_region": region,
        }
    return report
