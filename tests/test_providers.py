"""No provider commands or credentials required."""

import json
import time

import pytest

from magnetar.cli import main
from magnetar.locality import Flow, Locality, Route, Site
from magnetar.providers import order_zones

inv = pytest.importorskip("runplz.inventory")


def snapshot(scope, machines):
    return {
        **scope.observation("test catalog", 600), "status": "observed",
        "offerings": [
            {"zone": z, "machine": m, "gpu": "H100", "gpu_count": 2, "memory_gb": 468}
            for m in machines for z in scope.zones
        ],
    }


def forecast(scope, candidate):
    return {
        **scope.observation("test forecast", 60), "status": "observed",
        "wait_category": "within_30_minutes" if candidate["zone"].endswith("b") else "over_30_minutes_or_unknown",
    }


def test_scoped_aws_and_gce_read_only(tmp_path, capsys, monkeypatch):
    queries = []
    aws = {"provider": "aws", "account": "123456789012", "region": "us-east-1", "zones": ["us-east-1a"]}
    gce = {"provider": "gcp", "account": "example", "region": "us-central1", "zones": ["us-central1-b"]}
    sites = tmp_path / "sites.json"
    sites.write_text(json.dumps([
        {"scope": aws, "machines": ["g5.12xlarge"], "provisioning": "spot"},
        {"scope": gce, "machines": ["a3-highgpu-2g"], "provisioning": "flex_start", "worker_lifetime_seconds": 3600},
    ]))

    def read(scope, candidate):
        queries.append((scope.provider, candidate["zone"], candidate["provisioning"]))
        if scope.provider == "aws":
            return {**scope.observation("spot", 60), "status": "observed", "placement_score": 9}
        return forecast(scope, candidate)

    monkeypatch.setattr(inv, "snapshot", snapshot)
    monkeypatch.setattr(inv, "forecast", read)
    assert main(["inventory", str(sites)]) == 0
    results = json.loads(capsys.readouterr().out)
    assert results[0]["offerings"][0]["forecast"]["placement_score"] == 9
    assert results[1]["offerings"][0]["forecast"]["wait_category"] == "within_30_minutes"
    assert queries == [("aws", "us-east-1a", "spot"), ("gcp", "us-central1-b", "flex_start")]
    sites.write_text(json.dumps([{"scope": {**gce, "zones": ["us-east1-b"]}, "machines": ["n2-standard-8"]}]))
    assert main(["inventory", str(sites)]) == 2
    assert len(queries) == 2


def test_zone_preference_expiry_and_data_cost(monkeypatch):
    scope = inv.Scope("gcp", "example", "us-central1", ("us-central1-a", "us-central1-b"))
    choices = [
        {"machine": "a3-highgpu-2g", "gpu": "H100", "gpu_count": 2, "provisioning": "flex_start",
         "zone": z, "provider": "gcp", "region": scope.region, "project": "example"}
        for z in scope.zones
    ]
    monkeypatch.setattr(inv, "snapshot", snapshot)
    monkeypatch.setattr(inv, "forecast", forecast)
    assert order_zones(scope, choices) == choices[::-1]
    a, b = (Site("gcp", scope.region, z) for z in scope.zones)
    flows = [Flow(a, 2**30)]
    policy = Locality((a, b), (Route(a, b, 0.02),), 2**30, 0.02)
    assert order_zones(scope, choices, locality=policy, flows=flows) == choices
    with pytest.raises(ValueError, match="outside"):
        order_zones(scope, choices, locality=Locality((a, b)), flows=flows)
    with pytest.raises(ValueError, match="scope"):
        order_zones(scope, [{**choices[0], "project": "other"}])
    for observed in (time.time() - 90, time.time() + 90):
        def expired(s, c, t=observed):
            return {**forecast(s, c), "observed_at": t}

        monkeypatch.setattr(inv, "forecast", expired)
        assert order_zones(scope, choices) == choices


def test_missing_attachment_is_uncertainty(monkeypatch):
    scope = inv.Scope("gcp", "demo", "us-east1", ("us-east1-c",))
    c = {"provider": "gcp", "project": "demo", "zone": "us-east1-c", "region": scope.region,
         "machine": "n1-highmem-96", "gpu": "T4", "gpu_count": 4, "accelerator": "type=nvidia-tesla-t4,count=4",
         "provisioning": "on_demand"}
    reasons = []
    monkeypatch.setattr(inv, "snapshot", snapshot)
    monkeypatch.setattr(inv, "forecast", lambda *_: pytest.fail("should not forecast on demand"))
    assert order_zones(scope, [c], record=lambda reason, **kw: reasons.append(reason)) == [c]
    assert reasons == ["catalog attachment unknown, no forecast"]


def test_compare_workflow_by_location_and_per_device_memory(tmp_path, monkeypatch, capsys):
    from magnetar import Pipeline, save_workflow_spec

    home, remote = "gcp/us-east1", "aws/us-east-1"
    sites = [
        {"scope": {"provider": "gcp", "region": "us-east1", "zones": ["us-east1-b"], "account": "demo"},
         "machines": ["n2-standard-16", "n1-standard-16"]},
        {"scope": {"provider": "aws", "region": "us-east-1", "zones": ["us-east-1a"], "account": "123456789012"},
         "machines": ["p5.48xlarge"]},
    ]
    wf = (
        Pipeline("demo", output_uri=str(tmp_path))
        .stage("prep", tool="minimap2", cpu=16, command=("echo", "hidden"))
        .stage("score", tool="deepsomatic", cpu=16, vram_gb=40, min_gpus=2, command=("echo", "hidden"))
        .build()
    )
    save_workflow_spec(wf, tmp_path / "workflow_spec.json")

    def read(scope, machines):
        zone, = scope.zones
        rows = [
            {"zone": zone, "machine": machine, "memory_gb": 64, "vcpus": 16, "gpu_bundled": False}
            for machine in machines
        ]
        if scope.provider == "aws":
            rows[0].update(gpu_bundled=True, accelerators=[{"gpu": "H100", "gpu_count": 8, "gpu_memory_gb": 80}])
        else:
            rows[1]["attached"] = [{"gpu": "T4", "counts": [2, 4], "gpu_memory_gb": 16}]
        return {**scope.observation("catalog", 60), "status": "observed", "offerings": rows, "machines": machines}

    monkeypatch.setattr(inv, "snapshot", read)
    policy = tmp_path / "policy.json"

    def check(config):
        policy.write_text(json.dumps({"home": home, "sites": sites, "stages": config}))
        assert main(["inventory", str(policy), "--workflow", str(tmp_path)]) == 0
        text = capsys.readouterr().out
        assert "hidden" not in text
        return json.loads(text)["stages"]

    local = check({})
    assert [c["machine"] for c in local["prep"]["matches"]] == ["n2-standard-16", "n1-standard-16"]
    assert not local["score"]["matches"]
    assert any("VRAM" in c["reason"] for c in local["score"]["excluded"])
    cfg = {
        "flows": [{"direction": "read", "size": 2**30}, {"direction": "write", "size": 2**30}],
        "routes": [{"source": home, "destination": remote, "usd_per_gib": 0.02}],
        "max_bytes": 2**31, "max_usd": 0.10,
    }
    assert not check({"score": cfg})["score"]["matches"]
    cfg["routes"].append({"source": remote, "destination": home, "usd_per_gib": 0.08})
    matched = check({"score": cfg})["score"]
    gpu, = matched["matches"]
    assert gpu["transfer_usd"] == pytest.approx(0.10)
    assert gpu["gpu_count"] == 8 and matched["quota"] == "unchecked"
    cfg["max_usd"] = 0.09
    assert not check({"score": cfg})["score"]["matches"]


def test_unusable_model_and_stale_inventory_are_explained(tmp_path):
    from magnetar import Pipeline
    from magnetar.matching import match_workflow

    wf = Pipeline("g", output_uri=str(tmp_path)).stage(
        "test", tool="deepsomatic", gpu="H100", min_gpus=2, command=("echo", "test"),
    ).build()
    scope = inv.Scope("gcp", "demo", "us-central1", ("us-central1-a",))
    data = snapshot(scope, ["a3-highgpu-2g"])
    data.update(machines=["a3-highgpu-2g"], provisioning="on_demand")
    data["offerings"][0].update(vcpus=52, gpu_bundled=True)

    def fit():
        return match_workflow(wf, [data], home="gcp/us-central1")["test"]

    assert "unsupported GCE" in fit()["excluded"][0]["reason"]
    data.update(provisioning="flex_start", worker_lifetime_seconds=12600)
    assert fit()["matches"][0]["machine"] == "a3-highgpu-2g"
    data["observed_at"] = 0
    assert fit()["excluded"][0]["reason"] == "catalog stale"
    with pytest.raises(ValueError, match="Unknown workflow stage"):
        match_workflow(wf, [data], home="gcp/us-central1", stages={"other": {}})
    with pytest.raises(ValueError, match="read and write"):
        match_workflow(wf, [data], home="gcp/us-central1", stages={"test": {"flows": [{"direction": "read", "size": 1}]}})


def test_machine_and_region_pins_are_not_lower_bounds(tmp_path):
    from magnetar import Pipeline
    from magnetar.matching import match_workflow

    spec = Pipeline("demo", output_uri=str(tmp_path)).stage(
        "prep", tool="minimap2", command=("echo", "demo"),
        params={"shape": "n2-standard-16", "compute_region": "us-east1"},
    ).build()
    catalogs = []
    for region in ("us-east1", "us-central1"):
        zone = region + "-b"
        scope = inv.Scope("gcp", "demo", region, (zone,))
        machines = ["n2-standard-16", "n2-standard-64"]
        catalogs.append({
            **scope.observation("catalog", 600), "status": "observed", "provisioning": "on_demand",
            "machines": machines, "offerings": [
                {"machine": m, "zone": zone, "vcpus": n, "memory_gb": 4 * n}
                for m, n in zip(machines, [16, 64], strict=True)
            ],
        })
    result = match_workflow(spec, catalogs, home="gcp/us-east1")["prep"]
    single, = result["matches"]
    assert single["machine"] == "n2-standard-16" and single["zone"] == "us-east1-b"
    assert {c["reason"] for c in result["excluded"]} == {
        "outside declared stage shape", "outside declared compute region",
    }
