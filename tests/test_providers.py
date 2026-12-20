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
