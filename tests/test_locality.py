"""No provider calls. Compare directional quotes with a known regional or zonal origin."""

import pytest

from magnetar.locality import Flow, Locality, Route, Site

HOME = Site("gcp", "us-east1")
WEST = Site("gcp", "us-west1")
AWS = Site("aws", "us-east-1")
GIB = 1 << 30


def worker(site, zone="b"):
    return {"provider": site.provider, "region": site.region, "zone": (site.region + zone)}


def test_scoped_directional_quotes_and_output_cap():
    inventory = [Flow(HOME, 90 * GIB), Flow(HOME, 5 * GIB, "write")]
    routes = (Route(HOME, WEST, .02), Route(WEST, HOME, .08))
    locality = Locality((HOME, WEST), routes, 95 * GIB, 2.2)
    local = locality.assess(worker(HOME), inventory)
    paid = locality.assess(worker(WEST), inventory)
    assert local.allowed and paid.allowed and local.priority < paid.priority
    assert paid.usd == pytest.approx(2.2)
    assert (paid.read_bytes, paid.write_bytes) == (90 * GIB, 5 * GIB)
    assert not locality.assess(worker(AWS), inventory).allowed
    assert not Locality((WEST,), routes[:1], 95 * GIB, 100).assess(worker(WEST), inventory).allowed
    assert not Locality((WEST,), routes + routes, 95 * GIB, 100).assess(worker(WEST), inventory).allowed
    assert not Locality((WEST,), routes, 94 * GIB, 100).assess(worker(WEST), inventory).allowed
    assert not Locality((WEST,), routes, 95 * GIB, 2.19).assess(worker(WEST), inventory).allowed


def test_confirmed_zero_and_distinct_providers():
    other = Site("aws", HOME.region)
    policy = Locality((HOME, AWS, other), (Route(HOME, AWS, 0),), GIB)
    flows = [Flow(HOME, GIB)]
    quote = policy.assess(worker(AWS), flows)
    assert quote.allowed and quote.priority == policy.assess(worker(HOME), flows).priority
    assert not policy.assess(worker(other), flows).allowed
    assert not policy.assess(worker(AWS) | {"zone": None}, flows).allowed


def test_unpriced_or_disallowed_zone_excludes_bound_fallback_group():
    a = Site("aws", "us-east-1", "us-east-1a")
    b = Site("aws", "us-east-1", "us-east-1b")
    candidates = [worker(AWS, "a"), worker(AWS, "b")]
    flows = [Flow(a, 2 * GIB)]
    assert not Locality((AWS,)).group(candidates, flows).allowed
    assert not Locality((a,)).group(candidates, flows).allowed
    quote = Locality((AWS,), (Route(a, b, .01),), 2 * GIB, .02).group(candidates, flows)
    assert quote.allowed and quote.usd == .02


@pytest.mark.parametrize("invalid", [-1, None, True, float("inf"), float("nan")])
def test_invalid_route_and_inventory(invalid):
    with pytest.raises(ValueError):
        Route(HOME, AWS, invalid)
    with pytest.raises(ValueError):
        Flow(HOME, invalid)
