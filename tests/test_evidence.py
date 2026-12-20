"""The paired benchmark's evidence is transient and belongs to one invocation."""

import hashlib
from types import SimpleNamespace

import pytest

from examples.colo829 import evidence, worker


def test_opaque_results_preserve_negative_evidence_and_read_provenance(tmp_path, monkeypatch):
    path = tmp_path / evidence.PAYLOAD
    results = [
        SimpleNamespace(variant="v1", reads=("a", "b"), phase=("v2",), proteins=["AAA"], coverage=5),
        SimpleNamespace(variant="v2", reads=(), phase=(), proteins=[], coverage=0),
    ]
    key = evidence.identity(["fixture"])
    evidence.produce(path, key, results)
    expected = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    first = evidence.consume(path, key, expected)
    first[0].proteins.clear()
    assert evidence.consume(path, key, expected) == results
    monkeypatch.setattr(evidence.pickle, "load", lambda _: pytest.fail("decoded before verification"))
    with pytest.raises(ValueError, match="changed"):
        evidence.consume(path, evidence.identity(["changed"]), expected)
    for bad in ("", "sha256:" + "0" * 64):
        with pytest.raises(ValueError, match="Untrusted"):
            evidence.consume(path, key, bad)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Untrusted"):
        evidence.consume(path, key, expected)


def test_contract_keys_all_extraction_inputs(monkeypatch):
    config = {"inputs": {"ref": "ref", "gtf": "annotation"}, "pins": evidence.PINS}
    bindings = {
        name: {"version": str(n), "sha256": f"sha256:{n:064x}"}
        for n, name in enumerate(["rna.bam", "rna.bam.bai", "expression.tsv", "somatic.vcf.gz", "phased.vcf.gz"])
    }
    source = worker.source_id(config, bindings)
    for name, item in bindings.items():
        changed = {**bindings, name: {**item, "version": "new"}}
        assert source != worker.source_id(config, changed)
    variant = SimpleNamespace(contig="1", start=1, ref="C", alt="G")
    kwargs = {
        "variants": [variant], "germline_variants": [], "nc_orf_catalog": "bundled", "filter_thresholds": {},
    }
    monkeypatch.setattr(evidence, "version", evidence.PINS.__getitem__)
    key = evidence.contract(kwargs, source)
    assert key != evidence.contract({**kwargs, "germline_variants": [variant]}, source)
    assert key != evidence.contract({**kwargs, "filter_thresholds": {"n": 4}}, source)
    monkeypatch.setattr(evidence, "version", lambda _: "other")
    with pytest.raises(ValueError, match="version"):
        evidence.contract(kwargs, source)


def test_driver_requires_producer_digest_independent_of_bucket(tmp_path):
    pytest.importorskip("runplz", minversion="5.10.0")
    from examples.colo829.benchmark import Delivery

    plans = {"evidence": {"files": {"rank": {"None": [evidence.PAYLOAD]}}}}
    driver = Delivery(tmp_path, plans, {"rank": {"depends_on": ["evidence"]}}, False)
    driver.metrics["evidence"] = {"transport": {"sha256": "cpu"}}
    driver.artifacts[evidence.PAYLOAD] = {"version": "123", "sha256": "bucket"}
    with pytest.raises(ValueError, match="Unexpected evidence"):
        driver.inputs("rank", None)
    driver.artifacts[evidence.PAYLOAD]["sha256"] = "cpu"
    assert driver.inputs("rank", None)[evidence.PAYLOAD]["transport"] == {"sha256": "cpu"}
    assert "transport" not in driver.artifacts[evidence.PAYLOAD]
