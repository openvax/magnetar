"""The paired benchmark's evidence is transient and belongs to one invocation."""

import hashlib
from types import SimpleNamespace

import pytest

from magnetar.cloud_pipeline import pins as evidence
from magnetar.cloud_pipeline import worker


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
    monkeypatch.setattr(evidence, "_EvidenceReader", lambda _: pytest.fail("decoded before verification"))
    with pytest.raises(ValueError, match="changed"):
        evidence.consume(path, evidence.identity(["changed"]), expected)
    for bad in ("", "sha256:" + "0" * 64):
        with pytest.raises(ValueError, match="Untrusted"):
            evidence.consume(path, key, bad)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="Untrusted"):
        evidence.consume(path, key, expected)


def test_contract_keys_all_extraction_inputs(monkeypatch):
    config = {
        "inputs": {"ref": "ref", "gtf": "annotation"},
        "pins": evidence.PINS,
        "patient": {"patient_id": "PT01", "hla_alleles": ["HLA-A*02:01", "HLA-B*07:02"]},
    }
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
    from magnetar.cloud_pipeline.runner import Delivery

    plans = {"evidence": {"files": {"rank": {"None": [evidence.PAYLOAD]}}}}
    driver = Delivery(tmp_path, plans, {"rank": {"depends_on": ["evidence"]}}, False)
    driver.metrics["evidence"] = {"transport": {"sha256": "cpu"}}
    driver.artifacts[evidence.PAYLOAD] = {"version": "123", "sha256": "bucket"}
    with pytest.raises(ValueError, match="Unexpected evidence"):
        driver.inputs("rank", None)
    driver.artifacts[evidence.PAYLOAD]["sha256"] = "cpu"
    assert driver.inputs("rank", None)[evidence.PAYLOAD]["transport"] == {"sha256": "cpu"}
    assert "transport" not in driver.artifacts[evidence.PAYLOAD]


def test_replay_rebinds_only_archived_genome_to_local_index(tmp_path, monkeypatch):
    import sys
    from types import ModuleType

    # Use the pinned Genome reduction without importing the optional stack.
    module = ModuleType("varcode.genome")
    package = ModuleType("varcode")
    monkeypatch.setitem(sys.modules, "varcode", package)
    monkeypatch.setitem(sys.modules, "varcode.genome", module)
    package.genome = module

    class Genome:
        def __init__(self, state):
            self.state = state

        @classmethod
        def from_dict(cls, state):
            return cls(state)

        def __reduce__(self):
            return type(self).from_dict, (self.state,)

    Genome.__module__ = module.__name__
    Genome.__qualname__ = "Genome"
    module.Genome = Genome
    path = tmp_path / evidence.PAYLOAD
    first = tmp_path / "producer"
    first.mkdir()
    old = str(first / "ref.fa")
    state = {"fasta": old, "ensembl_release": 115, "verify": False}
    g = Genome(state)
    evidence.produce(path, "key", [g, g, Genome({"fasta": None}), old])
    expected = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    second = tmp_path / "scorer"
    second.mkdir()
    monkeypatch.chdir(second)
    (second / "ref.fa").write_text(">chr1\nCC\n")
    with pytest.raises(ValueError, match="Missing local indexed"):
        evidence.consume(path, "key", expected)
    (second / "ref.fa.fai").touch()
    a, b, implicit, other = evidence.consume(path, "key", expected)
    assert type(a) is Genome and a is b
    assert a.state == {**state, "fasta": str(second.resolve() / "ref.fa")}
    assert implicit.state == {"fasta": None}
    assert other == old and state["fasta"] == old
    with pytest.raises(ValueError, match="Unexpected evidence reference"):
        evidence._ScoringGenome.from_dict({"fasta": "/unrelated/other.fa"})
