"""The benchmark may never provision a worker in CI."""

import json
import math
import runpy
from argparse import Namespace
from pathlib import Path

import pytest

from magnetar.cloud_pipeline import worker


def test_somatic_avoids_oom_partition_and_covers_whole_genome():
    cmd = worker.pbrun("deepsomatic", 4)
    assert "--run-partition" not in cmd and cmd[2:6] == ["--mode", "pacbio", "--num-gpus", "4"]
    assert [cmd[i + 1] for i, t in enumerate(cmd) if t == "-L"] == [f"chr{x}" for x in [*range(1, 23), "X", "Y"]]
    assert cmd[cmd.index("--in-tumor-bam") + 1] == "tumor.bam"
    assert cmd[cmd.index("--in-normal-bam") + 1] == "normal.bam"
    normal = worker.pbrun("deepvariant", 8, host_gib=384)
    assert normal[normal.index("--gpu-num-per-partition") + 1] == "4"
    assert "normal.bam" in normal and "tumor.bam" not in normal


def test_gencode_windows_and_junctions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Path("genes.gtf").write_text(
        "".join(
            f'chr1\ttest\t{kind}\t{start}\t{end}\t.\t+\t.\tgene_id "G.2"; gene_name "name"; transcript_id "T.1";\n'
            for kind, start, end in (
                ("transcript", 10, 200),
                ("exon", 10, 50),
                ("exon", 101, 200),
                ("CDS", 10, 50),
                ("CDS", 101, 200),
            )
        )
    )
    assert worker.annotation() == {"T.1": ("G", "name")}
    assert Path("coding.bed").read_text() == "chr1\t0\t225\n"
    assert Path("junctions.bed").read_text().startswith("chr1\t49\t101\t")


def test_realization_without_submission(tmp_path):
    pytest.importorskip("runplz", minversion="5.10.0")
    from magnetar.cloud_pipeline import runner as b

    roles = (*b.ALIGN, "germline", "somatic", "phase", "evidence", "rank")
    for bad in (math.nan, -1, 190):
        with pytest.raises(ValueError):
            b.budget(roles, "L4", bad, 200)
    with pytest.raises(ValueError):
        b.budget(roles, "A100", 0, 999)
    for gpu in ("A100", "L4", "T4"):
        root = tmp_path / gpu
        root.mkdir()
        args = Namespace(
            mode="plan",
            project="example",
            subnet="example",
            storage="gs://example/results",
            zone="us-east1-b",
            accelerator=gpu,
        )
        assert b.budget(roles, gpu, 8, 200)["planned_upper_usd"] <= 200
        spec = b.build(root, roles, args, {"run_id": "demo"})
        stages = {s.stage_id: s.to_dict() for s in spec.stages}
        plans = b.handoffs(stages, spec, args)
        assert stages["phase"]["depends_on"] == ["normal", "tumor", "germline"]
        assert "rna.bam.bai" in plans["rna"]["files"]["rank"]["None"]
        data = {k: {"uri": "gs://example/data", "version": "123", "size": 19} for k in (*b.ALIGN, "ref", "gtf")}
        b.prepare_code(root / "code")
        assert "runplz==5.28.2" in (root / "code/pyproject.toml").read_text()
        for s in spec.stages:
            b.bind(root / "code", spec, s, args, data, plans)
            outputs = runpy.run_path(str(root / "code" / f"job_{s.stage_id}.py"))["outputs"]
            target = outputs[0].target.uri.rstrip("/")
            if s.stage_id in plans:
                assert target == plans[s.stage_id]["prefix"]
            if s.stage_id in b.TEMP:
                assert target == f"gs://example/results/scratch/runs/demo/work/{s.stage_id}"
            else:
                assert target == f"gs://example/results/demo/{s.stage_id}"
            plan = json.loads((root / (s.stage_id + ".plan.json")).read_text())
            if s.stage_id in ("germline", "somatic"):
                caller = plan["caller"]
                assert caller["partitions"] * caller["gpus_per_partition"] == s.resources.min_gpus
                assert caller["host_gib"] == s.resources.min_memory_gb
                assert caller["container_gib"] + caller["outside_container_gib"] == caller["host_gib"]
                assert caller["outside_container_gib"] >= 64
                assert caller["budget_gib"] <= caller["container_gib"]
                assert caller["image"] == worker.IMAGE
                if s.resources.gpu == "T4":
                    assert caller["prior_peak_gib"] == (300.93 if s.stage_id == "germline" else 236.13)
                else:
                    assert caller["prior_peak_gib"] is None
                if gpu == "A100" and s.stage_id == "somatic":
                    assert caller["container_gib"] == 276
                    assert caller["partitions"] == 1
            if s.stage_id == "rank":
                assert s.resources.min_gpus == 2
                assert all(candidate["gpu_count"] == 2 for candidate in plan["candidates"])
            if gpu == "T4" and s.resources.gpu:
                count = 2 if s.stage_id == "rank" else 4
                assert plan["candidates"][0]["accelerator"] == f"type=nvidia-tesla-t4,count={count}"
            assert plan["worker"]["capacity_wait_seconds"] == (120 if s.resources.gpu else 0)
            assert plan["worker"]["lifetime"]["termination_action"] == "DELETE"
            assert plan["candidates"][0]["machine"] == s.params["shape"]


def test_bounded_prefetch_and_order():
    import threading

    finished = threading.Event()
    seen = []

    def read_at(offset, count):
        seen.append(offset)
        if offset == 0:
            assert finished.wait(3)
        else:
            finished.set()
        return b"abcdefghijk"[offset : offset + count]

    stream = worker.ordered_ranges(read_at, 11, block_size=4, workers=2)
    assert next(stream) == b"abcd"
    assert sorted(seen) == [0, 4]
    assert list(stream) == [b"efgh", b"ijk"]
    with pytest.raises(ValueError, match="input range"):
        list(worker.ordered_ranges(lambda *_: b"", 1))
    with pytest.raises(ValueError, match="positive"):
        list(worker.ordered_ranges(read_at, 0))


def test_object_generation_and_checksum(monkeypatch, tmp_path):
    import base64
    import io

    crc = pytest.importorskip("google_crc32c")
    storage = pytest.importorskip("runplz.storage")
    payload = b"AGTC" * (2**21 + 43)
    checksum = base64.b64encode(crc.Checksum(payload).digest()).decode("ascii")
    item = {"uri": "gs://example/reads.bam", "size": len(payload), "version": "321", "crc32c": checksum}

    class Ref:
        def open(self, mode, *, offset, length):
            assert mode == "rb" and length <= 8 << 20
            return io.BytesIO(payload[offset : offset + length])

    def ref(uri, **kwargs):
        assert uri == item["uri"] and kwargs == {"version": "321", "kind": "file"}
        return Ref()

    monkeypatch.setattr(storage, "ref", ref)
    path = tmp_path / "reads"
    worker.pump_reads(item, path.open("wb"))
    assert path.read_bytes() == payload
    for bad, message in (
        ({"version": None}, "generation"),
        ({"crc32c": "AAAAAA=="}, "checksum"),
        ({"size": len(payload) + 1}, "range"),
    ):
        sink = path.open("wb")
        with pytest.raises(ValueError, match=message):
            worker.pump_reads({**item, **bad}, sink)
        assert sink.closed


def test_sa_cigar_from_observed_alignment():
    from magnetar.cloud_pipeline.fusion_input import rewrite_links

    entries = {("chr1", "7", "-"): [("5S3=1X1=", 30, 1)]}
    assert rewrite_links("chr1,7,-,5S5M,30,1;", entries) == "chr1,7,-,5S3=1X1=,30,1;"
    with pytest.raises(ValueError, match="Inconsistent"):
        rewrite_links("chr1,7,-,5S5M,30,2;", entries)
    with pytest.raises(ValueError, match="Missing"):
        rewrite_links("chr2,7,-,5S5M,30,1;", entries)


def test_rebuild_sa_does_not_modify_original(tmp_path):
    pysam = pytest.importorskip("pysam")
    from magnetar.cloud_pipeline.fusion_input import convert

    path = tmp_path / "in.bam"
    dest = tmp_path / "out.bam"
    header = pysam.AlignmentHeader.from_references(["chr1"], [200])
    with pysam.AlignmentFile(path, "wb", header=header) as writer:
        for flag, pos, cigar, nm, sa in [
            (0, 1, "5=5S", 0, "chr1,20,+,5S5M,30,1;"),
            (2048, 20, "5S2=1X2=", 1, "chr1,1,+,5M5S,30,0;"),
        ]:
            sam = f"id\t{flag}\tchr1\t{pos}\t30\t{cigar}\t*\t0\t0\tATGCATGCAT\tIIIIIIIIII\tNM:i:{nm}\tSA:Z:{sa}"
            writer.write(pysam.AlignedSegment.fromstring(sam, header))
        broken = sam.replace("id\t", "missing\t", 1)
        writer.write(pysam.AlignedSegment.fromstring(broken, header))
    before = path.read_bytes()
    assert convert(path, dest, 1) == {
        "records": 3,
        "split_records": 3,
        "updated_records": 2,
        "excluded_groups": 1,
        "excluded_records": 1,
        "accepted_groups": 1,
    }
    assert path.read_bytes() == before
    with pysam.AlignmentFile(dest, "rb") as reader:
        assert [r.get_tag("SA") for r in reader] == ["chr1,20,+,5S2=1X2=,30,1;", "chr1,1,+,5=5S,30,0;"]


def test_fusion_rejects_partial_bed_despite_success(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    def fake_run(*args, **kwargs):
        if args[:2] == ("pbfusion", "discover"):
            (tmp_path / "pbfusion.breakpoints.groups.bed").write_text("partial")
            kwargs["stdout"].write("thread panicked at src/transcript.rs")

    monkeypatch.setattr(worker, "run", fake_run)
    with pytest.raises(RuntimeError, match="panic"):
        worker.fusions(tmp_path, 8)


def test_peptide_evidence_is_column_specific():
    from io import StringIO

    controls = ("ALPHAONE", "BETATWO", "GAMMATHREE", "ALPHA")
    table = StringIO("#metadata=ALPHAONE\npeptide\tcontext\nXBETATWO\tGAMMATHREE\nALPHAONE\tGAMMATHREE\n")
    result = worker.audit_table(table, "epitopes.tsv", expected_peptides=controls)
    assert result == {"rows": 2, "peptides": ["ALPHAONE"], "column": "peptide"}
    iso = StringIO("protein_sequence,predicted_effect_mutant_protein_sequence\nXBETATWO,ALPHAONE\n")
    result = worker.audit_table(iso, "isovar.csv", expected_peptides=controls)
    assert result["peptides"] == ["BETATWO"]
    assert result["predicted_effect_peptides"] == ["ALPHA", "ALPHAONE"]
    assert worker.audit_table(
        StringIO("gene,amino_acids\nGAMMATHREE,XBETATWO\n"),
        "ranked.csv",
        expected_peptides=controls,
    )["peptides"] == ["BETATWO"]
    # Without expected_peptides, audit_table validates structure without hardcoded peptide scanning.
    plain = worker.audit_table(StringIO("gene,amino_acids\nBRAF,XBETATWO\n"), "ranked.csv")
    assert plain == {"rows": 1, "column": "amino_acids"}
    for bad in ("other\nGAMMATHREE\n", "peptide\n", "peptide\tpeptide\nX\tY\n", "peptide\nA\tB\n"):
        with pytest.raises(ValueError):
            worker.audit_table(StringIO(bad), "epitopes.tsv")


def test_retry_before_emitting_range(tmp_path, monkeypatch):
    import io

    pytest.importorskip("google_crc32c")
    storage = pytest.importorskip("runplz.storage")
    from runplz.storage.errors import StorageIntegrityError, StorageTransientError

    failures = [StorageTransientError, TimeoutError]
    reads = []

    class Ref:
        def open(self, mode, *, offset, length):
            reads.append((offset, length))
            if failures:
                raise failures.pop(0)()
            return io.BytesIO(b"123456789")

    monkeypatch.setattr(storage, "ref", lambda *a, **kw: Ref())
    monkeypatch.setattr(worker.time, "sleep", lambda _: None)
    item = {"uri": "gs://example/x", "version": "123", "size": 9, "crc32c": "4waSgw=="}
    dest = tmp_path / "out"
    worker.pump_reads(item, dest.open("wb"))
    assert reads == [(0, 9)] * 3
    assert dest.read_bytes() == b"123456789"
    for failure, count in ((StorageIntegrityError, 1), (StorageTransientError, 3)):
        reads.clear()
        failures[:] = [failure] * 4
        with pytest.raises(failure):
            worker.pump_reads(item, dest.open("wb"))
        assert reads == [(0, 9)] * count
        assert not dest.read_bytes()


def test_replaced_bam_during_preflight(monkeypatch):
    from types import SimpleNamespace

    pytest.importorskip("runplz.storage")
    from magnetar.cloud_pipeline import runner as b

    assays = [
        SimpleNamespace(assay_type=kind, role=role, bam=f"gs://example/{role}", realign=True)
        for kind, role in (("wgs", "normal"), ("wgs", "tumor"), ("bulk_rna", "rna"))
    ]
    manifest = SimpleNamespace(
        patient_id="COLO829", assays=assays, reference_fasta="gs://example/ref", annotation_gtf="gs://example/gtf"
    )
    monkeypatch.setattr(b, "load_patient_manifest", lambda _: manifest)
    monkeypatch.setattr(b.subprocess, "check_output", lambda *a, **kw: "us-east1")
    versions = iter(["old", "new"])
    monkeypatch.setattr(b, "source", lambda uri: {"version": next(versions) if uri.endswith("rna") else "same"})
    monkeypatch.setattr(
        b, "run_preflight_checks", lambda *a, **kw: SimpleNamespace(ok=True, headers_checked=3, skipped_checks=[])
    )
    with pytest.raises(ValueError, match="generation changed"):
        b.verify_sources("example", "gs://example/results")


def test_caller_limits_and_partitions():
    assert worker.caller_memory_gib("deepsomatic", 416) == 310
    for devices, host, limit, per_partition in ((4, 624, 560, 2), (4, 416, 352, 2), (8, 384, 320, 4)):
        assert worker.caller_memory_gib("deepvariant", host) == limit
        cmd = worker.pbrun("deepvariant", devices, host_gib=host)
        assert int(cmd[cmd.index("--gpu-num-per-partition") + 1]) == per_partition
        assert devices % per_partition == 0 and worker.caller_plan("deepvariant", devices, host)["budget_gib"] <= limit
    with pytest.raises(ValueError, match="host RAM"):
        worker.pbrun("deepvariant", 4, host_gib=192)
    with pytest.raises(ValueError, match="shape"):
        worker.pbrun("deepvariant", 4)


def test_caller_memory_boundaries_and_concurrency():
    for host, partitions in ((384, 2), (575, 2), (576, 4), (624, 4)):
        assert worker.caller_plan("deepvariant", 4, host, 4)["partitions"] == partitions
    for tool, host in (("deepvariant", 340), ("deepvariant", 383), ("deepsomatic", 339)):
        with pytest.raises(ValueError, match="host RAM"):
            worker.caller_plan(tool, 4, host)
    for n, count in ((2, 2), (4, 3), (8, 0)):
        with pytest.raises(ValueError, match="shape"):
            worker.caller_plan("deepvariant", n, 624, count)
    a = worker.pbrun("deepvariant", 4, host_gib=624, max_partitions=4)
    b = worker.pbrun("deepvariant", 4, host_gib=624)
    assert a[:-1] == b[:-1] and a[-2:] == ["--gpu-num-per-partition", "1"] and b[-1] == "2"
    assert worker.caller_plan("deepvariant", 4, 624, 2)["budget_gib"] == 320


@pytest.mark.parametrize(
    "cpus,maximum,partitions,peak",
    [(96, 2, 2, 300.93), (96, 4, 4, 318.93), (64, 2, 2, 273.84), (64, 4, 2, 273.84)],
)
def test_t4_caller_profiles(tmp_path, cpus, maximum, partitions, peak):
    pytest.importorskip("runplz", minversion="5.10.0")
    from magnetar.cloud_pipeline import runner as b

    args = Namespace(
        mode="plan", project="example", subnet="example", storage="gs://example/results",
        zone="us-east1-d", accelerator="T4", deepvariant_max_partitions=maximum, deepvariant_t4_cpus=cpus,
    )
    spec = b.build(tmp_path, ("normal", "germline"), args, {"run_id": "demo"})
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = b.handoffs(stages, spec, args)
    b.prepare_code(tmp_path / "code")
    data = {"ref": {"uri": "gs://example/data", "version": "123", "size": 19}}
    b.bind(tmp_path / "code", spec, spec.stage_map()["germline"], args, data, plans)
    caller = json.loads((tmp_path / "germline.plan.json").read_text())["caller"]
    assert (caller["partitions"], caller["gpus_per_partition"]) == (partitions, 4 // partitions)
    assert caller["prior_peak_gib"] == peak < caller["budget_gib"] <= caller["container_gib"]
    cmd = worker.pbrun("deepvariant", 4, host_gib=caller["host_gib"], max_partitions=maximum)
    assert int(cmd[cmd.index("--num-cpu-threads-per-stream") + 1]) == caller["cpu_threads_per_stream"] == 8
    assert int(cmd[cmd.index("--gpu-num-per-partition") + 1]) == caller["gpus_per_partition"]
    assert f"'max_partitions': {maximum}" in (tmp_path / "code/job_germline.py").read_text()
    assert spec.stage_map()["germline"].params["shape"] == f"n1-highmem-{cpus}"
    costs = b.budget(["germline"], "T4", 0, 200, deepvariant_t4_cpus=cpus)
    assert costs["workers_usd"]["germline"] == (13.67 if cpus == 96 else 10.14)


def test_t4_cpu_selection_rejects_unknown_or_unrelated_shapes():
    pytest.importorskip("runplz", minversion="5.10.0")
    from magnetar.cloud_pipeline import runner as b

    for gpu, cpus in (("T4", 32), ("L4", 64), ("A100", 96)):
        with pytest.raises(ValueError, match="CPU selection"):
            b.budget(["germline"], gpu, 0, 200, deepvariant_t4_cpus=cpus)


def test_container_memory_sample(tmp_path):
    assert worker.memory_sample(tmp_path) is None
    for name, value in {
        "current": "123", "peak": "500", "max": "512",
        "stat": "anon 91\nfile 32\n", "events": "oom 3\noom_kill 2\n",
    }.items():
        (tmp_path / ("memory." + name)).write_text(value)
    assert worker.memory_sample(tmp_path) == {
        "current": 123, "peak": 500, "limit": 512, "anon": 91, "file": 32, "oom": 3, "oom_kill": 2,
    }
    (tmp_path / "memory.max").write_text("max")
    assert worker.memory_sample(tmp_path) is None


@pytest.mark.parametrize("code", [0, 9])
def test_memory_monitor_preserves_caller_exit(tmp_path, monkeypatch, code):
    import subprocess

    monkeypatch.chdir(tmp_path)
    command = ["bash", "-c", 'test "$0" = --cidfile && test "$1" = "$PWD/caller.cid" || exit 3\nexit ' + str(code)]
    if code:
        with pytest.raises(subprocess.CalledProcessError) as err:
            worker.run_caller(command, tmp_path)
        assert err.value.returncode == code
    else:
        worker.run_caller(command, tmp_path)
    assert (tmp_path / "caller-memory.jsonl").is_file()


@pytest.mark.parametrize("model,n,mem,cpu,streams,threads,limit", [
    ("A100", 4, 340, 48, 1, 10, 276),
    ("H100", 2, 468, 52, 2, 10, 384),
    ("H100", 8, 1872, 208, 2, 8, 1024),
])
def test_native_gpu_profiles(model, n, mem, cpu, streams, threads, limit):
    plan = worker.caller_plan("deepsomatic", n, mem, gpu=model, cpus=cpu)
    cmd = worker.pbrun("deepsomatic", n, host_gib=mem, gpu=model, cpus=cpu)
    assert plan["container_gib"] == limit and plan["partitions"] == 1
    assert plan["producer_threads"] == n * streams * threads <= cpu - 8
    assert cmd[cmd.index("--num-cpu-threads-per-stream") + 1] == str(threads)
    assert cmd[cmd.index("--num-streams-per-gpu") + 1] == str(streams)
    assert "--run-partition" not in cmd
    assert cmd[cmd.index("--ref"):] == worker.pbrun("deepsomatic", 4)[10:]
    with pytest.raises(ValueError):
        worker.caller_plan("deepsomatic", n, mem, gpu=model, cpus=cpu - 1)
    with pytest.raises(ValueError):
        worker.caller_plan("deepsomatic", n, mem - 1, gpu=model, cpus=cpu)


def test_somatic_fingerprint_catches_order_count_and_annotation_drift(tmp_path):
    import gzip

    vcf = tmp_path / "sample.vcf.gz"
    first = b"chr1\t100\t.\tAT\tA\t60\tPASS\t.\tGT:DP\t0/1:17\n"
    second = first.replace(b"100", b"102")

    def write(rows, header=b"#source=caller\n"):
        vcf.write_bytes(gzip.compress(header + b"".join(rows)))
        return worker.somatic_fingerprint(vcf, 2)

    original = write([first, second])
    assert write([first, second], b"#source=other\n") == original
    assert write([second, first]) != original
    assert write([first, second.replace(b":17", b":18")]) != original
    for rows in ([first], [first, second, first], [first, second.replace(b"PASS", b"LowQual")]):
        with pytest.raises(ValueError):
            write(rows)
