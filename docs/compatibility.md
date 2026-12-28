# Tool Versions, Compatibility Matrix & COLO829 Profiles

**Magnetar has no general supported-version range for external executables.**
It builds commands for specific tools, and a passing `magnetar doctor`
check only verifies the local checks it ran; it does not certify upstream
container behavior.

## Canonical Version Matrix

This table separates package install floors, CI pins, active COLO829 worker
pins, and historical benchmark baselines. Authoritative sources live in
[`pyproject.toml`](../pyproject.toml), [`.github/workflows/checks.yml`](../.github/workflows/checks.yml),
[`examples/colo829/benchmark.py`](../examples/colo829/benchmark.py),
[`examples/colo829/worker.py`](../examples/colo829/worker.py),
[`examples/colo829/evidence.py`](../examples/colo829/evidence.py), and
[`examples/colo829/prebake.sh`](../examples/colo829/prebake.sh).

| Scope | Source of truth | Python | `runplz` | `vaxrank` / OpenVax stack | Parabricks / GPU callers | Notes |
|---|---|---|---|---|---|---|
| **Install floors** | `pyproject.toml` | `>=3.11` | `>=5.25.19` (`[runplz]`) | `>=3.161.13` (`[vaxrank]`) | Registry defaults (`docs/stages.md`) | Core `magnetar` has zero mandatory third-party deps (stdlib-only) |
| **GitHub Actions CI** | `.github/workflows/checks.yml` | `3.11`, `3.12`, `3.13`, `3.14` | `==5.25.19` | Optional (stdlib + contract tests) | Mocked/offline in CI | Also pins `google-crc32c==1.9.1`; runs `ruff`, `ty`, and `pytest` |
| **COLO829 worker & prebaked image (`auto` / `ultra` / `fast`)** | `examples/colo829/benchmark.py`, `worker.py`, `evidence.py` (`LATEST_PINS`), `prebake.sh` | `3.12` (worker venv) | `==5.25.19` | `vaxrank==3.161.13`, `isovar==2.35.0`, `topiary==6.48.3`, `varcode==15.21.10`, `pyensembl==2.48.6`, `mhcflurry==2.5.45`, `mhctools==4.52.14`, `orfdata==0.85.1`, `parakeet==1.55.15`, `serializable==2.1.0`, `datacache==2.1.0`, `mhcgnomes==3.107.2`, `gtfparse==3.4.8`, `oncoref==1.67.38`, `hitlist==2.219.0`, `pirlygenes==6.5.3` | `nvcr.io/nvidia/clara/clara-parabricks:4.8.0-1` (`sha256:44206e2b...3c`) | Single `rank_unified` primary run + native LOH replay on 1 GPU |
| **COLO829 `legacy` parity profile** | `examples/colo829/evidence.py` (`PINS`) | `3.12` | `==5.25.19` | `vaxrank==3.134.0`, `isovar==2.8.1`, `topiary==6.18.0`, `varcode==14.11.0`, `pyensembl==2.47.0`, `mhcflurry==2.5.45`, `mhctools==4.31.0`, `orfdata==0.70.0` | `clara-parabricks:4.8.0-1` (workers) | Split CPU `evidence` extraction + dual GPU `rank_all5` / `rank_loh` |
| **Historical Dec 18, 2026 `v7` baseline** | `docs/benchmarks.md` | `3.12` | Custom 3-VM scripts | `vaxrank 3.134.0`, `isovar 2.8.1`, `topiary 6.18.0`, `mhcflurry 2.5.44` | `clara-parabricks:4.6.0-1` | Severus `1.7`; GENCODE v44; completed in `6h 19m 29s` |
| **Historical Dec 19–20, 2026 T4 / two-H100 reruns** | `docs/colo829-rerun.md`, `docs/colo829-h100.md` | `3.12` | `5.7.0` driver / `5.6.0` workers | `vaxrank 3.134.0`, `isovar 2.8.1`, `topiary 6.18.0` | `clara-parabricks:4.6.0-1` | Completed in `4h 37m 58s` (T4) and `4h 07m 57s` (two-H100) |
| **Historical Dec 23, 2026 `r13` 4-shard `ultra` trace** | `docs/benchmarks.md` (`r13`) | `3.12` | `5.21.2` | `vaxrank 3.140.1` | `clara-parabricks:4.8.0-1` | **Failed at `136m 04s`** (no verified endpoint); predates `#121` shard balancing and `v0.2.17`–`v0.2.25` fixes |

## COLO829 Profile DAGs (`legacy` vs `fast` vs `ultra`)

| Profile | Default entry point | Alignment & Calling DAG | Ranking Stage & Pins | Ranking Scope & Output Differences |
|---|---|---|---|---|
| **`legacy`** | Explicit `--pipeline-profile legacy` | Whole-genome `normal`, `tumor`, `rna` -> `germline` (DeepVariant) + `somatic` (single-process DeepSomatic) + `phase` (HiPhase + Severus, optional early HiPhase checkpoint) | Split CPU `evidence` -> concurrent dual-GPU `rank_all5` and `rank_loh` (`PINS`: `vaxrank 3.134.0`) | Coding small-variant baseline (`coding.vcf.gz` + `germline-context.vcf`); separate `all-five/` and `unc-loh/` GPU passes |
| **`fast`** | Explicit `--pipeline-profile fast` | Whole-genome `normal`, `tumor`, `rna` -> `germline` + N disjoint `somatic_shard_*` -> `somatic_gather` + `phase` | Single `rank_unified` worker (`min_gpus=1`, `LATEST_PINS`: `vaxrank 3.161.13`): primary `all-five` pass + native `unc-loh` replay | Includes coding small variants, sanitized somatic SVs, and reconciled translated RNA fusions by default (`vaxrank_input_manifest.json` + `ranking-contract.json`) |
| **`auto` / `ultra`** | Default in `examples.colo829.benchmark` & `examples.colo829.launch_remote` (`--pipeline-profile auto`) | Whole-chromosome balanced sharded `normal` & `tumor` (BAM or CRAM v3.1) + `rna` -> N fused `call_phase_shard_*` (DeepVariant + auto-overlapped HiPhase/DeepSomatic on `>=24` vCPU + Severus + CN bins + `±10 kb` cross-shard translocation sidecars) -> `rank_unified` | Single `rank_unified` worker gathers germline/somatic/phased/SV shards, automatically recovers cross-shard BNDs, optionally builds antigen-locus RNA subset (`--rna-antigen-subset` pending live parity verification), then runs `vaxrank 3.161.13` primary + LOH replay + Sleuth (with paired DNA/RNA donor fingerprinting) + audit | Emits merged `germline.vcf.gz`, `somatic.vcf.gz`, `phased.vcf.gz`, `sv.vcf.gz`, `translocation-recovery.yaml`, `fusions/reconciled_fusions.{json,translated.tsv}`, `vaxrank_input_manifest.json`, `ranking-contract.json`, `all-five/tumor_board_report.yaml`, `unc-loh/tumor_board_report.yaml`, `audit.yaml`, `sample_report.{yaml,html}`, `metrics.yaml`, `step-timings.jsonl`; keeps transient RNA subset BAM in scratch unless `--retain-rna-subset` is set |

## Inspect a Plan

```sh
magnetar tools --versions
magnetar tools --workflow ./out/workflow_spec.json
magnetar tools --workflow ./out/workflow_spec.json --json
```

The first command reads [workflow defaults](../magnetar/registry.py).
The [image table](stages.md#image-defaults) also covers images specific to
typed stages such as DeepVariant. Both views accept `--json`. The workflow
view reads the spec written by `magnetar workflow build` and shows stage IDs,
images, command templates, parameters, and scatter items before placeholder
expansion. Treat the report as sensitive because arguments can include
identifiers, paths, and credentials.

A target version describes the release the wrapper expects. It is available
for recognized tool and image pairs or an explicit site contract. A base
image, an unrecognized override, or a previously supported image can show
`unknown` (`null` in JSON). The report does not inspect images or contact workers.
Newly generated drivers include the tool, image, and target version in stage
receipts alongside the logical command. The separate `magnetar run` preset
runner builds commands independently and can install packages without exact pins.

## Check a Worker Before It Runs

A trusted site profile can require a version and the specific options
used by a command:

```yaml
tool_checks:
  minimap2:
    version: "2.31"
    version_argv: [minimap2, --version]
    help_argv: [minimap2, --help]
    required_options: [--eqx]
```

Set `image` under the same key to override the container, preferably
using a tested digest. Review profiles like source code. A worker probes
the binary before cache lookup and fails on a missing option, version
mismatch, timeout, or nonzero exit. Receipts distinguish `target_version`
from `verified_version`. Changing an image alone cannot adapt a command
to a different CLI.

## What Can I Verify Today?

| Question | Where to look |
| --- | --- |
| Which Python packages can I install? | [`pyproject.toml`](../pyproject.toml) requires Python `>=3.11`. Optional `runplz` and `vaxrank` extras require `>=5.25.19` and `>=3.161.13` respectively. |
| Which binaries are available? | [`magnetar doctor`](../magnetar/doctor.py) checks local paths, optional imports, and selected features such as `samtools` libdeflate support. |
| Which image does a stage name? | The generated [image table](stages.md#image-defaults) compares typed stage metadata with the workflow registry. Tags can move; pin digests for reproducible runs. |
| Which command will run? | Inspect the compiled [`StageSpec`](../magnetar/workflow.py) image and command or shell script (`magnetar tools --workflow ...`), or run `magnetar run --dry-run` for the preset runner. |

## What CI Catches

[CI](../.github/workflows/checks.yml) runs `ruff`, `ty`, and `pytest` on
Python 3.11–3.14 with `runplz==5.25.19` and `google-crc32c==1.9.1`. It checks
the generated stage reference against the code, compares representative CPU
and GPU plans against [`tests/workflow_commands.txt`](../tests/workflow_commands.txt),
executes non-spending README/PacBio planning commands, and validates metadata
and documentation version sync (`tests/test_docs_and_version_sync.py`).

To regenerate the checked-in reference snapshots after an intentional change:

```sh
python -c 'from magnetar.stages import render_stages_reference_markdown as render; print(render(), end="")' > docs/stages.md
python -c 'import runpy; print(runpy.run_path("tests/test_workflow_ir.py")["_command_snapshot"](), end="")' > tests/workflow_commands.txt
```
