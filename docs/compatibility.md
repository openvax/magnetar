# Tool versions and compatibility

**Magnetar has no general supported-version range for external executables.**
It builds commands for specific tools, but it does not select a different
set of flags for each installed release. A successful `magnetar doctor`
check means the environment passed the checks it ran. It does not certify
that a particular command will run.

## Inspect a plan

```sh
magnetar tools --versions
magnetar tools --workflow ./out/workflow_spec.json
magnetar tools --workflow ./out/workflow_spec.json --json
```

The first command reads [workflow defaults](../magnetar/registry.py).
The [image table](stages.md#image-defaults) also covers images specific to
typed stages such as DeepVariant. Both views accept `--json`. The workflow
view reads the spec written by
`magnetar workflow build` and shows stage IDs, images, command templates,
parameters and scatter items before placeholder expansion. Treat the report
as sensitive because arguments can include identifiers, paths and credentials.

A target version describes the release the wrapper expects. It is available
for recognized tool and image pairs or an explicit site contract. A base
image, an unrecognized override or a previously supported image can show
`unknown` (`null` in JSON). The report does not inspect images or contact workers.
Newly generated drivers include the tool, image and target version in stage
receipts alongside the logical command. Existing receipts are unchanged.
The separate `magnetar run` preset runner can install other versions.

## Check a worker before it runs

A trusted site profile can require a version and the specific options
used by a command. For example, if a site has validated this binary,
include the following section in the profile.

```yaml
tool_checks:
  minimap2:
    version: "2.31"
    version_argv: [minimap2, --version]
    help_argv: [minimap2, --help]
    required_options: [--eqx]
```

Set `image` under the same key to override the container, preferably
using a tested digest. The profile contains executable argument lists.
Review it like source code. A worker probes the binary before cache
lookup and fails on a missing option, version mismatch, timeout or
nonzero exit. The contract is part of the cache key. Receipts distinguish
`target_version` from `verified_version`. Unconfigured tools remain
unverified. A successful probe does not establish output compatibility
or cover other binaries in a shell pipeline. Use a small real fixture for
that. Changing an image alone cannot adapt a command to a different CLI.

## What can I verify today?

| Question | Where to look |
| --- | --- |
| Which Python packages can I install? | [Package metadata](../pyproject.toml) requires Python 3.11 or later. The optional `runplz` and `vaxrank` extras require at least 5.0.0 and 3.131.0 respectively. These are installation constraints. |
| Which binaries are available? | [`magnetar doctor`](../magnetar/doctor.py) checks local paths, optional imports and selected features such as samtools libdeflate support. Remote provisioning can be assumed at this step. |
| Which image does a stage name? | The generated [image table](stages.md#image-defaults) compares typed stage metadata with the workflow registry. A base OS tag says nothing about the installed tool version. Tags can also move. |
| Which command will run? | For a compiled workflow, inspect the [`StageSpec`](../magnetar/workflow.py) image and command or shell script, including [DSL overrides](dsl.md). The [preset runner](../magnetar/runner.py) builds commands separately and can install packages without exact pins. |

For example, the Google DeepSomatic entry point and NVIDIA's Parabricks
subcommand have different interfaces. Magnetar already handles this distinction
in the preset runner. Selecting an implementation and selecting a version
of that implementation are separate decisions.

## What did COLO829 v7 exercise?

The [benchmark](benchmarks.md) used dedicated worker scripts. It provides
evidence for those runs only. For example, the workers used Parabricks
`4.6.0-1` for DeepSomatic, while the [workflow registry at the time](https://github.com/openvax/magnetar/blob/159f9df5b54b22abd98315a36b759686dce6ccb6/magnetar/registry.py)
listed Google's `1.9.0` and the [typed stage](https://github.com/openvax/magnetar/blob/159f9df5b54b22abd98315a36b759686dce6ccb6/magnetar/stages.py)
listed Google's `1.8.0-gpu`. The run also used Severus 1.7 while the registry
listed 1.1. None of these comparisons establishes compatibility across
the intervening releases. The typed DeepSomatic stage now uses the registry
image, so its metadata agrees with compiled workflow defaults.

## Proposed upgrade policy

1. **Keep the stage API small.** Describe the operation, inputs, outputs
   and options Magnetar actually uses. Keep vendor flags and output parsing
   together in one adapter per implementation, shared by the preset runner
   and workflow compiler.
2. **Start with one tested release per implementation.** Record the binary
   version, immutable image digest and test evidence in the registry.
   Add a second option set only when a supported release changes an option,
   default or output format that affects Magnetar. Share everything else.
3. **Check the actual execution environment.** Resolve the version on the
   worker or inside the selected image. Record it alongside the adapter,
   image digest and command in the run receipt and cache key. Warn about
   untested versions, reject missing required capabilities before processing
   data and offer a strict mode that accepts only tested releases.
4. **Review upgrades in CI.** Test command generation and output parsing
   with small fixtures. Smoke-test the candidate image before promoting it.
   Keep the previous adapter only while its release remains supported and
   tested. Announce removals in release notes.

## What CI catches

[CI](../.github/workflows/checks.yml) runs Ruff, ty and pytest on
Python 3.11–3.14. It checks the generated reference against the code and
compares representative CPU and GPU plans against a
[command snapshot](../tests/workflow_commands.txt). Review every changed
image, argument, parameter and scatter value. For an intentional change,
regenerate the files from the repository root and review their diffs.

```sh
python -c 'from magnetar.stages import render_stages_reference_markdown as render; print(render(), end="")' > docs/stages.md
python -c 'import runpy; print(runpy.run_path("tests/test_workflow_ir.py")["_command_snapshot"](), end="")' > tests/workflow_commands.txt
```

A matching snapshot cannot detect a changed upstream default or a tag that
now points to a different image. Set options that affect results explicitly.
For each upgrade, compare the old and new help text, validate required flags
and run a small fixture that checks the outputs and how Magnetar reads them.
The current checks do not execute the candidate images or cover every preset.

Useful precedents include [nf-core module version reporting](https://nf-co.re/docs/specifications/components/modules/general)
and [module tests](https://nf-co.re/docs/nf-core-tools/cli/modules/test),
[Snakemake wrapper revisions](https://snakemake.readthedocs.io/en/v7.12.1/snakefiles/modularization.html)
and [environment locks](https://snakemake-wrappers.readthedocs.io/en/v5.9.0/contributing.html).
[Renovate's digest pinning](https://docs.renovatebot.com/docker/) keeps a
human-readable tag while making changes to the resolved image reviewable.
