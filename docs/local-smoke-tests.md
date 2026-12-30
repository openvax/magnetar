# Live local validation

Two independent smoke tests exercise the Docker backend. Both use real
subprocesses. The public ranking fixture starts after calling and alignment.
Combining the timings would not measure a whole-genome run.

| Test | Verified locally on December 18, 2026 | Wall time |
|---|---|---:|
| Synthetic paired DNA and RNA | Three workers mapped eight reads each. The consumer fetched six checksum-verified files, used all three indexes and checked names and MM/ML tags on 24 reads. | 7.048 s |
| Selected COLO829 calls and CCLE RNA | Two Docker workers checked and delivered a selected VCF and an indexed RNA BAM. Magnetar finalized on the host using real MHCflurry scoring. The run produced 8 Isovar rows, 5,520 Topiary evidence rows and 6 Vaxrank candidates. | 207.893 s |

The first test used minimap2 2.27-r1193 and samtools 1.21. The second used
Vaxrank 3.138.0, Topiary 6.22.0 and MHCflurry 2.5.43. Both used a development
checkout of runplz. Times include local worker startup and delivery from
the start of submission. They exclude fixture preparation and the initial
image build. The ranking run used two HLA alleles, left ambiguous DNA
sample selection unset on the multi-sample VCF and skipped automatic PDF
generation when WeasyPrint could not load native libraries. It tests
integration only. See the [PacBio benchmark plan](archive/colo829-speed-plan.md)
for the full workload and acceptance criteria.

## Reproduce

Use Docker, a host samtools, the Magnetar development environment and
a compatible host runplz CLI. A bare Python image lacks the
`runplz._bootstrap` entry point. Include a matching runtime in the
image. For example, from a clean runplz checkout build a small image
with a context containing just the package.

```sh
context=$(mktemp -d)
cp -R runplz "$context/"
docker build -t magnetar-smoke:local -f - "$context" <<'DOCKER'
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends minimap2 samtools
COPY runplz /opt/runtime/runplz
ENV PYTHONPATH=/opt/runtime
DOCKER
```

Run from the Magnetar checkout. The first test generates its own inputs.
The second also requires an absolute path to the [public Vaxrank test
fixtures](https://github.com/openvax/vaxrank/tree/main/tests/data/hcc1395_colo829_original),
Vaxrank on PATH, cached GRCh38 annotations and MHCflurry models.

```sh
export MAGNETAR_LIVE_IMAGE=magnetar-smoke:local
export MAGNETAR_COLO829_FIXTURE=/path/to/vaxrank/tests/data/hcc1395_colo829_original
python -m pytest -q -s tests/test_docker_live.py
```

The tests are opt-in. Leave the fixture variable unset to run only the
synthetic test. No test here provisions cloud workers or downloads patient
reads. The local Docker backend must mount the driver directory at
`/workspace` for the shared handoff prefix.
