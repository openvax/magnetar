# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Environment readiness diagnostics (``magnetar doctor``) and stack version inspection."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .registry import TOOL_CONTAINER_IMAGES, VALID_BACKENDS, get_preset, get_tool, tool_target
from .version import __version__

# Required local system executables per curated tool when executing locally
# (tools marked auto_fetched=True can be built/downloaded automatically if build tools exist).
_TOOL_BINARIES: dict[str, tuple[tuple[str, bool], ...]] = {
    "parabricks": (("pbrun", False), ("samtools", False)),
    "minibwa": (("minibwa", True), ("samtools", False)),
    "bwa-mem2": (("bwa-mem2", True), ("samtools", False)),
    "minimap2": (("minimap2", True), ("samtools", False)),
    "chopper": (("chopper", True),),
    "cramino": (("cramino", True),),
    "deepsomatic": (("run_deepsomatic", False), ("tabix", False)),
    "mutect2": (("gatk", True), ("java", False), ("samtools", False)),
    "clairs": (("run_clairs", False), ("bcftools", False), ("tabix", False)),
    "strelka2": (("configureStrelkaSomaticWorkflow.py", True), ("python2", False), ("samtools", False)),
    "bcftools-germline": (("bcftools", False), ("tabix", False)),
    "manta": (("configManta.py", True), ("python2", False), ("samtools", False)),
    "delly": (("delly", True), ("bcftools", False), ("tabix", False)),
    "hifiasm": (("hifiasm", True),),
    "hiphase": (("hiphase", False), ("samtools", False)),
    "longphase": (("longphase", False), ("samtools", False), ("tabix", False)),
    "severus": (("severus", False), ("bcftools", False), ("tabix", False), ("samtools", False)),
    "minisv": (("minimap2", True), ("k8", True), ("bcftools", False), ("tabix", False)),
    "savana": (("savana", False), ("bcftools", False), ("tabix", False), ("samtools", False)),
    "nanomonsv": (("nanomonsv", False), ("minimap2", True), ("bcftools", False), ("tabix", False), ("samtools", False)),
    "sniffles2": (("sniffles", False), ("bcftools", False), ("tabix", False)),
    "modkit": (("modkit", False),),
    "trgt": (("trgt", False),),
    "parakeet_clonality": (),
    "parakeet_profiler": (("samtools", False),),
    "pyclone_vi": (("pyclone-vi", False), ("samtools", False)),
    "purple": (("java", False), ("samtools", False)),
    "lilac": (("java", False), ("samtools", False)),
    "t1k-dna": (("samtools", False), ("git", False), ("make", False)),
    "pbstarphase": (("samtools", False), ("pbstarphase", True)),
    "mhc-baf": (("bcftools", False), ("tabix", False), ("samtools", False)),
    "star": (("STAR", True), ("samtools", False)),
    "arriba": (("arriba", True), ("samtools", False)),
    "t1k-rna": (("git", False), ("make", False)),
    "arcashla": (("git", False), ("bedtools", False), ("samtools", False)),
    "piscem": (("piscem", True), ("piscem-infer", True)),
    "simpleaf": (("simpleaf", False),),
    "starsolo": (("STAR", False), ("samtools", False)),
    "cellsnp-lite": (("cellsnp-lite", False),),
    "skera": (("skera", False),),
    "isoseq": (("lima", False), ("isoseq", False), ("minimap2", True), ("samtools", False)),
    "pbfusion": (("pbfusion", False),),
    "longcallr": (("longcallR", False),),
    "cellranger-vdj": (("cellranger", False),),
    "trust4": (("run-trust4", False),),
    "tcrsift": (("tcrsift", False),),
    "oarfish": (("oarfish", True), ("minimap2", True), ("samtools", False)),
    "kallisto": (("kallisto", True),),
    "salmon": (("salmon", True),),
    "trufflepig": (("trufflepig", False),),
}

_RUST_CARGO_BUILT_TOOLS: dict[str, tuple[str, ...]] = {
    "chopper": ("chopper",),
    "cramino": ("cramino",),
    "piscem": ("piscem", "piscem-infer"),
    "oarfish": ("oarfish",),
}

# System binaries provisioned automatically by the preset runner's default apt/pip worker image.
_PRESET_IMAGE_PROVISIONED_BINARIES: frozenset[str] = frozenset({
    "samtools",
    "bcftools",
    "tabix",
    "java",
    "git",
    "make",
    "python2",
    "bedtools",
    "cargo",
    "severus",
    "savana",
    "nanomonsv",
    "sniffles",
    "trufflepig",
    "tcrsift",
})


def default_tool_binaries() -> dict[str, tuple[str, ...]]:
    """Return the shared tool -> executable name map used by doctor, runner, and compiled workflows."""
    return {
        tool: tuple(bin_name for bin_name, _ in specs)
        for tool, specs in _TOOL_BINARIES.items()
    }


def unbundled_remote_tools(tools: Sequence[str], *, use_gpu: bool = False) -> tuple[str, ...]:
    """Derive tools requiring a custom ``--worker-image`` directly from ``_TOOL_BINARIES`` (#210).

    Parameters
    ----------
    tools
        Planned tool names for a preset worker run.
    use_gpu
        Whether GPU execution is enabled (Parabricks supplies DeepSomatic when GPU is active).

    Returns
    -------
    tuple of str
        Sorted tool names that require strict binaries not installed by the default apt/pip image.
    """
    missing: list[str] = []
    for tool in dict.fromkeys(tools):
        specs = _TOOL_BINARIES.get(tool, ())
        strict_bins = [name for name, auto_fetched in specs if not auto_fetched]
        if tool == "deepsomatic" and use_gpu:
            strict_bins = ["pbrun" if b == "run_deepsomatic" else b for b in strict_bins]
        if any(b not in _PRESET_IMAGE_PROVISIONED_BINARIES for b in strict_bins):
            missing.append(tool)
    return tuple(sorted(missing))


def worker_binaries(tools: Sequence[str], *, use_gpu: bool = False) -> dict[str, list[str]]:
    """List commands that a preset worker must supply before it transfers inputs.

    Parameters
    ----------
    tools
        Planned stage names.
    use_gpu
        Whether Parabricks can supply DeepSomatic.

    Returns
    -------
    dict
        Requirements per tool. Alternatives are separated by a vertical bar.
    """
    required = {}
    for tool in tools:
        commands = [name for name, fetched in _TOOL_BINARIES.get(tool, ()) if not fetched]
        if tool == "deepsomatic" and use_gpu and "run_deepsomatic" in commands:
            commands[commands.index("run_deepsomatic")] = "pbrun|run_deepsomatic"
        if tool == "longcallr":
            commands = ["longcallR|longcallr"]
        for rust_bin in _RUST_CARGO_BUILT_TOOLS.get(tool, ()):
            commands.append(f"{rust_bin}|cargo")
        if commands:
            required[tool] = list(dict.fromkeys(commands))
    return required


_OPTIONAL_PYTHON_PACKAGES: tuple[tuple[str, str], ...] = (
    ("runplz", "Remote execution on colab, brev, gcp, aws, modal, ssh"),
    ("parakeet", "GPU/multicore JIT compiler for fast clonal deconvolution (parakeet_clonality)"),
    ("flyby", "Unified Parakeet tumor CN, clonality, SV<->CN, and HLA/immune profiler (pirl-unc/flyby)"),
    ("vaxrank", "End-to-end vaccine design & MHC status merging"),
    ("pirlygenes", "Curated cancer lineage, TME, MHC/APM & driver gene lists for magnetar sleuth"),
    ("trufflepig", "Bulk RNA tumor context, deconvolution & RNA purity evidence export"),
    ("tcrsift", "Single-cell 10x V(D)J + GEX TIL/T-cell clone prioritization & assembly"),
    ("pypdf", "Encrypted & complex clinical vendor PDF intake"),
    ("pysam", "Orthogonal MHC & B2M germline BAF audit (mhc-baf)"),
    ("boto3", "AWS S3 programmatic inspection"),
    ("google.cloud.storage", "Google Cloud Storage programmatic inspection"),
)

_CLOUD_CLIS: tuple[tuple[str, str], ...] = (
    ("runplz", "Remote job launcher for colab/brev/gcp/aws/modal/ssh"),
    ("aws", "AWS S3 input/output transfer (s3://)"),
    ("gcloud", "Google Cloud Storage input/output transfer (gs://)"),
    ("gsutil", "Legacy GCS input/output transfer fallback (gs://)"),
)


_MODULE_TO_DIST: dict[str, str] = {
    "google.cloud.storage": "google-cloud-storage",
    "trufflepig": "pirl-trufflepig",
}

PREBAKED_CONDA_TOOLS: tuple[str, ...] = (
    "oarfish",
    "hiphase",
    "pbfusion",
    "severus",
    "minimap2",
    "samtools",
    "bcftools",
    "htslib",
    "cramino",
    "pysam",
)

UPSTREAM_TOOL_REPOS: dict[str, str] = {
    "spearfish": "COMBINE-lab/spearfish",
    "isobath": "COMBINE-lab/isobath",
    "oarfish": "COMBINE-lab/oarfish",
    "longphase": "twolinin/longphase",
    "hiphase": "PacificBiosciences/HiPhase",
    "pbfusion": "PacificBiosciences/pbfusion",
    "severus": "KolmogorovLab/Severus",
    "minimap2": "lh3/minimap2",
    "samtools": "samtools/samtools",
    "bcftools": "samtools/bcftools",
    "htslib": "samtools/htslib",
    "cramino": "wdecoster/cramino",
    "pysam": "pysam-developers/pysam",
}

STACK_VERSIONS_SCHEMA = "magnetar.stack_versions.v1"

_PRERELEASE_RE = re.compile(r"(?:alpha|beta|rc|dev)", re.IGNORECASE)


@dataclass(frozen=True)
class CheckItem:
    """One environment readiness probe."""

    name: str
    kind: str
    status: str  # "ok", "auto_fetch", "missing"
    detail: str
    resolved_path: str | None = None
    version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PackageVersionRow:
    """Version status for one Python package in Magnetar's cloud-worker or optional stack."""

    name: str
    scope: str  # "magnetar", "worker_base", "ranking", "optional"
    pinned_version: str | None
    installed_version: str | None
    latest_version: str | None = None
    update_available: bool | None = None
    source: str = "pins.py"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WorkerToolVersionRow:
    """Version status for one prebaked cloud-worker bioinformatics binary, container, or database."""

    name: str
    baked_version: str | None
    source: str  # "prebake.sh" or "linux-64.txt"
    upstream_repo: str | None = None
    latest_version: str | None = None
    update_available: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class StackVersionsReport:
    """Complete version inventory across Python pins, prebaked worker tools, and workflow containers."""

    magnetar_version: str
    python_version: str
    checked_updates: bool
    python_packages: tuple[PackageVersionRow, ...]
    worker_tools: tuple[WorkerToolVersionRow, ...]
    workflow_targets: tuple[dict[str, Any], ...]
    update_errors: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": STACK_VERSIONS_SCHEMA,
            "magnetar_version": self.magnetar_version,
            "python_version": self.python_version,
            "checked_updates": self.checked_updates,
            "python_packages": [p.to_dict() for p in self.python_packages],
            "worker_tools": [t.to_dict() for t in self.worker_tools],
            "workflow_targets": list(self.workflow_targets),
            "update_errors": list(self.update_errors),
        }


def installed_package_version(package_name: str) -> str | None:
    """Return the installed distribution version for ``package_name``, or ``None`` if absent.

    Parameters
    ----------
    package_name : str
        Python package or import module name (e.g. ``"flyby"`` or ``"google.cloud.storage"``).

    Returns
    -------
    str or None
        Installed distribution version string, or ``None`` if not installed.
    """
    dist_name = _MODULE_TO_DIST.get(package_name, package_name)
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def compare_version_strings(current: str | None, latest: str | None) -> bool | None:
    """Return True when ``latest`` is strictly newer than ``current``.

    Parameters
    ----------
    current : str or None
        Pinned or baked version string (e.g. ``"4.1.0"`` or ``"0.5.1"``).
    latest : str or None
        Upstream version or release tag (e.g. ``"v0.5.1"`` or ``"4.4.0"``).

    Returns
    -------
    bool or None
        ``True`` if ``latest`` is newer, ``False`` if up to date (or ``latest`` is a
        prerelease while ``current`` is stable), or ``None`` when either value lacks
        comparable numeric components.
    """
    if not current or not latest:
        return None
    cur_norm = str(current).strip().lstrip("vV")
    lat_norm = str(latest).strip().lstrip("vV")
    if not cur_norm or not lat_norm:
        return None
    if _PRERELEASE_RE.search(lat_norm) and not _PRERELEASE_RE.search(cur_norm):
        return False
    cur_parts = tuple(int(tok) for tok in re.findall(r"\d+", cur_norm.split("-", 1)[0]))
    lat_parts = tuple(int(tok) for tok in re.findall(r"\d+", lat_norm.split("-", 1)[0]))
    if not cur_parts or not lat_parts:
        return None
    width = max(len(cur_parts), len(lat_parts))
    cur_padded = cur_parts + (0,) * (width - len(cur_parts))
    lat_padded = lat_parts + (0,) * (width - len(lat_parts))
    return lat_padded > cur_padded


def parse_prebaked_worker_tools(
    prebake_path: str | Path | None = None,
    lockfile_path: str | Path | None = None,
) -> tuple[WorkerToolVersionRow, ...]:
    """Extract prebaked cloud-worker tool versions directly from ``prebake.sh`` and ``linux-64.txt``.

    Parameters
    ----------
    prebake_path : str or Path, optional
        Override path to ``prebake.sh`` (defaults to ``magnetar/cloud_pipeline/prebake.sh``).
    lockfile_path : str or Path, optional
        Override path to ``linux-64.txt`` (defaults to ``magnetar/cloud_pipeline/linux-64.txt``).

    Returns
    -------
    tuple of WorkerToolVersionRow
        Ordered inventory of prebaked containers, static binaries, conda tools, and reference DBs.
    """
    cloud_dir = Path(__file__).resolve().parent / "cloud_pipeline"
    prebake = Path(prebake_path) if prebake_path is not None else cloud_dir / "prebake.sh"
    lockfile = Path(lockfile_path) if lockfile_path is not None else cloud_dir / "linux-64.txt"

    rows: list[WorkerToolVersionRow] = []
    if prebake.is_file():
        prebake_text = prebake.read_text(encoding="utf-8")
        static_patterns: tuple[tuple[str, str], ...] = (
            ("clara-parabricks", r'PARABRICKS_REF="[^":@]+:([^"@]+)'),
            ("spearfish", r'SPEARFISH_VERSION="([^"]+)"'),
            ("isobath", r'ISOBATH_VERSION="([^"]+)"'),
            ("longphase", r'LONGPHASE_VERSION="([^"]+)"'),
            ("imgt-hla", r'IMGTHLA_RELEASE="([^"]+)"'),
        )
        for name, pattern in static_patterns:
            m = re.search(pattern, prebake_text)
            if m:
                rows.append(
                    WorkerToolVersionRow(
                        name=name,
                        baked_version=m.group(1),
                        source="prebake.sh",
                        upstream_repo=UPSTREAM_TOOL_REPOS.get(name),
                    )
                )

    if lockfile.is_file():
        conda_versions: dict[str, str] = {}
        for raw_line in lockfile.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith(("#", "@")):
                continue
            filename = line.split("#", 1)[0].rsplit("/", 1)[-1]
            for ext in (".conda", ".tar.bz2"):
                if filename.endswith(ext):
                    filename = filename[: -len(ext)]
                    break
            parts = filename.rsplit("-", 2)
            if len(parts) == 3:
                pkg_name, pkg_ver, _ = parts
                conda_versions[pkg_name] = pkg_ver
        for name in PREBAKED_CONDA_TOOLS:
            if name in conda_versions:
                rows.append(
                    WorkerToolVersionRow(
                        name=name,
                        baked_version=conda_versions[name],
                        source="linux-64.txt",
                        upstream_repo=UPSTREAM_TOOL_REPOS.get(name),
                    )
                )

    return tuple(rows)


def fetch_pypi_latest_version(package_name: str, *, timeout_seconds: float = 5.0) -> str:
    """Query the PyPI JSON API for the latest published version of ``package_name``.

    Parameters
    ----------
    package_name : str
        PyPI distribution name (e.g. ``"vaxrank"`` or ``"flyby"``).
    timeout_seconds : float, default=5.0
        HTTP request timeout in seconds.

    Returns
    -------
    str
        Latest released version string reported by PyPI.
    """
    url = f"https://pypi.org/pypi/{package_name}/json"
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": f"magnetar/{__version__}"})
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        payload = json.load(resp)
    return str(payload["info"]["version"])


def fetch_github_latest_version(repo: str, *, timeout_seconds: float = 5.0) -> str:
    """Query the GitHub REST API for the latest stable release tag of ``repo``.

    Parameters
    ----------
    repo : str
        GitHub repository in ``owner/name`` format.
    timeout_seconds : float, default=5.0
        HTTP request timeout in seconds.

    Returns
    -------
    str
        Latest stable tag name (without leading ``"v"``).
    """
    headers = {"Accept": "application/vnd.github+json", "User-Agent": f"magnetar/{__version__}"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    release_url = f"https://api.github.com/repos/{repo}/releases/latest"
    req = urllib.request.Request(release_url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
            payload = json.load(resp)
        tag = str(payload.get("tag_name") or "").strip()
        if tag:
            return tag.lstrip("vV")
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            raise

    tags_url = f"https://api.github.com/repos/{repo}/tags?per_page=10"
    req_tags = urllib.request.Request(tags_url, headers=headers)
    with urllib.request.urlopen(req_tags, timeout=timeout_seconds) as resp:
        tags = json.load(resp)
    for item in tags:
        name = str(item.get("name") or "").strip()
        if name and not _PRERELEASE_RE.search(name):
            return name.lstrip("vV")
    raise ValueError(f"No stable release tags found for {repo}")


def collect_stack_versions(
    *,
    check_updates: bool = False,
    timeout_seconds: float = 5.0,
    pypi_fetcher: Callable[[str], str] | None = None,
    github_fetcher: Callable[[str], str] | None = None,
    prebake_path: str | Path | None = None,
    lockfile_path: str | Path | None = None,
) -> StackVersionsReport:
    """Collect Magnetar Python pins, prebaked cloud-worker tools, and workflow container targets.

    Offline and instant by default; set ``check_updates=True`` to query PyPI and
    GitHub Releases concurrently for newer upstream versions.

    Parameters
    ----------
    check_updates : bool, default=False
        When True, query PyPI (for Python packages) and GitHub Releases (for prebaked tools).
    timeout_seconds : float, default=5.0
        Per-request timeout when ``check_updates=True``.
    pypi_fetcher : callable, optional
        Custom ``(package_name) -> version`` fetcher (primarily for offline tests).
    github_fetcher : callable, optional
        Custom ``(owner_repo) -> version`` fetcher (primarily for offline tests).
    prebake_path : str or Path, optional
        Optional override path to ``prebake.sh``.
    lockfile_path : str or Path, optional
        Optional override path to ``linux-64.txt``.

    Returns
    -------
    StackVersionsReport
        Structured version inventory suitable for CLI tables or JSON export.
    """
    from .cloud_pipeline import pins as worker_pins

    py_rows_raw: list[PackageVersionRow] = [
        PackageVersionRow(
            name="magnetar",
            scope="magnetar",
            pinned_version=__version__,
            installed_version=__version__,
            source="version.py",
        )
    ]
    for pkg, ver in worker_pins.WORKER_BASE_PINS.items():
        py_rows_raw.append(
            PackageVersionRow(
                name=pkg,
                scope="worker_base",
                pinned_version=ver,
                installed_version=installed_package_version(pkg),
                source="pins.py",
            )
        )
    for pkg, ver in worker_pins.LATEST_PINS.items():
        py_rows_raw.append(
            PackageVersionRow(
                name=pkg,
                scope="ranking",
                pinned_version=ver,
                installed_version=installed_package_version(pkg),
                source="pins.py",
            )
        )
    for opt_pkg in ("tcrsift", "pirl-trufflepig"):
        py_rows_raw.append(
            PackageVersionRow(
                name=opt_pkg,
                scope="optional",
                pinned_version=None,
                installed_version=installed_package_version(opt_pkg),
                source="optional",
            )
        )

    worker_tools_raw = list(parse_prebaked_worker_tools(prebake_path=prebake_path, lockfile_path=lockfile_path))
    update_errors: list[str] = []

    if check_updates:
        fetch_pypi = pypi_fetcher or (lambda name: fetch_pypi_latest_version(name, timeout_seconds=timeout_seconds))
        fetch_gh = github_fetcher or (lambda repo: fetch_github_latest_version(repo, timeout_seconds=timeout_seconds))

        pypi_latest: dict[str, str | None] = {}
        gh_latest: dict[str, str | None] = {}

        def _query_pypi(name: str) -> tuple[str, str | None, str | None]:
            try:
                return name, fetch_pypi(name), None
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    return name, None, None
                return name, None, f"PyPI lookup failed for {name}: HTTP {exc.code}"
            except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
                return name, None, f"PyPI lookup failed for {name}: {exc}"

        def _query_gh(name: str, repo: str) -> tuple[str, str | None, str | None]:
            try:
                return name, fetch_gh(repo), None
            except (OSError, ValueError, KeyError, urllib.error.URLError) as exc:
                return name, None, f"GitHub lookup failed for {name} ({repo}): {exc}"

        with ThreadPoolExecutor(max_workers=8) as pool:
            py_futs = [pool.submit(_query_pypi, row.name) for row in py_rows_raw if row.name != "magnetar"]
            gh_futs = [
                pool.submit(_query_gh, row.name, row.upstream_repo)
                for row in worker_tools_raw
                if row.upstream_repo
            ]
            for fut in py_futs:
                name, ver, err = fut.result()
                pypi_latest[name] = ver
                if err:
                    update_errors.append(err)
            for fut in gh_futs:
                name, ver, err = fut.result()
                gh_latest[name] = ver
                if err:
                    update_errors.append(err)

        py_rows: list[PackageVersionRow] = []
        for row in py_rows_raw:
            latest = pypi_latest.get(row.name)
            baseline = row.pinned_version or row.installed_version
            py_rows.append(
                PackageVersionRow(
                    name=row.name,
                    scope=row.scope,
                    pinned_version=row.pinned_version,
                    installed_version=row.installed_version,
                    latest_version=latest,
                    update_available=compare_version_strings(baseline, latest),
                    source=row.source,
                )
            )

        worker_tools: list[WorkerToolVersionRow] = []
        for row in worker_tools_raw:
            latest = gh_latest.get(row.name)
            worker_tools.append(
                WorkerToolVersionRow(
                    name=row.name,
                    baked_version=row.baked_version,
                    source=row.source,
                    upstream_repo=row.upstream_repo,
                    latest_version=latest,
                    update_available=compare_version_strings(row.baked_version, latest),
                )
            )
    else:
        py_rows = py_rows_raw
        worker_tools = worker_tools_raw

    workflow_targets = tuple(
        {"tool": name, "container_image": image, "target_version": tool_target(name, image).target_version}
        for name, image in sorted(TOOL_CONTAINER_IMAGES.items())
    )
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return StackVersionsReport(
        magnetar_version=__version__,
        python_version=py_ver,
        checked_updates=check_updates,
        python_packages=tuple(py_rows),
        worker_tools=tuple(worker_tools),
        workflow_targets=workflow_targets,
        update_errors=tuple(update_errors),
    )


def format_stack_versions_table(report: StackVersionsReport) -> str:
    """Format a :class:`StackVersionsReport` into aligned terminal sections.

    Parameters
    ----------
    report : StackVersionsReport
        Collected version report from :func:`collect_stack_versions`.

    Returns
    -------
    str
        Human-readable multi-section report text.
    """
    lines: list[str] = []
    lines.append(f"Cloud-worker Python stack (magnetar {report.magnetar_version}, Python {report.python_version})")
    if report.checked_updates:
        lines.append(f"  {'PACKAGE':<18s} {'PINNED':<12s} {'INSTALLED':<12s} {'LATEST':<12s} STATUS")
    else:
        lines.append(f"  {'PACKAGE':<18s} {'PINNED':<12s} {'INSTALLED':<12s} SCOPE")
    for pkg in report.python_packages:
        pinned = pkg.pinned_version or "-"
        installed = pkg.installed_version or "-"
        if report.checked_updates:
            latest = pkg.latest_version or "-"
            status = "update" if pkg.update_available else ("ok" if pkg.update_available is False else "-")
            lines.append(f"  {pkg.name:<18s} {pinned:<12s} {installed:<12s} {latest:<12s} {status}")
        else:
            lines.append(f"  {pkg.name:<18s} {pinned:<12s} {installed:<12s} {pkg.scope}")

    lines.append("")
    lines.append("Cloud-worker prebaked tools & databases (prebake.sh + linux-64.txt)")
    if report.checked_updates:
        lines.append(f"  {'TOOL':<18s} {'BAKED':<12s} {'SOURCE':<14s} {'LATEST':<12s} STATUS")
    else:
        lines.append(f"  {'TOOL':<18s} {'BAKED':<12s} SOURCE")
    for tool in report.worker_tools:
        baked = tool.baked_version or "-"
        if report.checked_updates:
            latest = tool.latest_version or "-"
            status = "update" if tool.update_available else ("ok" if tool.update_available is False else "-")
            lines.append(f"  {tool.name:<18s} {baked:<12s} {tool.source:<14s} {latest:<12s} {status}")
        else:
            lines.append(f"  {tool.name:<18s} {baked:<12s} {tool.source}")

    lines.append("")
    lines.append("Workflow container targets (installed versions unverified)")
    for row in report.workflow_targets:
        lines.append(f"  {row['tool']:<18s} {row['target_version'] or 'unknown':<14s} {row['container_image']}")

    if report.update_errors:
        lines.append("")
        for err in report.update_errors:
            lines.append(f"Warning: {err}")

    return "\n".join(lines)


@dataclass(frozen=True)
class DoctorReport:
    """Structured output of ``magnetar doctor``."""

    python_version: str
    backend: str
    tools_checked: tuple[str, ...]
    checks: tuple[CheckItem, ...]
    optional_packages: tuple[CheckItem, ...]
    cloud_tools: tuple[CheckItem, ...]
    ready: bool
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "magnetar.doctor_report.v1",
            "python_version": self.python_version,
            "backend": self.backend,
            "tools_checked": list(self.tools_checked),
            "ready": self.ready,
            "checks": [c.to_dict() for c in self.checks],
            "optional_packages": [p.to_dict() for p in self.optional_packages],
            "cloud_tools": [c.to_dict() for c in self.cloud_tools],
            "warnings": list(self.warnings),
        }


def _find_spec_safe(mod_name: str):
    try:
        return importlib.util.find_spec(mod_name)
    except ModuleNotFoundError:
        return None


def _probe_samtools_libdeflate(samtools_path: str) -> tuple[bool | None, str]:
    """Check whether ``samtools`` / ``htslib`` is built with SIMD ``libdeflate`` BGZF."""
    try:
        proc = subprocess.run(
            [samtools_path, "version"],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, "found on PATH"
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    low = out.lower()
    if "libdeflate=yes" in low or "using libdeflate" in low:
        return True, "found on PATH (htslib + libdeflate fast BGZF enabled)"
    if "libdeflate=no" in low:
        return False, "found on PATH (WARNING: htslib built without libdeflate; BGZF sort/write is ~2-3x slower)"
    return None, "found on PATH"


def run_doctor(
    *,
    preset: str = "openvax",
    tools: Sequence[str] | str | None = None,
    backend: str = "local",
) -> DoctorReport:
    """Inspect local/remote execution readiness for ``magnetar``."""
    backend_norm = str(backend or "local").strip().lower()
    if backend_norm not in VALID_BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; choose from: {', '.join(VALID_BACKENDS)}")

    if tools is not None:
        raw_list = (
            [tok.strip() for tok in tools.split(",") if tok.strip()]
            if isinstance(tools, str)
            else [str(tok).strip() for tok in tools if str(tok).strip()]
        )
        tool_names = tuple(dict.fromkeys(get_tool(t).name for t in raw_list))
    else:
        preset_spec = get_preset(preset)
        tool_names = preset_spec.tools or get_preset("openvax").tools

    checks: list[CheckItem] = []
    warnings_list: list[str] = []
    seen_bins: dict[str, bool] = {}

    for tool_name in tool_names:
        for bin_name, auto_fetch in _TOOL_BINARIES.get(tool_name, ()):
            # If any tool requires a binary strictly (auto_fetch=False), keep strict=False
            seen_bins[bin_name] = seen_bins.get(bin_name, True) and auto_fetch

    for bin_name, auto_fetch in sorted(seen_bins.items()):
        found = shutil.which(bin_name)
        if found:
            detail = "found on PATH"
            if bin_name == "samtools":
                has_libdeflate, detail = _probe_samtools_libdeflate(found)
                if has_libdeflate is False:
                    warnings_list.append(
                        "Local `samtools` was built without libdeflate; reinstall samtools/htslib with libdeflate "
                        "(e.g. bioconda samtools>=1.20) for ~2.5-3x faster BGZF compression/decompression."
                    )
            checks.append(CheckItem(name=bin_name, kind="binary", status="ok", detail=detail, resolved_path=found))
        elif backend_norm != "local":
            checks.append(
                CheckItem(
                    name=bin_name,
                    kind="binary",
                    status="auto_fetch",
                    detail=f"provisioned on remote {backend_norm} worker image",
                )
            )
        elif auto_fetch:
            checks.append(
                CheckItem(
                    name=bin_name,
                    kind="binary",
                    status="auto_fetch",
                    detail="not on PATH (pipeline script can download/build on Linux x86_64)",
                )
            )
        else:
            checks.append(
                CheckItem(
                    name=bin_name,
                    kind="binary",
                    status="missing",
                    detail="required on PATH for local execution",
                )
            )

    optional_packages: list[CheckItem] = []
    for mod_name, desc in _OPTIONAL_PYTHON_PACKAGES:
        spec = _find_spec_safe(mod_name)
        pkg_ver = installed_package_version(mod_name) if spec is not None else None
        optional_packages.append(
            CheckItem(
                name=mod_name,
                kind="python_package",
                status="ok" if spec is not None else "missing",
                detail=desc,
                resolved_path=str(spec.origin) if spec and spec.origin else None,
                version=pkg_ver,
            )
        )

    cloud_tools: list[CheckItem] = []
    for cli_name, desc in _CLOUD_CLIS:
        found = shutil.which(cli_name)
        cloud_tools.append(
            CheckItem(
                name=cli_name,
                kind="cloud_cli",
                status="ok" if found else "missing",
                detail=desc,
                resolved_path=found,
            )
        )

    if backend_norm == "local":
        missing_bins = [c.name for c in checks if c.status == "missing"]
        if missing_bins:
            warnings_list.append(
                f"Missing local binaries for {', '.join(tool_names)}: {', '.join(missing_bins)}."
            )
        ready = len(missing_bins) == 0
    else:
        runplz_ok = shutil.which("runplz") is not None or _find_spec_safe("runplz") is not None
        if not runplz_ok:
            warnings_list.append(
                f"Backend {backend_norm!r} requires `runplz` locally to submit jobs (install `runplz` or use --dry-run)."
            )
        ready = runplz_ok

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    return DoctorReport(
        python_version=py_ver,
        backend=backend_norm,
        tools_checked=tool_names,
        checks=tuple(checks),
        optional_packages=tuple(optional_packages),
        cloud_tools=tuple(cloud_tools),
        ready=ready,
        warnings=tuple(warnings_list),
    )
