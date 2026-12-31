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

"""Environment readiness diagnostics (``magnetar doctor``) for local and cloud pipelines."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from .registry import VALID_BACKENDS, get_preset, get_tool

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


@dataclass(frozen=True)
class CheckItem:
    """One environment readiness probe."""

    name: str
    kind: str
    status: str  # "ok", "auto_fetch", "missing"
    detail: str
    resolved_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
        optional_packages.append(
            CheckItem(
                name=mod_name,
                kind="python_package",
                status="ok" if spec is not None else "missing",
                detail=desc,
                resolved_path=str(spec.origin) if spec and spec.origin else None,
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
