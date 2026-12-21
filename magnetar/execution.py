"""Resource and read-access policies shared by generated drivers and inspection."""

from __future__ import annotations

from .registry import STAGE_ONLY_TARGETS, TOOL_TARGETS, TOOLS
from .streaming import STREAMABLE_TOOLS, TEE_STREAMABLE_TOOLS

# Only the indicated read input can stream. References, resources, indexes and
# other modes (e.g. genome projection on a collated BAM) stay materialized.
READ_ACCESS = {
    "sequential_reads": STREAMABLE_TOOLS,
    "tee_first_pass": TEE_STREAMABLE_TOOLS,
    "indexed_alignment": frozenset(
        {
            "amber",
            "bcftools-germline",
            "cellsnp-lite",
            "clairs",
            "cobalt",
            "deepvariant",
            "deepsomatic",
            "delly",
            "facets",
            "hiphase",
            "lilac",
            "lohhla",
            "longcallr",
            "longphase",
            "manta",
            "mhc-baf",
            "modkit",
            "mutect2",
            "nanomonsv",
            "purple",
            "savana",
            "sequenza",
            "severus",
            "sniffles2",
            "strelka2",
            "trgt",
        }
    ),
    "complete_files": frozenset(
        {
            "arcashla",
            "arriba",
            "assemble",
            "cellranger-vdj",
            "cramino",
            "hifiasm",
            "isoseq",
            "minisv",
            "parabricks",
            "pbfusion",
            "pyclone_vi",
            "samtools",
            "simpleaf",
            "skera",
            "star-fusion",
            "starsolo",
            "t1k",
            "t1k-dna",
            "t1k-rna",
            "tcrsift",
            "trufflepig",
            "trust4",
            "hifiasm+minisv",
            "minimap2+oarfish",
            "isoseq+oarfish+longcallr",
            "magnetar-consensus",
            "magnetar-preflight",
            "magnetar-publish",
            "magnetar-sleuth+pirlygenes",
            "vaxrank+isovar+topiary",
        }
    ),
}
ACCESS_BY_TOOL = {name: mode for mode, names in READ_ACCESS.items() for name in names}


def tool_policy(tool):
    """Use conservative defaults for DSL applications outside the registry."""
    target = TOOL_TARGETS.get(tool) or STAGE_ONLY_TARGETS.get(tool)
    accelerator = "gpu_optional" if tool in {"deepvariant", "vaxrank+isovar+topiary"} else "cpu"
    if tool in TOOLS:
        accelerator = TOOLS[tool].runtime_profile
    if tool not in ACCESS_BY_TOOL:
        accelerator = "custom"
    return {
        "tool": tool,
        "target_version": target.target_version if target else None,
        "profile": accelerator,
        "read_access": ACCESS_BY_TOOL.get(tool, "complete_files"),
    }


def stage_policy(stage):
    """Report actual bindings separately from tool capabilities."""
    res = stage.resources
    command = stage.shell or " ".join(stage.command_template)
    policy = tool_policy(stage.tool)
    target = TOOL_TARGETS.get(stage.tool) or STAGE_ONLY_TARGETS.get(stage.tool)
    if not target or target.container_image != stage.container_image:
        policy.update(profile="custom", read_access="complete_files")
    warnings = []
    if res.uses_gpu and policy["profile"] == "cpu":
        warnings.append("GPU requested for a CPU profile")
    if not res.uses_gpu and policy["profile"] == "gpu":
        warnings.append("GPU profile without a GPU request")
    if stage.tool == "oarfish" and ("--genome-alignments" in command or "reads" in stage.inputs):
        policy["read_access"] = "complete_files"
    if res.uses_gpu and res.min_gpus > 1 and "{gpus}" not in command:
        warnings.append("Verify that the command uses all allocated GPUs")
    return {
        **policy,
        "stage_id": stage.stage_id,
        "target_version": stage.target_version,
        "resources": res.to_dict(),
        "requested_gpus": res.min_gpus if res.uses_gpu else 0,
        "cpu_binding": "command"
        if any(k in command for k in ("{cpus}", "{map_threads}", "{extra_threads}"))
        else "environment",
        "scatter_tasks": len(stage.scatter_items) or 1,
        "handoff": "verified_files",
        "warnings": warnings,
    }


def thread_budget(resources, available, command):
    """Divide alignment threads between simultaneous tools. Indexing runs afterwards."""
    cpus = max(1, min(resources["min_cpu"], available))
    gpus = resources["min_gpus"] if (resources.get("gpu") or resources.get("min_gpu_memory_gb")) else 0
    # Main processes for sort and any upstream reset/cat/fastq/collate commands.
    upstream = sum(command.count("samtools " + name + " ") for name in ("reset", "cat", "fastq", "collate"))
    remaining = max(1, cpus - upstream - 1)
    sort_extra = min(6, remaining // 4)
    return {
        "cpus": str(cpus),
        "gpus": str(gpus),
        "mem_gb": str(resources["min_memory_gb"]),
        "map_threads": str(remaining - sort_extra),
        "sort_extra": str(sort_extra),
        "extra_threads": str(cpus - 1),
    }


def native_environment(parent, budget):
    """Never raise an existing site limit or change GPU visibility."""
    env = dict(parent)
    env.update(MAGNETAR_CPUS=budget["cpus"], MAGNETAR_GPUS=budget["gpus"], MAGNETAR_MEMORY_GB=budget["mem_gb"])
    for name in (
        "OMP_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        limit = int(budget["cpus"]) if name in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS") else 1
        current = env.get(name)
        if not current or (current.isdecimal() and (int(current) == 0 or int(current) > limit)):
            env[name] = str(limit)
    env.setdefault("OMP_MAX_ACTIVE_LEVELS", "1")
    return env
