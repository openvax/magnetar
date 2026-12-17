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

"""Zero-dependency bridge from 10x V(D)J + GEX TIL/T-cell outputs to ``pirl-unc/tcrsift``."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_TCRSIFT_CONTEXTS: tuple[str, ...] = (
    "solid-tumor",
    "blood",
    "mpe",
    "marrow",
    "stimulated",
)

_CONTEXT_ALIASES: dict[str, str] = {
    "solid-tumor": "solid-tumor",
    "solid_tumor": "solid-tumor",
    "til": "solid-tumor",
    "tumor": "solid-tumor",
    "blood": "blood",
    "pbmc": "blood",
    "mpe": "mpe",
    "marrow": "marrow",
    "bone_marrow": "marrow",
    "stimulated": "stimulated",
    "culture": "stimulated",
}


def normalize_tcrsift_context(raw: str | None) -> str:
    """Normalize a ``tcrsift`` biological context label."""
    if raw is None or not str(raw).strip():
        return "solid-tumor"
    key = str(raw).strip().lower().replace(" ", "_")
    if key in _CONTEXT_ALIASES:
        return _CONTEXT_ALIASES[key]
    raise ValueError(
        f"Unknown tcrsift context {raw!r}; choose from: {', '.join(VALID_TCRSIFT_CONTEXTS)}"
    )


@dataclass(frozen=True)
class TcrSiftSampleEntry:
    """One 10x V(D)J (+ optional paired GEX) sample row for ``tcrsift`` ``samples.yaml``."""

    sample: str
    vdj_dir: str
    gex_dir: str | None = None
    source: str | None = None
    antigen_type: str | None = None
    condition: str | None = None

    def __post_init__(self) -> None:
        if not str(self.sample or "").strip():
            raise ValueError("TcrSiftSampleEntry.sample must be non-empty")
        if not str(self.vdj_dir or "").strip():
            raise ValueError(f"TcrSiftSampleEntry {self.sample!r} requires a non-empty vdj_dir")

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


def render_tcrsift_samples_yaml(entries: Sequence[TcrSiftSampleEntry]) -> str:
    """Render a deterministic ``samples.yaml`` matching ``pirl-unc/tcrsift`` schema (pure stdlib)."""
    if not entries:
        raise ValueError("At least one TcrSiftSampleEntry is required to build a tcrsift sample sheet.")
    lines = ["samples:"]
    for entry in entries:
        lines.append(f"  - sample: {json.dumps(entry.sample)}")
        lines.append(f"    vdj_dir: {json.dumps(entry.vdj_dir)}")
        if entry.gex_dir:
            lines.append(f"    gex_dir: {json.dumps(entry.gex_dir)}")
        if entry.source:
            lines.append(f"    source: {json.dumps(entry.source)}")
        if entry.antigen_type:
            lines.append(f"    antigen_type: {json.dumps(entry.antigen_type)}")
        if entry.condition:
            lines.append(f"    condition: {json.dumps(entry.condition)}")
    return "\n".join(lines) + "\n"


def write_tcrsift_sample_sheet(
    entries: Sequence[TcrSiftSampleEntry],
    path: str | Path,
) -> Path:
    """Write a ``tcrsift`` ``samples.yaml`` file and return its resolved path."""
    out = Path(path).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_tcrsift_samples_yaml(entries), encoding="utf-8")
    return out


def build_tcrsift_command(
    sample_sheet: str | Path,
    output_dir: str | Path,
    *,
    context: str = "solid-tumor",
    species: str = "human",
    assemble: bool = True,
    tcrsift_bin: str | None = None,
    extra_args: Sequence[str] = (),
) -> tuple[str, ...]:
    """Build the ``tcrsift`` CLI invocation for ex vivo TIL prioritization or stimulated cultures.

    - Ex vivo TIL / blood / MPE / marrow:
      ``tcrsift prioritize <samples.yaml> -o <output_dir> --context <context> --species <species> [--assemble]``
    - Antigen-stimulated culture:
      ``tcrsift run --sample-sheet <samples.yaml> --output-dir <output_dir>``
    """
    ctx = normalize_tcrsift_context(context)
    exe = tcrsift_bin or shutil.which("tcrsift") or "tcrsift"
    sheet_s = str(sample_sheet)
    out_s = str(output_dir)
    if ctx == "stimulated":
        cmd = [exe, "run", "--sample-sheet", sheet_s, "--output-dir", out_s]
    else:
        sp = "mouse" if str(species or "human").strip().lower() in ("mouse", "mus_musculus", "mm10", "mm39") else "human"
        cmd = [exe, "prioritize", sheet_s, "-o", out_s, "--context", ctx, "--species", sp]
        if assemble:
            cmd.append("--assemble")
    cmd.extend(str(a) for a in extra_args if str(a).strip())
    return tuple(cmd)
