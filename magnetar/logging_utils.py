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

"""Generous structured pipeline logging and artifact inventory for ``magnetar``.

Writes two clean, inspectable telemetry streams per run:
- ``_logs/events.jsonl``: machine-readable UTC-timestamped event log (stage start/end,
  exact argv, input streaming mode, exit code, walltime, peak RSS, QC verdicts).
- ``_logs/magnetar.log`` + ``_logs/<stage>.log``: detailed human-readable logs.
- ``artifact_manifest.json``: inventory of every produced output artifact with size
  and SHA-256 checksum prefix so downstream consumers can audit provenance cleanly.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ARTIFACT_MANIFEST_SCHEMA = "magnetar.artifact_manifest.v1"


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _human_bytes(num_bytes: int) -> str:
    val = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{num_bytes} B"


def _sha256_prefix(path: Path, *, max_bytes: int = 16 * 1024 * 1024) -> str:
    """Hash up to ``max_bytes`` (full file for VCF/TSV/JSON; fast prefix for multi-GB BAMs)."""
    h = hashlib.sha256()
    remaining = max_bytes
    with open(path, "rb") as fh:
        while remaining > 0:
            chunk = fh.read(min(65536, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()[:16]


def _classify_artifact(rel_path: str) -> str:
    low = rel_path.lower()
    if low.endswith((".vcf", ".vcf.gz")):
        if any(tok in low for tok in ("sv", "manta", "delly", "severus", "minisv", "savana", "sniffles")):
            return "somatic_sv_vcf"
        if "germline" in low:
            return "germline_vcf"
        return "somatic_snv_vcf"
    if low.endswith((".bam", ".cram")):
        return "alignment"
    if "sleuth_report" in low:
        return "sleuth_qc_report"
    if "purity_evidence" in low or "purity-evidence" in low or "purple.purity" in low:
        return "purity_evidence"
    if "gene_expression" in low or low.endswith((".quant", "abundance.tsv", "quant.sf")):
        return "expression"
    if "fusion" in low:
        return "fusions"
    if any(tok in low for tok in ("lilac", "t1k", "mhc", "hla")):
        return "mhc_hla"
    if low.endswith((".log", ".jsonl")):
        return "log"
    return "artifact"


@dataclass(frozen=True)
class ArtifactRecord:
    """Provenance record for one output file produced by a Magnetar run."""

    rel_path: str
    category: str
    size_bytes: int
    size_human: str
    sha256_prefix: str
    is_partial_hash: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def inventory_artifacts(
    out_dir: str | Path,
    *,
    write_manifest: bool = True,
    sample: str = "patient",
) -> list[ArtifactRecord]:
    """Scan ``out_dir`` and return deterministic size + checksum records for all artifacts."""
    root = Path(out_dir).expanduser().resolve()
    records: list[ArtifactRecord] = []
    skip_dirs = {"_work", "_staging", "__pycache__"}
    hash_limit = 16 * 1024 * 1024

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in skip_dirs for part in rel.parts):
            continue
        if path.name == "artifact_manifest.json":
            continue
        size = path.stat().st_size
        rel_s = rel.as_posix()
        records.append(
            ArtifactRecord(
                rel_path=rel_s,
                category=_classify_artifact(rel_s),
                size_bytes=size,
                size_human=_human_bytes(size),
                sha256_prefix=_sha256_prefix(path, max_bytes=hash_limit),
                is_partial_hash=size > hash_limit,
            )
        )

    if write_manifest:
        payload = {
            "schema": ARTIFACT_MANIFEST_SCHEMA,
            "sample": sample,
            "generated_at": utc_now_iso(),
            "total_artifacts": len(records),
            "total_bytes": sum(r.size_bytes for r in records),
            "total_human": _human_bytes(sum(r.size_bytes for r in records)),
            "artifacts": [r.to_dict() for r in records],
        }
        (root / "artifact_manifest.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return records


class RunAuditLogger:
    """Append-only structured JSONL + human-readable logger for Magnetar pipeline runs."""

    def __init__(self, out_dir: str | Path, *, sample: str = "patient") -> None:
        self.out_dir = Path(out_dir).expanduser().resolve()
        self.sample = sample
        self.log_dir = self.out_dir / "_logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.log_dir / "events.jsonl"
        self.main_log_path = self.log_dir / "magnetar.log"

    def emit(
        self,
        event: str,
        message: str,
        *,
        stage: str | None = None,
        level: str = "INFO",
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one structured event to ``_logs/events.jsonl`` and human logs."""
        ts = utc_now_iso()
        record: dict[str, Any] = {
            "timestamp": ts,
            "level": level.upper(),
            "sample": self.sample,
            "stage": stage,
            "event": event,
            "message": message,
        }
        if details:
            record["details"] = details
        with open(self.events_path, "a", encoding="utf-8") as efh:
            efh.write(json.dumps(record, sort_keys=True) + "\n")

        stage_tag = f"[{stage}] " if stage else ""
        human_line = f"{ts} {level.upper():<5s} {stage_tag}{message}\n"
        with open(self.main_log_path, "a", encoding="utf-8") as mfh:
            mfh.write(human_line)
        if stage:
            safe_stage = "".join(c if c.isalnum() or c in ("-", "_", ".") else "_" for c in stage)
            with open(self.log_dir / f"{safe_stage}.log", "a", encoding="utf-8") as sfh:
                sfh.write(human_line)
                if details:
                    sfh.write(f"  details: {json.dumps(details, sort_keys=True)}\n")
        return record
