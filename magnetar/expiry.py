"""Allow explicit cleanup of one fully successful, immutable submission."""

import json
from datetime import datetime
from importlib import import_module
from pathlib import Path

from .handoff import checkpoint_prefix, plan_handoff, temporary_only
from .operations import submission_status
from .workflow import load_workflow_spec


def expire(directory, *, holds=(), confirm=None):
    root = Path(directory)
    spec = load_workflow_spec(root / "workflow_spec.json")
    run = spec.metadata.get("run_id")
    grace = spec.runtime.handoff_grace_seconds
    if not run or grace is None or (confirm is not None and confirm != run):
        raise ValueError("Require a named run, configured grace period and matching confirmation")
    submission = json.loads((root / "submission.json").read_text())
    if submission["state"] != "completed" or submission_status(spec, root)["state"] != "completed":
        raise ValueError("Submission and all consumers must have completed successfully")
    terminal = datetime.fromisoformat(submission["ended_at"])
    if not terminal.tzinfo:
        raise ValueError("Missing time zone on final delivery")
    state = json.loads((root / "handoffs.json").read_text())
    if not submission.get("invocation") or submission["invocation"] != state["invocation"]:
        raise ValueError("Handoff records belong to a different invocation")
    stages = {s.stage_id: s.to_dict() for s in spec.stages}
    plans = plan_handoff(stages, spec.runtime.handoff_root, run)
    if set(holds) - set(plans):
        raise ValueError("Unknown handoff stage in hold list")
    storage = import_module("runplz.storage")
    if not hasattr(storage, "RetentionProfile"):
        raise RuntimeError("Cleanup requires runplz with RetentionProfile support")
    # Validate every entry before any deletion. Never discover work by listing a bucket.
    requests = []
    for publication in state["publications"]:
        key = publication["stage"]
        plan = plans[key]
        receipt = storage.PublicationReceipt.from_dict(publication["receipt"])
        dest = receipt.destination("default")
        prefix = plan["prefix"]
        if "checkpoint_for" in publication:
            # Only the separate ephemeral copy of this consumer's entire input
            # edge is eligible. Never take a root from the submitted receipt.
            edge = plan["files"].get(publication["checkpoint_for"], {})
            if (
                not edge.get("None")
                or edge.keys() != {"None"}
                or receipt.run_id != run
                or len(receipt.destinations) != 1
                or dest.retention != "ephemeral"
                or {f.path for f in dest.files} != set(edge["None"])
            ):
                raise ValueError("Unexpected checkpoint receipt")
            prefix = checkpoint_prefix(spec.runtime.handoff_root, key)
        elif (
            not temporary_only(stages[key])
            or any(d.retention != "retain" for d in receipt.destinations if d.name != "default")
            or not {f.path for f in dest.files} <= set(plan["publish"])
        ):
            raise ValueError("Receipt includes undeclared or retained files")
        policy = storage.RetentionProfile("magnetar", {"default": (prefix, grace)})
        requests.append((key, receipt, policy))

    rows = []
    for key, receipt, policy in requests:
        held = key in holds or (root / "HOLD").exists() or (root / ("HOLD-" + key)).exists()
        opts = {"terminal_at": terminal.timestamp(), "holds": ["default"] if held else []}
        if confirm is None:
            report = policy.preview(receipt, **opts)
        else:
            report = policy.cleanup(receipt, confirm=True, **opts)
        dest = next(d for d in report["destinations"] if d["destination"] == "default")
        rows.append({
            "stage": key, "status": dest.get("status", "preview"), "reason": dest.get("reason"),
            "eligible_bytes": report["eligible_bytes"], "deleted_bytes": report.get("deleted_bytes", 0),
        })
    return rows
