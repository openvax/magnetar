"""Filesystem-only scratch and verified stage reuse for generated workers."""

import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path


def _label(value):
    label = re.sub(r"[^a-zA-Z0-9]+", "-", value).strip("-")
    if not label or len(value) > 200 or label != value:
        return (label[:60] or "item") + "-" + hashlib.sha256(value.encode()).hexdigest()[:12]
    return label


def _digest(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular file")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _local_file(root, rel):
    path = root / rel
    if (
        not rel
        or "://" in rel
        or Path(rel).is_absolute()
        or ".." in Path(rel).parts
        or path.resolve() != root.resolve() / rel
        or root.resolve() == path.resolve()
    ):
        raise ValueError("Expected a contained relative file path")
    return path


def input_hashes(paths):
    try:
        return {name: _digest(path) for name, path in paths.items()}
    except (OSError, ValueError):
        return None


class StageStore:
    """The configured directory must be private to a trusted group of workers."""

    def __init__(self, output, runtime, run_id, meta, shard, expected):
        self.output = output
        self.expected = expected
        self.run_id = run_id
        self.stage = _label(meta["stage_id"].replace("_", "-"))
        self.shard = _label(shard)
        self.attempt = "attempt-" + uuid.uuid4().hex[:12]
        configured = runtime.get("scratch_root")
        self.root = Path(configured or os.environ.get("RUNPLZ_SCRATCH") or output / "_scratch")
        self.prefix = self.root / "runs" / (_label(run_id) if run_id else "unnamed")
        suffix = Path(self.stage) / self.shard / self.attempt
        self.work = self.prefix / "work" / suffix
        self.debug = self.prefix / "debug" / suffix if configured else None
        self.share = bool(
            configured
            and run_id
            and meta["stage_id"] in runtime.get("shared_cache_stages", ())
            and re.fullmatch(r"[^@\s]+@sha256:[0-9a-f]{64}", meta["container_image"])
            and (meta.get("inputs", {}).get("reference") or meta.get("inputs", {}).get("ref"))
            and meta.get("tool")
        )

    def record(self, state):
        if self.debug:
            self.debug.mkdir(parents=True, exist_ok=True)
            (self.debug / "status.json").write_text(json.dumps({"state": state}), encoding="utf-8")

    def hashes(self, root):
        if not self.expected:
            return None
        try:
            return {rel: _digest(_local_file(root, rel)) for rel in self.expected}
        except (OSError, ValueError):
            return None

    def entry(self, key):
        if not re.fullmatch("[0-9a-f]{64}", key):
            raise ValueError("Invalid cache key")
        return self.root / "cache" / self.stage / key

    def restore(self, key):
        if not self.share:
            return None
        entry = self.entry(key)
        try:
            manifest = json.loads((entry / "manifest.json").read_text(encoding="utf-8"))
            if (
                not isinstance(manifest, dict)
                or manifest.get("key") != key
                or not isinstance(manifest.get("run_id"), str)
                or not manifest["run_id"]
                or not manifest.get("hashes")
                or set(manifest["hashes"]) != set(self.expected)
            ):
                return None
            with tempfile.TemporaryDirectory(dir=self.output) as tmp:
                destinations = []
                for rel in self.expected:
                    src = _local_file(entry / "files", rel)
                    dest = _local_file(self.output, rel)
                    staged = _local_file(Path(tmp), rel)
                    staged.parent.mkdir(parents=True, exist_ok=True)
                    if not src.is_file():
                        return None
                    shutil.copyfile(src, staged)
                    destinations.append((staged, dest))
                if self.hashes(Path(tmp)) != manifest["hashes"]:
                    return None
                for staged, dest in destinations:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(staged, dest)
            return manifest["run_id"]
        except (OSError, ValueError, TypeError):
            return None

    def publish(self, key, hashes):
        if not self.share or not hashes:
            return False
        entry = self.entry(key)
        if entry.exists():
            return False
        attempt = None
        try:
            entry.parent.mkdir(parents=True, exist_ok=True)
            attempt = Path(tempfile.mkdtemp(prefix=".upload-", dir=entry.parent))
            for rel in self.expected:
                dest = _local_file(attempt / "files", rel)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(_local_file(self.output, rel), dest)
            if self.hashes(attempt / "files") != hashes:
                return False
            manifest = {"key": key, "run_id": self.run_id, "hashes": hashes}
            (attempt / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            # A competing publisher can win. Never overwrite a committed entry.
            attempt.rename(entry)
            return True
        except (OSError, ValueError):
            return False
        finally:
            if attempt is not None and attempt.exists():
                shutil.rmtree(attempt, ignore_errors=True)
