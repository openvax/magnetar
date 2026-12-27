"""Optional executable contract checks, embedded in each generated driver."""

import re
import shutil
import subprocess


def validate_contract(tool, contract):
    allowed = {"image", "version", "version_argv", "help_argv", "required_options"}
    if not isinstance(contract, dict) or set(contract) - allowed:
        raise ValueError(f"{tool}: invalid tool check fields")
    for name in ("version_argv", "help_argv", "required_options"):
        if name == "version_argv" or name in contract:
            values = contract.get(name)
            if not isinstance(values, list) or not values or not all(isinstance(v, str) and v.strip() for v in values):
                raise ValueError(f"{tool}: {name} must be a nonempty list of strings")
    if not isinstance(contract.get("version"), str) or not contract["version"].strip():
        raise ValueError(f"{tool}: quote the expected version as a string")
    if "image" in contract and (not isinstance(contract["image"], str) or not contract["image"].strip()):
        raise ValueError(f"{tool}: invalid image")
    if bool(contract.get("required_options")) != bool(contract.get("help_argv")):
        raise ValueError(f"{tool}: specify help_argv and required_options together")


def check_required_binaries(tool, required_binaries):
    """Fail before input transfer when any required stage executable is missing on PATH."""
    if not required_binaries:
        return
    missing = [
        spec for spec in required_binaries
        if not any(shutil.which(candidate) for candidate in str(spec).split("|"))
    ]
    if missing:
        raise RuntimeError(f"{tool}: missing required executable(s) before input transfer: {', '.join(missing)}")


def check_binary(tool, contract, required_binaries=()):
    """Reject missing executables or contract mismatches before transferring inputs or invoking the tool."""
    if required_binaries:
        check_required_binaries(tool, required_binaries)
    if not contract:
        return None
    validate_contract(tool, contract)

    def query(field):
        try:
            result = subprocess.run(
                contract[field],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=20,
                check=False,
                text=True,
                errors="replace",
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise RuntimeError(f"{tool}: cannot run {field}") from exc
        if result.returncode:
            raise RuntimeError(f"{tool}: {field} exited with {result.returncode}")
        return result.stdout

    expected = contract["version"]
    match = re.search(r"(?<![\w.])v?(" + re.escape(expected) + r")(?![\w.])", query("version_argv"))
    if not match:
        raise RuntimeError(f"{tool}: worker version does not match {expected}")
    if contract.get("required_options"):
        help_text = query("help_argv")
        for option in contract["required_options"]:
            if not re.search(r"(?<![\w-])" + re.escape(option) + r"(?![\w-])", help_text):
                raise RuntimeError(f"{tool}: required option {option} unavailable")
    return match.group(1)
