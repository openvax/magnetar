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

"""Tests for ``magnetar tools --versions [--check-updates]`` and inline ``magnetar doctor`` versions."""

from __future__ import annotations

import json
import urllib.error

import pytest

from magnetar import (
    STACK_VERSIONS_SCHEMA,
    collect_stack_versions,
    compare_version_strings,
    format_stack_versions_table,
    parse_prebaked_worker_tools,
    run_doctor,
)
from magnetar.cli import main as cli_main
from magnetar.cloud_pipeline import pins


def test_compare_version_strings_handles_releases_and_prereleases():
    assert compare_version_strings("0.2.1", "0.2.6") is True
    assert compare_version_strings("4.4.0", "4.4.0") is False
    assert compare_version_strings("1.7", "1.7.0") is False
    assert compare_version_strings("0.1.1", "v0.4.0") is True
    assert compare_version_strings("2.31", "v2.31") is False
    assert compare_version_strings("3650", "v3.66.0-alpha") is False
    assert compare_version_strings("4.4.0", "4.5.0rc1") is False
    assert compare_version_strings(None, "1.0.0") is None
    assert compare_version_strings("1.0.0", None) is None


def test_parse_prebaked_worker_tools_reads_prebake_and_conda_lock():
    rows = {row.name: row for row in parse_prebaked_worker_tools()}
    assert rows["clara-parabricks"].baked_version == "4.8.0-1"
    assert rows["clara-parabricks"].source == "prebake.sh"
    assert rows["spearfish"].baked_version == "0.5.1"
    assert rows["isobath"].baked_version == "0.5.0"
    assert rows["longphase"].baked_version == "2.1.2"
    assert rows["imgt-hla"].baked_version == "3650"
    for tool_name, expected in (
        ("oarfish", "0.14.0"),
        ("hiphase", "1.7.1"),
        ("pbfusion", "0.6.0"),
        ("severus", "1.7"),
        ("minimap2", "2.31"),
        ("samtools", "1.25"),
        ("bcftools", "1.25"),
        ("htslib", "1.25"),
        ("cramino", "2.1.0"),
        ("pysam", "0.24.1"),
    ):
        assert rows[tool_name].baked_version == expected
        assert rows[tool_name].source == "linux-64.txt"
        assert rows[tool_name].upstream_repo is not None


def test_collect_stack_versions_offline_and_with_update_checks():
    offline = collect_stack_versions(check_updates=False)
    assert offline.checked_updates is False
    py_map = {row.name: row for row in offline.python_packages}
    for pkg, ver in {**pins.WORKER_BASE_PINS, **pins.LATEST_PINS}.items():
        assert py_map[pkg].pinned_version == ver
        assert py_map[pkg].latest_version is None
        assert py_map[pkg].update_available is None

    def fake_pypi(pkg: str) -> str:
        if pkg == "vaxrank":
            return "4.14.0"
        if pkg == "pirl-trufflepig":
            raise urllib.error.HTTPError("https://pypi.org/pypi/pirl-trufflepig/json", 404, "Not Found", {}, None)
        return py_map[pkg].pinned_version or "1.0.0"

    def fake_github(repo: str) -> str:
        if repo == "COMBINE-lab/spearfish":
            return "0.6.0"
        if repo == "wdecoster/cramino":
            raise OSError("network unreachable")
        return "0.1.0"

    checked = collect_stack_versions(
        check_updates=True,
        pypi_fetcher=fake_pypi,
        github_fetcher=fake_github,
    )
    assert checked.checked_updates is True
    checked_py = {row.name: row for row in checked.python_packages}
    assert checked_py["vaxrank"].latest_version == "4.14.0"
    assert checked_py["vaxrank"].update_available is True
    assert checked_py["flyby"].update_available is False
    assert checked_py["pirl-trufflepig"].latest_version is None

    checked_tools = {row.name: row for row in checked.worker_tools}
    assert checked_tools["spearfish"].latest_version == "0.6.0"
    assert checked_tools["spearfish"].update_available is True
    assert checked_tools["cramino"].latest_version is None
    assert any("cramino" in err for err in checked.update_errors)

    table = format_stack_versions_table(checked)
    assert "Cloud-worker Python stack" in table
    assert "Cloud-worker prebaked tools & databases" in table
    assert "Workflow container targets" in table
    assert "4.14.0" in table and "update" in table
    assert "Warning:" in table


def test_cli_tools_versions_text_json_and_check_updates_guard(capsys):
    assert cli_main(["tools", "--versions"]) == 0
    text = capsys.readouterr().out
    assert "Cloud-worker Python stack" in text
    assert "flyby" in text and pins.WORKER_BASE_PINS["flyby"] in text
    assert "vaxrank" in text and pins.LATEST_PINS["vaxrank"] in text
    assert "clara-parabricks" in text and "4.8.0-1" in text

    assert cli_main(["tools", "--versions", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["schema"] == STACK_VERSIONS_SCHEMA
    assert data["checked_updates"] is False

    with pytest.raises(SystemExit) as excinfo:
        cli_main(["tools", "--check-updates"])
    assert excinfo.value.code == 2
    assert "--check-updates requires --versions" in capsys.readouterr().err


def test_doctor_reports_installed_optional_package_versions(capsys):
    report = run_doctor(backend="local")
    for item in report.optional_packages:
        if item.status == "ok":
            # Packages resolved from standard installed distributions report non-empty versions.
            assert item.version is None or len(item.version) > 0
    assert cli_main(["doctor"]) == 0
    out = capsys.readouterr().out
    assert "Optional Python integrations:" in out
    installed_with_ver = [p for p in report.optional_packages if p.status == "ok" and p.version]
    for item in installed_with_ver:
        assert f"{item.name} {item.version}" in out


def test_worker_preflight_reports_only_stale_or_unreachable_pins(monkeypatch, capsys):
    from magnetar import doctor
    from magnetar.cloud_pipeline import remote

    installed = pins.WORKER_BASE_PINS | pins.LATEST_PINS

    def release(name, **kwargs):
        if name == "vaxrank":
            return "99.0.0"
        if name == "flyby":
            raise TimeoutError("offline")
        return installed.get(name, "1.0")

    monkeypatch.setattr(doctor, "fetch_pypi_latest_version", release)
    monkeypatch.setattr(doctor, "fetch_github_latest_version", lambda *a, **kw: "1.0")
    remote.report_worker_releases()
    output = capsys.readouterr()
    assert not output.out
    assert "vaxrank" in output.err and "99.0.0" in output.err
    assert "flyby" in output.err and "runplz" not in output.err
    assert installed == pins.WORKER_BASE_PINS | pins.LATEST_PINS
