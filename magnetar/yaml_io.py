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

"""Zero-dependency YAML loader and clean emitter for OpenVax / ``magnetar`` manifests.

Uses ``PyYAML`` (``yaml.safe_load``) when installed and falls back to a strict,
pure-stdlib block-YAML parser so ``magnetar`` stays zero-dependency while reading
and writing human-friendly ``.yaml`` manifests everywhere.
"""

from __future__ import annotations

import importlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_INT_RE = re.compile(r"^[+-]?(?:0|[1-9][0-9]*)$")
_FLOAT_RE = re.compile(r"^[+-]?(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?$")
_PLAIN_SAFE_RE = re.compile(r"^[A-Za-z0-9_./:@*+-]+$")


def _strip_comment(line: str) -> str:
    """Strip an unquoted ``# ...`` YAML comment while preserving ``#`` inside quotes."""
    in_single = False
    in_double = False
    escaped = False
    for idx, ch in enumerate(line):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double and (idx == 0 or line[idx - 1].isspace()):
            return line[:idx].rstrip()
    return line.rstrip()


def _split_mapping_kv(text: str) -> tuple[str, str] | None:
    """Split ``key: value`` on the first unquoted colon followed by space or EOL.

    Preserves colons inside URIs (``gs://...``, ``https://...``) and HLA alleles
    (``HLA-A*01:01``) where ``:`` is NOT followed by whitespace or end-of-line.
    """
    in_single = False
    in_double = False
    escaped = False
    n = len(text)
    for idx, ch in enumerate(text):
        if escaped:
            escaped = False
            continue
        if in_double and ch == "\\":
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == ":" and not in_single and not in_double and (idx + 1 == n or text[idx + 1].isspace()):
            key = _unquote_key(text[:idx].strip())
            val = text[idx + 1 :].strip()
            return key, val
    return None


def _unquote_key(raw: str) -> str:
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        return str(json.loads(raw))
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    return raw


def _split_flow_items(inner: str) -> list[str]:
    items: list[str] = []
    buf: list[str] = []
    depth = 0
    in_single = False
    in_double = False
    escaped = False
    for ch in inner:
        if escaped:
            buf.append(ch)
            escaped = False
            continue
        if in_double and ch == "\\":
            buf.append(ch)
            escaped = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch in "[{":
                depth += 1
                buf.append(ch)
            elif ch in "]}":
                depth -= 1
                buf.append(ch)
            elif ch == "," and depth == 0:
                items.append("".join(buf).strip())
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s or s in ("null", "Null", "NULL", "~"):
        return None
    if s in ("true", "True", "TRUE"):
        return True
    if s in ("false", "False", "FALSE"):
        return False
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        return json.loads(s)
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        return [_parse_scalar(tok) for tok in _split_flow_items(inner)] if inner else []
    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for tok in _split_flow_items(inner):
            kv = _split_mapping_kv(tok)
            if kv is None:
                raise ValueError(f"Invalid inline YAML mapping entry: {tok!r}")
            out[kv[0]] = _parse_scalar(kv[1])
        return out
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def _parse_block(lines: list[tuple[int, str]], idx: int, base_indent: int) -> tuple[Any, int]:
    if idx >= len(lines):
        return None, idx
    indent, content = lines[idx]
    if indent < base_indent:
        return None, idx
    if content == "-" or content.startswith("- "):
        return _parse_sequence(lines, idx, indent)
    if _split_mapping_kv(content) is not None:
        return _parse_mapping(lines, idx, indent)
    return _parse_scalar(content), idx + 1


def _parse_block_scalar(lines: list[tuple[int, str]], idx: int, parent_indent: int, style: str) -> tuple[str, int]:
    """Parse a YAML literal (``|`` / ``|-``) or folded (``>`` / ``>-``) block scalar."""
    n = len(lines)
    if idx >= n or lines[idx][0] <= parent_indent:
        return "", idx
    block_indent = lines[idx][0]
    collected: list[str] = []
    while idx < n and lines[idx][0] >= block_indent:
        ind, content = lines[idx]
        pad = " " * (ind - block_indent)
        collected.append(f"{pad}{content}")
        idx += 1
    text = " ".join(collected) if style.startswith(">") else "\n".join(collected)
    if not style.endswith("-") and text:
        text += "\n"
    return text, idx


def _parse_sequence(lines: list[tuple[int, str]], idx: int, seq_indent: int) -> tuple[list[Any], int]:
    items: list[Any] = []
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < seq_indent:
            break
        if indent > seq_indent or not (content == "-" or content.startswith("- ")):
            break
        rest = content[1:].lstrip() if content.startswith("-") else ""
        if not rest:
            idx += 1
            if idx < n and lines[idx][0] > seq_indent:
                val, idx = _parse_block(lines, idx, lines[idx][0])
                items.append(val)
            else:
                items.append(None)
            continue
        kv = _split_mapping_kv(rest)
        if kv is not None:
            item_indent = indent + (len(content) - len(rest))
            mapping: dict[str, Any] = {}
            k, v_str = kv
            idx += 1
            if v_str in ("|", "|-", ">", ">-"):
                mapping[k], idx = _parse_block_scalar(lines, idx, item_indent, v_str)
            elif v_str:
                mapping[k] = _parse_scalar(v_str)
            elif idx < n and (
                lines[idx][0] > item_indent
                or (lines[idx][0] == item_indent and (lines[idx][1] == "-" or lines[idx][1].startswith("- ")))
            ):
                mapping[k], idx = _parse_block(lines, idx, lines[idx][0])
            else:
                mapping[k] = None
            while idx < n and lines[idx][0] >= item_indent:
                sub_ind, sub_txt = lines[idx]
                if sub_ind > item_indent:
                    break
                sub_kv = _split_mapping_kv(sub_txt)
                if sub_kv is None:
                    break
                sk, sv = sub_kv
                idx += 1
                if sv in ("|", "|-", ">", ">-"):
                    mapping[sk], idx = _parse_block_scalar(lines, idx, item_indent, sv)
                elif sv:
                    mapping[sk] = _parse_scalar(sv)
                elif idx < n and (
                    lines[idx][0] > item_indent
                    or (lines[idx][0] == item_indent and (lines[idx][1] == "-" or lines[idx][1].startswith("- ")))
                ):
                    mapping[sk], idx = _parse_block(lines, idx, lines[idx][0])
                else:
                    mapping[sk] = None
            items.append(mapping)
        else:
            items.append(_parse_scalar(rest))
            idx += 1
    return items, idx


def _parse_mapping(lines: list[tuple[int, str]], idx: int, map_indent: int) -> tuple[dict[str, Any], int]:
    mapping: dict[str, Any] = {}
    n = len(lines)
    while idx < n:
        indent, content = lines[idx]
        if indent < map_indent:
            break
        if indent > map_indent:
            raise ValueError(f"Unexpected YAML indentation at: {content!r}")
        kv = _split_mapping_kv(content)
        if kv is None:
            break
        k, v_str = kv
        idx += 1
        if v_str in ("|", "|-", ">", ">-"):
            mapping[k], idx = _parse_block_scalar(lines, idx, map_indent, v_str)
        elif v_str:
            mapping[k] = _parse_scalar(v_str)
        elif idx < n and lines[idx][0] > map_indent:
            mapping[k], idx = _parse_block(lines, idx, lines[idx][0])
        elif idx < n and lines[idx][0] == map_indent and (
            lines[idx][1] == "-" or lines[idx][1].startswith("- ")
        ):
            mapping[k], idx = _parse_sequence(lines, idx, map_indent)
        else:
            mapping[k] = None
    return mapping, idx


def loads_yaml(text: str) -> Any:
    """Parse YAML text into Python primitives (uses ``PyYAML`` if installed, else stdlib fallback)."""
    try:
        yaml_mod = importlib.import_module("yaml")
        return yaml_mod.safe_load(text)
    except ImportError:
        pass

    stripped = text.strip()
    if not stripped:
        return None
    if stripped.startswith(("{", "[")):
        return json.loads(stripped)

    parsed_lines: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        if raw_line.strip() in ("---", "..."):
            continue
        cleaned = _strip_comment(raw_line)
        if not cleaned.strip():
            continue
        expanded = cleaned.replace("\t", "  ")
        indent = len(expanded) - len(expanded.lstrip(" "))
        parsed_lines.append((indent, expanded.lstrip(" ")))

    if not parsed_lines:
        return None
    result, _ = _parse_block(parsed_lines, 0, parsed_lines[0][0])
    return result


def _format_yaml_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if math.isnan(value):
            return ".nan"
        if math.isinf(value):
            return ".inf" if value > 0 else "-.inf"
        return str(value)
    if isinstance(value, int):
        return str(value)
    s = str(value)
    if not s:
        return '""'
    if (
        s in (
            "true", "false", "null", "True", "False", "NULL", "~",
            "yes", "no", "Yes", "No", "YES", "NO", "on", "off", "On", "Off", "ON", "OFF",
        )
        or _INT_RE.match(s)
        or _FLOAT_RE.match(s)
        or ": " in s
        or s.endswith(":")
        or s.startswith(("-", "?", "{", "}", "[", "]", ",", "&", "*", "!", "|", ">", "'", '"', "%", "@", "`"))
        or not _PLAIN_SAFE_RE.match(s)
    ):
        return json.dumps(s)
    return s


def _emit_mapping_kv_lines(key: Any, val: Any, prefix: str, child_indent: int) -> list[str]:
    k_str = _format_yaml_scalar(str(key))
    if isinstance(val, Mapping):
        if not val:
            return [f"{prefix}{k_str}: {{}}"]
        return [f"{prefix}{k_str}:", *_emit_yaml_lines(val, child_indent)]
    if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
        if not val:
            return [f"{prefix}{k_str}: []"]
        return [f"{prefix}{k_str}:", *_emit_yaml_lines(val, child_indent)]
    if isinstance(val, str) and "\n" in val:
        chomp = "|" if val.endswith("\n") else "|-"
        body_pad = " " * child_indent
        out = [f"{prefix}{k_str}: {chomp}"]
        for raw_ln in val.rstrip("\n").splitlines():
            out.append(f"{body_pad}{raw_ln}" if raw_ln else "")
        return out
    return [f"{prefix}{k_str}: {_format_yaml_scalar(val)}"]


def _emit_yaml_lines(value: Any, indent: int) -> list[str]:
    pad = " " * indent
    if isinstance(value, Mapping):
        if not value:
            return [f"{pad}{{}}"]
        lines: list[str] = []
        for key, val in value.items():
            lines.extend(_emit_mapping_kv_lines(key, val, pad, indent + 2))
        return lines
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            return [f"{pad}[]"]
        lines = []
        for item in value:
            if isinstance(item, Mapping) and item:
                entries = list(item.items())
                first_k, first_v = entries[0]
                lines.extend(_emit_mapping_kv_lines(first_k, first_v, f"{pad}- ", indent + 4))
                for rk, rv in entries[1:]:
                    lines.extend(_emit_mapping_kv_lines(rk, rv, f"{pad}  ", indent + 4))
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and item:
                lines.append(f"{pad}-")
                lines.extend(_emit_yaml_lines(item, indent + 2))
            else:
                lines.append(f"{pad}- {_format_yaml_scalar(item)}")
        return lines
    return [f"{pad}{_format_yaml_scalar(value)}"]


def dumps_yaml(data: Any) -> str:
    """Serialize Python primitives into clean, human-readable 2-space indented YAML."""
    return "\n".join(_emit_yaml_lines(data, 0)) + "\n"


def read_yaml(path: str | Path) -> Any:
    """Load YAML (or JSON, which is valid YAML) from *path*."""
    return loads_yaml(Path(path).read_text(encoding="utf-8"))


def write_yaml(data: Any, path: str | Path) -> Path:
    """Write *data* as human-readable 2-space indented YAML to *path*."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(dumps_yaml(data), encoding="utf-8")
    return dst
