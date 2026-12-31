#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

EXPLICIT_PYTHON="${PYTHON:-}"
if [[ -n "$EXPLICIT_PYTHON" ]]; then
  PYTHON="$EXPLICIT_PYTHON"
elif [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
else
  PYTHON="python3"
fi

if [[ ! -x "$PYTHON" ]]; then
  RESOLVED_PYTHON="$(command -v "$PYTHON" || true)"
  if [[ -z "$RESOLVED_PYTHON" ]]; then
    echo "ERROR: Python interpreter '$PYTHON' not found." >&2
    exit 1
  fi
  PYTHON="$RESOLVED_PYTHON"
fi
PY_BIN_DIR="$(cd "$(dirname "$PYTHON")" && pwd)"
PYTHON_ABS="${PY_BIN_DIR}/$(basename "$PYTHON")"

if [[ -x "${PY_BIN_DIR}/ruff" ]]; then
  "${PY_BIN_DIR}/ruff" check magnetar tests benchmarks
elif "$PYTHON_ABS" -m ruff --version >/dev/null 2>&1; then
  "$PYTHON_ABS" -m ruff check magnetar tests benchmarks
elif [[ -z "$EXPLICIT_PYTHON" ]] && command -v ruff >/dev/null 2>&1; then
  ruff check magnetar tests benchmarks
else
  echo "ERROR: Required lint tool 'ruff' is not available for ${PYTHON_ABS}." >&2
  echo "Install dev tools with: ${PYTHON_ABS} -m pip install -e '.[dev]'" >&2
  exit 1
fi
echo "Passes ruff check"

TY_ARGS=(check --python "$PYTHON_ABS" --error-on-warning magnetar)
if [[ -x "${PY_BIN_DIR}/ty" ]]; then
  env -u VIRTUAL_ENV "${PY_BIN_DIR}/ty" "${TY_ARGS[@]}"
elif "$PYTHON_ABS" -m ty --version >/dev/null 2>&1; then
  env -u VIRTUAL_ENV "$PYTHON_ABS" -m ty "${TY_ARGS[@]}"
elif [[ -z "$EXPLICIT_PYTHON" ]] && command -v ty >/dev/null 2>&1; then
  env -u VIRTUAL_ENV ty "${TY_ARGS[@]}"
else
  echo "ERROR: Required type-check tool 'ty' is not available for ${PYTHON_ABS}." >&2
  echo "Install dev tools with: ${PYTHON_ABS} -m pip install -e '.[dev]'" >&2
  exit 1
fi
echo "Passes ty check"
