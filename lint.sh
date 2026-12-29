#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
if [[ -x ".venv/bin/python" ]]; then
  PYTHON=".venv/bin/python"
fi

if command -v ruff >/dev/null 2>&1; then
  ruff check magnetar tests benchmarks
elif "$PYTHON" -m ruff --version >/dev/null 2>&1; then
  "$PYTHON" -m ruff check magnetar tests benchmarks
fi
echo "Passes ruff check"

TY_ARGS=(check --error-on-warning magnetar)
if [[ -x ".venv/bin/python" ]]; then
  TY_ARGS=(check --python .venv/bin/python --error-on-warning magnetar)
fi

if command -v ty >/dev/null 2>&1; then
  if [[ -x ".venv/bin/python" ]]; then
    env -u VIRTUAL_ENV ty "${TY_ARGS[@]}"
  else
    ty "${TY_ARGS[@]}"
  fi
elif "$PYTHON" -m ty --version >/dev/null 2>&1; then
  if [[ -x ".venv/bin/python" ]]; then
    env -u VIRTUAL_ENV "$PYTHON" -m ty "${TY_ARGS[@]}"
  else
    "$PYTHON" -m ty "${TY_ARGS[@]}"
  fi
fi
echo "Passes ty check"
