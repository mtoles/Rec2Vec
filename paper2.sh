#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
PY=${PY:-./.venv/bin/python}
exec "$PY" -B -m utils.build_paper2 "$@"
