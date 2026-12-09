#!/usr/bin/env bash
# Lance le dashboard Streamlit (port 8503 — parallèle au projet original sur 8502).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
elif [[ -d venv ]]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

export MPLBACKEND="${MPLBACKEND:-Agg}"
exec streamlit run app.py --server.port 8503 "$@"
