#!/usr/bin/env bash
# Lance la simulation et affiche les cartes + diagramme enthalpique (GUI sur macOS).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Environnement local optionnel
if [[ -d .venv ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
elif [[ -d venv ]]; then
  # shellcheck disable=SC1091
  source venv/bin/activate
fi

# Affichage interactif sur Mac (sauf si SIM_HEADLESS=1)
export SIM_HEADLESS="${SIM_HEADLESS:-0}"
if [[ "$SIM_HEADLESS" == "1" ]]; then
  export MPLBACKEND="${MPLBACKEND:-Agg}"
  exec python example.py --no-show "$@"
fi

# macOS : laisser matplotlib choisir MacOSX / TkAgg
if [[ "$(uname -s)" == "Darwin" ]]; then
  unset MPLBACKEND || true
fi

exec python example.py "$@"
