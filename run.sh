#!/usr/bin/env bash
# Local AI Mail Assistant - Start (Linux / macOS)
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/backend"
if [ ! -d .venv ]; then
  echo "Erstinstallation: venv + Abhaengigkeiten ..."
  python3 -m venv .venv
  ./.venv/bin/pip install -r requirements.txt
fi
echo "Start auf http://127.0.0.1:8000/"
exec ./.venv/bin/python -m uvicorn app:app --host 127.0.0.1 --port 8000
