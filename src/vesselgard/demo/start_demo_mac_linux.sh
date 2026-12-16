#!/usr/bin/env bash
# VesselGard demo for macOS and Linux. In a terminal, inside this folder:  bash start_demo_mac_linux.sh
# The first start installs everything (10 to 20 minutes, needs internet). Later starts work offline.
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "First start: installing the demo. This takes 10 to 20 minutes. Keep this window open."
  PY="$(command -v python3.12 || command -v python3.11 || command -v python3.13 || command -v python3 || true)"
  if [ -z "$PY" ] || ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))'; then
    echo "Python 3.10 or newer was not found. Install Python 3.12 from https://www.python.org/downloads/ and start again."
    exit 1
  fi
  "$PY" -m venv .venv
  .venv/bin/python -m pip install --upgrade pip
  if [ "$(uname)" = "Linux" ]; then   # the default Linux torch includes CUDA (several GB); the CPU build is enough
    .venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu || { rm -rf .venv; echo "Installation failed. Check the internet connection and start again."; exit 1; }
  fi
  .venv/bin/python -m pip install -r requirements.txt || { rm -rf .venv; echo "Installation failed. Check the internet connection and start again."; exit 1; }
fi
echo "Starting the demo. Your browser opens by itself in about one minute."
exec .venv/bin/python app.py "$@"
