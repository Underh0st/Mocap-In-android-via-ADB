#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in python3.12 python3.11 python3.10 python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "Python 3.10 or newer is required" >&2
  exit 1
fi

if command -v apt-get >/dev/null 2>&1; then
  missing=""
  for p in libgl1 libgles2 libegl1 libglib2.0-0 adb python3-venv; do
    dpkg -s "$p" >/dev/null 2>&1 || missing="$missing $p"
  done
  if [ -n "$missing" ]; then
    echo "Installing system packages:$missing"
    sudo apt-get update && sudo apt-get install -y $missing
  fi
fi

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements-linux.txt
.venv/bin/python tools/download_assets.py

if [ -e /dev/bus/usb ] && ! groups | grep -qw plugdev; then
  echo "Tip: add your user to the plugdev group so adb can see the phone: sudo usermod -aG plugdev $USER"
fi
echo
echo "Done. Start with: .venv/bin/python run.py"
