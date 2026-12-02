#!/bin/bash
# Double-click this file in Finder to start the browser demo.
cd "$(dirname "$0")" || exit 1
if [ ! -x .venv/bin/python ]; then
  echo "First-time setup: creating .venv and installing requirements..."
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements.txt || { echo "Setup failed."; read -r -p "Press Enter to close."; exit 1; }
fi
.venv/bin/python demo_server.py
