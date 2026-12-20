#!/usr/bin/env bash
# Run the whole pipeline on synthetic data. No account, no key, no cost.
# Usage:  bash run_demo.sh        (on Windows, use:  python run_demo.py)
set -e
cd "$(dirname "$0")"
python run_demo.py
