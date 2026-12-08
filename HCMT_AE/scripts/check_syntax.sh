#!/usr/bin/env bash
set -euo pipefail
python -m py_compile src/hcmt_ae_v5.py
python -m unittest discover -s tests -v
