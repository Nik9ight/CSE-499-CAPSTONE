#!/usr/bin/env bash
# Section 7: W0–W12 × qata/MosMed × seeds 42/1337/2026.
# Use --reference-model W7 for uniform-mixing removals in a separate study.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON:-python3}"
exec "$PYTHON_BIN" -u "$SCRIPT_DIR/run_removals.py" "$@"
