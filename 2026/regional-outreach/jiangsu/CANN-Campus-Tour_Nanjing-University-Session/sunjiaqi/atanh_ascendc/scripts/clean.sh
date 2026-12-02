#!/usr/bin/env bash
# clean.sh — remove build artifacts.
set -euo pipefail

PROJ_DIR="$(cd "$(dirname "$0")/.." && pwd)"
rm -rf "${PROJ_DIR}/build"
echo "Build artifacts removed."
