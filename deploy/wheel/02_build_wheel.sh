#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

python -m pip install --upgrade pip build
python -m build

echo "Built artifacts in ${REPO_ROOT}/dist"
