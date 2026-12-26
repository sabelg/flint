#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
exec bash "${ROOT}/tests/e2e_opaque/r1_r7_suite/run_r1_r7.sh" --tier 1 "$@"
