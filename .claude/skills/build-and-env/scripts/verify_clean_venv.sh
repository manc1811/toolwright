#!/usr/bin/env bash
# The clean-venv pip-installability check now lives with the code, where CI runs it:
#   scripts/verify_clean_install.sh <path-to-repo | path-to-wheel | package-name>
# This wrapper keeps the path the skill documents working.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
exec "$REPO/scripts/verify_clean_install.sh" "$@"
