#!/usr/bin/env bash
# Keep the two historical modules named "study" in separate interpreters.
set -euo pipefail
cd "$(dirname "$0")"
python_bin="$(command -v "${PYTHON:-python}")"
python_bin="$(cd "$(dirname "$python_bin")" && pwd)/$(basename "$python_bin")"
for suite in franka-visual franka-sim .; do
  printf '\nRunning %s/tests\n' "$suite"
  (cd "$suite" && "$python_bin" -B -m pytest -q -p no:cacheprovider tests)
done
