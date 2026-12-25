#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

site="${DESTDIR:?missing mkosi staging directory}/usr/local/lib/python3.12/dist-packages"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# The wheel backend owns CMake's install destination. ZIP dates start in 1980.
unset DESTDIR
export SOURCE_DATE_EPOCH=315532800
export PATH=/usr/local/cuda/bin:$PATH
export CMAKE_BUILD_PARALLEL_LEVEL=4

python3 -m venv "$work/venv"
python="$work/venv/bin/python"
"$python" -m pip install --no-deps --only-binary=:all: --require-hashes -r build.lock
"$python" -m pip wheel --no-index --no-build-isolation --no-deps --wheel-dir "$work" .

# Resolve by name so the installed metadata contains no temporary path.
"$python" -m pip install --no-index --find-links "$work" \
    --no-deps --no-compile --target "$site" confer-gpu
PYTHONPATH="$site" python3 -B tests/test_native.py
