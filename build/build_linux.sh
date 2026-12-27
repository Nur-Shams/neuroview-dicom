#!/usr/bin/env bash
set -euo pipefail

WHEEL_ONLY=false
if [[ "${1:-}" == "--wheel-only" ]]; then
    WHEEL_ONLY=true
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
WORK_DIR="${SCRIPT_DIR}/work"
RELEASE_DIR="${ROOT_DIR}/release"

PYTHON_BIN="${ROOT_DIR}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
    PYTHON_BIN="python3"
fi

mkdir -p "${WORK_DIR}" "${RELEASE_DIR}"
cd "${ROOT_DIR}"

echo "[1/3] Building Python wheel into release/..."
"${PYTHON_BIN}" -m pip wheel --no-deps --wheel-dir "${RELEASE_DIR}" .

if [[ "${WHEEL_ONLY}" == "false" ]]; then
    echo "[2/3] Building single-file NeuroViewDICOM executable via PyInstaller into release/..."
    if ! "${PYTHON_BIN}" -m PyInstaller --version >/dev/null 2>&1; then
        echo "PyInstaller not installed. Install with: pip install -e '.[build]'"
        exit 1
    fi
    "${PYTHON_BIN}" -m PyInstaller --noconfirm \
        --workpath "${WORK_DIR}" \
        --distpath "${RELEASE_DIR}" \
        "${SCRIPT_DIR}/neuroview.spec"
    echo "[3/3] Single-file executable ready at: ${RELEASE_DIR}/NeuroViewDICOM"
else
    echo "[2/3] Skipped PyInstaller (--wheel-only)."
fi

echo "Build complete. Output artifacts in: ${RELEASE_DIR}"
