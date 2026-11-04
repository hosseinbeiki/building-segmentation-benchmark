#!/usr/bin/env bash
# Cross-platform entry point (Linux/macOS) for building-segmentation-benchmark.
#
# Usage:
#   ./run.sh setup
#   ./run.sh train --config configs/unet.yaml
#   ./run.sh train-dry
#   ./run.sh eval --checkpoint checkpoints/unet/best.pt --split val
#   ./run.sh eval-dry
#   ./run.sh viz-dry
#   ./run.sh test
#   ./run.sh clean
set -euo pipefail

REPO_ROOT="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$REPO_ROOT"

if [[ -f ".venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source ".venv/bin/activate"
else
    echo "[run.sh] No venv found. Run './run.sh setup' first."
fi

CMD="${1:-help}"
shift || true

case "$CMD" in
    setup)
        python -m venv .venv
        # shellcheck disable=SC1091
        source .venv/bin/activate
        python -m pip install --upgrade pip setuptools wheel
        python -m pip install -r requirements.txt
        ;;
    train)      python -m src.train "$@" ;;
    train-dry)  python -m src.train --dry-run ;;
    eval)       python -m src.evaluate "$@" ;;
    eval-dry)   python -m src.evaluate --dry-run ;;
    viz)        python -m src.visualize "$@" ;;
    viz-dry)    python -m src.visualize --dry-run ;;
    test)       python -m pytest tests/ -v ;;
    clean)
        rm -rf checkpoints/dryrun logs/dryrun data/synthetic_inria
        ;;
    *)
        grep '^#' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac