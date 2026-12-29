#!/usr/bin/env bash
# Headless demo: released files as they are, released network, simple baselines, ontology and reasoner. No training.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
export OUT_DIR
bash "$here/as_released.sh"
python "$here/demo/network.py"
python "$here/demo/baselines.py"
python "$here/demo/ontology.py"
python "$here/demo/summary.py"
