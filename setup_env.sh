#!/usr/bin/env bash
# Creates an isolated conda environment "brats" (does not touch other environments or Docker).
set -euo pipefail
cd "$(dirname "$0")"
conda env create -f environment.yml
conda run -n brats python -c "import torch, monai; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available(), '| monai', monai.__version__)"
