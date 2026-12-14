#!/usr/bin/env bash
# Install into the active Python environment and build the Vis4D CUDA extension.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

python -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Activate a Python 3.12 environment first.")'
python -m pip install -r "$ROOT/requirements.txt"
# Use the release dependency pins rather than upstream ms-swift's datasets version.
python -m pip install --no-deps -e "$ROOT/ms-swift"
python -m pip install --no-deps --only-binary=:all: vis4d==1.0.0
python -m pip install --no-build-isolation -e "$ROOT/env_pkgs/utils3d"

python -c 'import torch; from torch.utils.cpp_extension import CUDA_HOME; import sys; sys.exit(0 if torch.cuda.is_available() and CUDA_HOME else "Building Vis4D CUDA ops requires a visible GPU and the CUDA Toolkit.")'
MAX_JOBS=${MAX_JOBS:-4} python -m pip install --no-build-isolation "$ROOT/env_pkgs/vis4d_cuda_ops"
python -c 'import torch, vis4d_cuda_ops'
