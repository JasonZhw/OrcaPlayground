#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

training_only=false
skip_conda=false
for argument in "$@"; do
  case "$argument" in
    --training-only) training_only=true ;;
    --skip-conda) skip_conda=true ;;
    -h|--help)
      cat <<'HELP'
Usage: bash scripts/bootstrap.sh [--skip-conda] [--training-only]

  --skip-conda     Continue installing into an existing orca environment.
  --training-only Install the training profile without OrcaLab and cuRobo.

Ordinary pip packages use Tsinghua by default. Override PIP_INDEX_URL to
select another pip index. PyTorch uses its separate CUDA 12.8 index;
override TORCH_INDEX_URL only with a source providing the pinned CUDA wheels.
Pip mirrors do not mirror Conda packages, GitHub sources or model downloads.
HELP
      exit 0
      ;;
    *) echo "Unknown option: $argument. Use --help." >&2; exit 2 ;;
  esac
done

command -v conda >/dev/null || { echo "Install Miniconda first." >&2; exit 1; }
pip_index_url="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
torch_index_url="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
stage="Conda environment"
trap 'echo "Installation stopped during: $stage. See the error above." >&2' ERR

run_env() {
  conda run --no-capture-output -n orca "$@"
}

if "$skip_conda"; then
  echo "[1/5] Reusing orca; Conda environment creation is skipped."
else
  echo "[1/5] Creating orca with Python, pip and FFmpeg."
  echo "If orca already exists, use --skip-conda instead of recreating it."
  conda env create -f environment.yml
fi

stage="Python environment check"
run_env python -c 'import sys; print("Python:", sys.executable, flush=True); sys.exit(0 if sys.version_info[:2] == (3, 12) else "Python 3.12 is required; check the orca environment.")'

stage="PyTorch CUDA wheel download"
echo "[2/5] Installing PyTorch CUDA 12.8. Download progress is shown below."
echo "This stage uses the PyTorch index, independently of the ordinary pip mirror."
run_env python -u -m pip install --timeout 60 --retries 3 --progress-bar on \
  torch==2.8.0+cu128 torchvision==0.23.0+cu128 \
  --index-url "$torch_index_url"

stage="Python package dependencies"
echo "[3/5] Installing Python dependencies with the selected pip mirror."
if "$training_only"; then
  run_env python -u -m pip install --timeout 60 --retries 3 --progress-bar on \
    --index-url "$pip_index_url" -r requirements-training.txt
  echo "[4/5] Training-only profile: OrcaLab and cuRobo are not installed."
else
  run_env python -u -m pip install --timeout 60 --retries 3 --progress-bar on \
    --index-url "$pip_index_url" -r requirements.txt -r requirements-simulation.txt
  stage="cuRobo GitHub download and CUDA compilation"
  echo "[4/5] Downloading cuRobo from GitHub and compiling its CUDA extensions."
  echo "The pip mirror only supplies Python dependencies; it does not proxy GitHub."
  run_env python -u -m pip install -v --timeout 60 --retries 3 --no-build-isolation \
    --index-url "$pip_index_url" \
    -c requirements-build.txt \
    "nvidia-curobo[cu12-torch] @ git+https://github.com/NVlabs/curobo.git@78fd485fa82d9b9a063fb4985e371814587e666a"
fi

stage="Installed dependency compatibility check"
echo "[5/5] Checking installed dependency compatibility."
run_env python -m pip check
echo "Environment ready. Run: conda activate orca"
if "$training_only"; then
  echo "Then: python reproduce.py check --profile training --strict-versions --cuda"
else
  echo "Then: python reproduce.py check --profile simulation --strict-versions --cuda"
fi
