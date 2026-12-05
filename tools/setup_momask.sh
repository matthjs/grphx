#!/bin/sh
# Sets up MoMask (text-to-motion, MIT licence) for tools/generate_motion.py, outside this
# repository. Needs git, Python 3.12 and an NVIDIA GPU; takes about 5 GB.
#   sh tools/setup_momask.sh [folder]        (default: C:/dev/momask, or $GRPHX_MOMASK)
set -e
TARGET="${1:-${GRPHX_MOMASK:-C:/dev/momask}}"
[ -d "$TARGET" ] || git clone --depth 1 https://github.com/EricGuo5513/momask-codes "$TARGET"
cd "$TARGET"
[ -d .venv ] || python -m venv .venv
if [ -x .venv/Scripts/python.exe ]; then PY=.venv/Scripts/python.exe; else PY=.venv/bin/python; fi
$PY -m pip install --upgrade pip
$PY -m pip install numpy scipy einops tqdm matplotlib ftfy regex smplx huggingface_hub \
    "vector-quantize-pytorch==1.6.30" git+https://github.com/openai/CLIP.git
# The CUDA build last: the packages above may pull in the CPU build from PyPI. Pick the CUDA
# version your driver supports (nvidia-smi) from https://download.pytorch.org/whl/.
$PY -m pip install --force-reinstall --no-deps torch==2.14.1 \
    --index-url https://download.pytorch.org/whl/cu130
# The official checkpoints are on Google Drive (prepare/download_models.sh), which often refuses
# scripted downloads; this is a mirror of the same zip. torch.load reads only tensors and plain
# data by default (weights_only), so a checkpoint cannot run code.
if [ ! -d checkpoints/t2m/t2m_nlayer8_nhead6_ld384_ff1024_cdp0.1_rvq6ns ]; then
    mkdir -p checkpoints/t2m
    $PY -c "from huggingface_hub import hf_hub_download; import zipfile; zipfile.ZipFile(hf_hub_download('camenduru/MoMask', 'humanml3d_models.zip', local_dir='checkpoints')).extractall('checkpoints/t2m')"
    rm -f checkpoints/humanml3d_models.zip
fi
$PY -c "import torch; print('torch', torch.__version__, 'CUDA:', torch.cuda.is_available())"
echo "MoMask is ready in $TARGET"
