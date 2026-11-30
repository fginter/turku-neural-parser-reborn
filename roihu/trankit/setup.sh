#!/bin/bash
# One-time: Trankit 1.1.2 in its own venv on the GPU side (module python-pytorch), WITHOUT Trankit's torch<=2.0.1 pin
# (no aarch64 CUDA build of torch 2.0.1 exists). Run from a normal shell on the GPU login node, not from inside
# another container:  bash roihu/trankit/setup.sh
# Validity of this setup is checked by roihu/trankit/smoke.sbatch (must reproduce Trankit's published fi_tdt numbers).
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
module load python-pytorch
python -m venv --system-site-packages $BASE/venv-trankit
source $BASE/venv-trankit/bin/activate
pip install -q trankit==1.1.2 --no-deps
pip install -q "adapters${ADAPTERS_VERSION:+==$ADAPTERS_VERSION}" langid==1.1.6 sacremoses sentencepiece protobuf
# transformers 4.x imports `kernels` if present; the module's copy needs a newer huggingface_hub than transformers 4.x
# allows, so shadow it in the venv with a version that works with the installed huggingface_hub
HFH=$(python -c "import importlib.metadata as m; print(m.version('huggingface_hub'))")
pip install -q kernels "huggingface_hub==$HFH"
# trankit's training pipeline imports AdamW from transformers (removed there); the same optimizer is in torch.
# Inference doesn't use it, but the import runs on `import trankit`.
TP=$(python -c "import importlib.util as u; print(u.find_spec('trankit').submodule_search_locations[0])")/tpipeline.py
sed -i 's/^from transformers import AdamW, get_linear_schedule_with_warmup\(\r\?\)$/from torch.optim import AdamW  # patched: removed from transformers\1\nfrom transformers import get_linear_schedule_with_warmup\1/' $TP  # CRLF source
python -c "import torch, transformers, adapters, trankit; print('torch', torch.__version__, '| transformers', transformers.__version__, '| adapters', adapters.__version__, '| trankit ok')"
