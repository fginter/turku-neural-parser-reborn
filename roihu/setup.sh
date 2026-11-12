#!/bin/bash
# One-time setup on a Roihu login node: venv on top of the python-pytorch module + UD 2.5 data.
set -euo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
mkdir -p $BASE/data
module load python-pytorch
python -m venv --system-site-packages $BASE/venv
source $BASE/venv/bin/activate
pip install -q -U "transformers>=4.48" peft tokenizers safetensors
python -c "import torch, transformers, peft; print('torch', torch.__version__, 'transformers', transformers.__version__, 'peft', peft.__version__)"
cd $BASE/data
UD_TAG=${UD_TAG:-r2.5}
for tb in UD_Finnish-TDT UD_English-EWT UD_French-GSD; do
  [ -d $tb ] || git clone -q --depth 1 --branch $UD_TAG https://github.com/UniversalDependencies/$tb.git $tb
done
ls $BASE/data/*/*.conllu
