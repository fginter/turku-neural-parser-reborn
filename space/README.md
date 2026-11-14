---
title: UD parser demo
sdk: gradio
app_file: app.py
pinned: false
---

# Web demo

Raw text → CoNLL-U and dependency trees. The same `app.py` runs on a laptop and as a Hugging Face Space (ZeroGPU).

## On a laptop

```bash
# 1. code (repository root) + demo extra, in a fresh venv
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu   # Linux without a GPU: skips GBs of CUDA libs
pip install -e '.[demo]'

# 2. packs: copy a few treebanks from Roihu (each ~180 MB; the base encoder, 2.2 GB, comes from the HF Hub on first run)
mkdir -p packs
rsync -a roihu:/scratch/project_2000539/filip/tnpp-reborn/packs/ud218/{fi_tdt,en_ewt,fr_gsd} packs/

# 3. run, then open http://localhost:7860
python space/app.py --models packs --preload fi_tdt
```

`--device cpu` is the default without CUDA (`--device mps` on Apple silicon is untested). Only treebanks present in
`--models` are listed. `--host 0.0.0.0` serves on the local network.
