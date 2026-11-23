---
title: UD parser demo
sdk: gradio
app_file: app.py
pinned: false
---

# Web demo (Hugging Face Space)

This directory is the content of the Hugging Face Space repository. The demo itself is `udmono/demo.py` in the
package, so the same app also runs on a laptop (`udmono demo`), in Colab (`udmono demo --share`) and on Rahti
(`deploy/rahti/`).

- `app.py` starts the demo; `requirements.txt` installs the package with the `demo` extra.
- Space variables: `UDMONO_MODELS` (model root: Hub repo id or URL, required) and `UDMONO_PRELOAD` (treebanks to load
  at startup, optional).
- Hardware: ZeroGPU (a GPU is attached per request), or CPU basic (works, ~10× slower per request).

How to create and update the Space: `docs/DEPLOY.md`.
