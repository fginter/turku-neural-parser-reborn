"""Hugging Face Space entry point: the demo lives in the package (udmono/demo.py); this file only starts it.
Configure the Space with variables (Settings -> Variables): UDMONO_MODELS (pack root: Hub repo id or URL; required),
UDMONO_PRELOAD (treebanks loaded at startup, e.g. "en_ewt fi_tdt"). See docs/DEPLOY.md."""
import os

from udmono.demo import main

main(["--host", "0.0.0.0", "--port", os.environ.get("PORT", "7860")])
