# Deploying: models, package, demo

Five channels: the models on the **Hugging Face Hub** (default) and as a **URL mirror** (CSC Allas), the code on
**PyPI**, and the web demo as a **Hugging Face Space** and on **Rahti**. The public name is `udmono`
(package, CLI); the models go to the Hub repo `TurkuNLP/udmono-models` (`DEFAULT_MODELS` in `udmono/packs.py`;
not created yet).

## 0. A publishable root

```bash
sbatch roihu/publish_root.sbatch        # RELEASE=ud2.18-v1 NAME=... REPO=... to override
```

It writes `$BASE/publish/ud2.18-v1/`: the 188 packs, `catalog.json` with sizes and sha256 of every file, a model card
(`README.md`, per-treebank license and test scores) and a copy of the base encoder (`encoder/`), all world-readable.
Size ~35 GB. Both model channels below upload this directory unchanged, so they serve identical files.

## 1. Models on the Hugging Face Hub

```bash
pip install -U huggingface_hub hf_xet  # hf_xet: resumable upload in several commits (needed for a 35 GB folder)
hf auth login                      # a write token of an account in the org (older versions: huggingface-cli login)
python - <<'PY'
from huggingface_hub import HfApi
api, repo = HfApi(), "TurkuNLP/udmono-models"
api.create_repo(repo, repo_type="model", exist_ok=True)
api.upload_folder(repo_id=repo, repo_type="model", ignore_patterns=[".cache/**"],
                  folder_path="/scratch/project_2000539/filip/tnpp-reborn/publish/ud2.18-v1")
api.create_tag(repo, tag="ud2.18-v1", repo_type="model")   # the release = a tag; later releases add tags
PY
```

- The encoder copy in the repo is optional on the Hub (packs name `FacebookAI/xlm-roberta-large`, and without the
  copy it comes from that repo). Keeping it makes the models independent of that repo staying available.
- Licenses: the models are Apache-2.0 (card metadata `license: apache-2.0`; `LICENSE` is copied into the root).
  The card lists each training treebank's license (`meta.json`) and says that commercial users should establish
  that their use is compatible with it; some treebanks are non-commercial (CC BY-NC-SA).
- With `hf_xet` installed, `upload_folder` commits a large folder in several parts and resumes after an
  interruption: rerun the same call. (huggingface_hub 2 dropped `upload_large_folder`; without `hf_xet`,
  `upload_folder` makes one single commit.)
- Releases: `main` is the latest release and each release is a tag (`docs/PACKS.md`, "Hub repository"). For the
  next release, upload its root over `main` and delete pack folders it no longer has (they would stay listed in
  the repo, though not in its `catalog.json`), then tag it and move `DEFAULT_MODELS` in `udmono/packs.py` to the new
  tag in the next package release.
- Testing with a few packs first works the same way: upload a root with just those packs (its `catalog.json` lists
  only them) and tag only once the full set is up.

## 2. Models as a URL mirror (CSC Allas)

A static copy of the root on any web server works as a model source (`docs/PACKS.md`, "Sources"); a public Allas
bucket is the natural one at CSC, served at `https://a3s.fi/<bucket>/<path>`.

```bash
module load allas && allas-conf --mode s3cmd
s3cmd mb s3://udmono-models
s3cmd sync --acl-public $BASE/publish/ud2.18-v1/ s3://udmono-models/ud2.18-v1/
curl -sf https://a3s.fi/udmono-models/ud2.18-v1/catalog.json | head -c 200      # check
```

Users then set `UDMONO_MODELS=TurkuNLP/udmono-models,https://a3s.fi/udmono-models/ud2.18-v1`: Hub first, Allas
if the Hub fails. Once the URL is fixed it can go into `DEFAULT_MODELS`.
Never overwrite a published release path: the cache assumes packs under a URL do not change.

## 3. Package on PyPI

```bash
python -m pip install -U build twine
python -m build                                  # dist/udmono-<version>.tar.gz and .whl
python -m twine check dist/*
python -m twine upload --repository testpypi dist/*   # try first: pip install -i https://test.pypi.org/simple/ udmono
python -m twine upload dist/*
```

- Version: `udmono/__init__.py` (`__version__`). Tag the commit (`git tag -a v<version>`) and push the tag.
  First release: `0.1.0a1` (2026-11-24); first final release `0.1.0`. Pre-releases (`a`, `b`, `rc`) install only with `pip install --pre` or an
  exact pin. A version number can never be reused on PyPI, even after deleting it: retire old alphas by yanking.
- Build from the tag (`git archive v<version> | tar -x -C <dir>`, then `python -m build` there) so untracked files
  stay out of the sdist.
- `roihu/test_install.sbatch` builds the wheel and installs it in a clean venv: run it before uploading.
- Upload from a machine you keep your PyPI API token on (username `__token__`).

## 4. Web demo as a Hugging Face Space

```bash
python -c "from huggingface_hub import HfApi; HfApi().create_repo('TurkuNLP/udmono-demo', repo_type='space', space_sdk='gradio')"
git clone https://huggingface.co/spaces/TurkuNLP/udmono-demo && cd udmono-demo
cp <checkout>/space/{app.py,requirements.txt,README.md} . && git add . && git commit -m demo && git push
```

- Space settings → Variables: `UDMONO_MODELS` (the Hub repo, optionally with the Allas fallback),
  `UDMONO_PRELOAD` (e.g. `en_ewt fi_tdt`).
- Hardware: **ZeroGPU** (a GPU attached per request; needs a PRO or organization account) or **CPU basic** (free,
  16 GB RAM: fine for a few treebanks, ~1–3 s per paragraph).
- `requirements.txt` pins the PyPI release (`udmono[demo]==<version>`); bump it with each release.

## 5. Web demo on Rahti (CSC)

CPU container + persistent model cache + HTTPS route: `deploy/rahti/README.md`.
