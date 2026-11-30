# udmono: Turku Neural Parser Reborn

** Note: This is beta-pre-release parser, not yet 100% ready for prime-time **

Raw text → CoNLL-U for Universal Dependencies treebanks: sentence splitting, tokenization, multiword-token
expansion, UPOS/XPOS/FEATS, lemmas and dependency trees. Models for all 188 UD 2.18 treebanks that have training
data. One XLM-R-large encoder shared by all treebanks; each treebank adds a small LoRA adapter pack (~180 MB).
Successor to the Turku Neural Parser.

**First install PyTorch** (skip if you already have it, e.g. on Colab). Pick one:

```bash
pip install torch                                                    # with a GPU
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only (skips ~3 GB of CUDA libraries)
```

On CSC Roihu, use the module instead: see [docs/QUICKSTART.md](docs/QUICKSTART.md#1-install).

**Then udmono:**

```bash
pip install udmono
echo "Tämä on testi. Toinen lause." | udmono parse -t fi_tdt
```

```python
from udmono import Pipeline
nlp = Pipeline("en_ewt")
print(nlp("The parser was developed in Turku. It parses raw text.").conllu)
```

Models download automatically on first use and are cached in `~/.cache/udmono`. All the ways to run it (CLI,
Python, web demo, Colab, container, Space): **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

## Results

UD 2.18 test sets, raw text in (the parser does its own sentence splitting and tokenization), official CoNLL 2018
scorer, F1 averaged over all 188 treebanks:

| Tokens | Sentences | UPOS | UFeats | Lemmas | UAS | LAS | MLAS | BLEX |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 99.53 | 91.05 | 93.12 | 89.23 | 92.68 | 84.30 | 79.82 | 68.13 | 72.79 |

Every treebank, with its training size: **[docs/RESULTS.md](docs/RESULTS.md)**.

## Documentation

| | |
|---|---|
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | install and run: CLI, Python API, demo, Colab, container |
| [docs/TRAINING.md](docs/TRAINING.md) | train, evaluate and package models for a treebank |
| [docs/DEPLOY.md](docs/DEPLOY.md) | publish models (Hub, URL mirror), package (PyPI), demo (Space, Rahti) |
| [docs/PACKS.md](docs/PACKS.md) | model pack format, model sources (directory, Hub, URL), caching |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the models as built |
| [docs/RESULTS.md](docs/RESULTS.md) | test scores for every treebank |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | building a whole release from a UD release (Roihu, Slurm) |
| [DESIGN.md](DESIGN.md) | design decisions, history, findings |

## Code map

| | |
|---|---|
| `udmono/api.py`, `cli.py` | Python API (`Pipeline`) and the `udmono` command |
| `udmono/packs.py` | model packs: sources, download, shared encoder with one adapter per treebank, export |
| `udmono/segment.py`, `rawtext.py` | segmenter: raw text → sentences and tokens |
| `udmono/model.py`, `decoder.py`, `mst.py` | parser: MWT, tags, lemmas, trees |
| `udmono/formats.py`, `conllu.py` | input formats, metadata, CoNLL-U reading/writing |
| `udmono/train.py`, `seg_train.py`, `pipeline.py` | training and raw-text evaluation from run directories |
| `udmono/demo.py`, `render.py` | web demo |
| `tests/` | unit tests (no models needed: `test_mst`, `test_conllu`, `test_sources`) and model tests |
| `roihu/`, `tools/` | Slurm jobs (CSC Roihu) and evaluation tools |

License: The code and the trained models are released under the Apache License 2.0. Our position is that a trained model
does not inherit the license of its training data. The UD treebanks themselves come under various licenses, some
of them non-commercial (CC BY-NC-*); `udmono list` shows each treebank's license. If you use the models
commercially, establish for yourself that your use is compatible with the license of the treebank the model was
trained on.
