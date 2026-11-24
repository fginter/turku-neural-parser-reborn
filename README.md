# udmono: Turku Neural Parser Reborn

Raw text → CoNLL-U for Universal Dependencies treebanks: sentence splitting, tokenization, multiword-token
expansion, UPOS/XPOS/FEATS, lemmas and dependency trees. Models for all 188 UD 2.18 treebanks that have training
data. One XLM-R-large encoder shared by all treebanks; each treebank adds a small LoRA adapter pack (~180 MB).
Successor to the Turku Neural Parser. *(`udmono` is a working name.)*

```bash
pip install git+https://github.com/fginter/turku-neural-parser-reborn
echo "Tämä on testi. Toinen lause." | udmono parse --models <model root> -t fi_tdt
```

```python
from udmono import Pipeline
nlp = Pipeline("en_ewt", models="<model root>")
print(nlp("The parser was developed in Turku. It parses raw text.").conllu)
```

All the ways to run it (CLI, Python, web demo, Colab, container, Space): **[docs/QUICKSTART.md](docs/QUICKSTART.md)**.

## Results

Raw text in, official CoNLL 2018 scorer, paired bootstrap per treebank + Wilcoxon over treebanks:
- **vs Trankit-large, UD 2.5, 28 treebanks:** no significant loss on any tagging or parsing metric; LAS +0.88,
  Lemmas +1.32, BLEX +1.92 on average.
- **vs Stanza 1.15 treebank-matched models (transformer where Stanza has one), UD 2.18, all 188 treebanks**
  (Stanza covers 182):
  - LAS: 145 significant wins, 9 significant losses, mean +2.12 (+1.92 on the 89 treebanks where Stanza uses a
    transformer).
  - 7 of the 9 losses are known limitations:
    - Coptic (2 treebanks), a script XLM-R does not cover;
    - 5 treebanks with 18–31 training sentences, where Stanza's models cannot come from that train set alone
      (not comparable).
  - Without those 7: LAS +4.57, 2 significant losses (both under 1.1 LAS); Lemmas +1.72, better on 163/175.
  - Faster on GPU on 156/182 (median 1.7×).

Method, per-treebank tables and limitations: [docs/EVALUATION.md](docs/EVALUATION.md). The numbers can be
re-checked from the raw outputs with `tools/audit_eval.py` (`roihu/audit.sbatch`).

## Documentation

| | |
|---|---|
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | install and run: CLI, Python API, demo, Colab, container |
| [docs/TRAINING.md](docs/TRAINING.md) | train, evaluate and package models for a treebank |
| [docs/DEPLOY.md](docs/DEPLOY.md) | publish models (Hub, URL mirror), package (PyPI), demo (Space, Rahti) |
| [docs/PACKS.md](docs/PACKS.md) | model pack format, model sources (directory, Hub, URL), caching |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | the models as built |
| [docs/EVALUATION.md](docs/EVALUATION.md) | evaluation method and full results |
| [docs/REPRODUCE.md](docs/REPRODUCE.md) | building a whole release from a UD release (Roihu, Slurm) |
| [docs/BASELINES.md](docs/BASELINES.md) | baseline choices |
| [DESIGN.md](DESIGN.md), [STAGE2.md](STAGE2.md) | decisions, history, findings; raw-text design notes |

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
