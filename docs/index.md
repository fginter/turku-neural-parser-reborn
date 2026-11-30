---
title: Home
nav_order: 1
permalink: /
---

# udmono: Turku Neural Parser Reborn
{: .fs-9 }

Raw text in, CoNLL-U out, for all 188 Universal Dependencies 2.18 treebanks that have training data.
{: .fs-6 .fw-300 }

[Quickstart](QUICKSTART.md){: .btn .btn-primary .mr-2 } [Results for every treebank](RESULTS.md){: .btn .mr-2 }
[GitHub](https://github.com/fginter/turku-neural-parser-reborn){: .btn }

---

One model per treebank does everything: sentence splitting, tokenization, multiword-token expansion,
UPOS/XPOS/FEATS, lemmas and dependency trees. All treebanks share one XLM-R-large encoder; each adds a small
LoRA adapter pack (~180 MB) that downloads on first use. It succeeds the Turku Neural Parser.

## Install

First PyTorch, if you do not have it already (Colab has it). Pick one:

```bash
pip install torch                                                    # with a GPU
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU only (skips ~3 GB of CUDA libraries)
```

Then udmono:

```bash
pip install udmono
```

On CSC's Roihu, take torch from the `python-pytorch` module instead: see the [Quickstart](QUICKSTART.md).

## Use

```bash
echo "Tämä on testi. Toinen lause." | udmono parse -t fi_tdt
udmono parse -t en_ewt book.txt -o book.conllu            # files of any size, streamed
udmono list                                               # all treebanks
```

```python
from udmono import Pipeline
nlp = Pipeline("en_ewt")
print(nlp("The parser was developed in Turku. It parses raw text.").conllu)
```

There is also a web demo (`pip install 'udmono[demo]'`, then `udmono demo`), a Colab notebook and a container:
all in the [Quickstart](QUICKSTART.md).

## Results

UD 2.18 test sets, raw text in (the parser does its own sentence splitting and tokenization), official CoNLL 2018
scorer, F1 averaged over all 188 treebanks:

| Tokens | Sentences | UPOS | UFeats | Lemmas | UAS | LAS | MLAS | BLEX |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 99.53 | 91.05 | 93.12 | 89.23 | 92.68 | 84.30 | 79.82 | 68.13 | 72.79 |

Every treebank: [Results](RESULTS.md), or the [searchable, sortable table](results.html).
How this compares with Stanza on the same data: [Comparison with Stanza](internal/COMPARISON.md).

## Documentation

| | |
|:--|:--|
| [Quickstart](QUICKSTART.md) | install and run: CLI, Python API, web demo, Colab, container |
| [Results](RESULTS.md) | test scores for every treebank |
| [Model packs](PACKS.md) | pack format, model sources (Hub, directory, URL), caching, offline use |
| [Training](TRAINING.md) | train, evaluate and package models for a treebank |
| [Architecture](ARCHITECTURE.md) | the models as built |
| [Deploying](DEPLOY.md) | publishing models, the package and the demo |
| [Reproducing a release](REPRODUCE.md) | building a whole release from a UD release |

## License

Code and models: Apache-2.0. The models are trained on UD treebanks, which have their own licenses; check the
training treebank's license (`udmono list` shows it) before commercial use.
