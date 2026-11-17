# udmono

Raw text → CoNLL-U for Universal Dependencies treebanks: sentence splitting, tokenization, multiword-token
expansion, UPOS/XPOS/FEATS, lemmas and dependency trees. One XLM-R-large encoder shared by all treebanks; each
treebank adds a small LoRA adapter pack (~170 MB). Successor to the Turku Neural Parser. *(`udmono` is a working name.)*

Results (raw text, official CoNLL 2018 scorer, paired bootstrap per treebank + Wilcoxon over treebanks):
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
  - See `docs/EVALUATION.md`.

Documentation:
- `docs/ARCHITECTURE.md`: the models as built.
- `docs/PACKS.md`: model pack format and distribution.
- `docs/EVALUATION.md`: method and full results.
- `docs/REPRODUCE.md`: building a release from a UD release.
- `DESIGN.md`: decisions, history and findings.
- `STAGE2.md`: raw-text design notes.
- `docs/BASELINES.md`: baseline choices.

## Install

```bash
pip install -e .                 # torch, transformers>=5, peft, safetensors, huggingface_hub
# Linux without a GPU: first  pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Use

Models are referred to by UD treebank code (`fi_tdt`, `en_ewt`, …). `--models` / `models=` is a local pack
directory or a Hugging Face Hub repo (default `$UDMONO_MODELS`).

```bash
udmono list --models packs
udmono parse --models packs -t fi_tdt input.txt -o output.conllu
udmono parse --models packs -t en_ewt -f conllu --keep misc,words < in.conllu > out.conllu
```
Input formats (`-f`): `text` (default; sentences and tokens predicted), `sentences` (one per line), `tokenized`
(one sentence per line, space-separated tokens), `conllu` (tokens taken from the input).

```python
from udmono import Pipeline
nlp = Pipeline(["fi_tdt", "en_ewt"], models="packs")     # one shared encoder in memory
doc = nlp("Tämä on lause. Toinen lause.", treebank="fi_tdt")
print(doc.conllu)
for s in doc:
    for w in s.words:
        print(w.form, w.lemma, w.upos, w.head, w.deprel)
nlp.parse_conllu(open("in.conllu").read(), keep=("misc",), treebank="en_ewt")
```

Web demo (local, http://localhost:7860; also the HF Space): `pip install -e '.[demo]'` and
`python space/app.py --models packs`. See `space/README.md`.

## Training and evaluation on Roihu (CSC)

`bash roihu/setup.sh` once (venv over `module load python-pytorch`). Training is by Slurm arrays over a treebank
list: segmenter (`udmono.seg_train`), parser (`udmono.train`), then raw-text evaluation (`udmono.pipeline`);
see `roihu/ud218_{seg,parse,raw}.sbatch`. Runs go to `$BASE/runs/xlm-roberta-large/<code>_<tag>_{seg,parser,raw}`.
Export runs as packs: `bash tools/export_packs.sh` (UD 2.18 build → `$BASE/packs/ud218`) or
`python -m udmono.packs export --parser RUN --seg RUN --ud-dir UD_X-Y --ud-version 2.18 --out ROOT`.
Tests: `python tests/test_mst.py`, `tests/run_tests.sh <UD_French-GSD dir>` (overfit), `roihu/test_packs.sbatch`.
