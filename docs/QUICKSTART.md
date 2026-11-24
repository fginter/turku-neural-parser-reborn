# Ways to run it (TL;DR)

Raw text in, CoNLL-U out: sentences, tokens, multiword tokens, UPOS/XPOS/FEATS, lemmas, dependency trees.
Pick a treebank by its UD code (`fi_tdt`, `en_ewt`, …; `udmono list` shows them all).

**Models.** Each treebank has a model pack (~180 MB); all packs share one base encoder
(`FacebookAI/xlm-roberta-large`, 2.2 GB). Both are downloaded automatically the first time you use a treebank and
cached, so you need not set anything:
- Packs come from the default source, the Hugging Face Hub repo `TurkuNLP/udmono-models`, and are cached in
  `~/.cache/udmono` (`$UDMONO_CACHE`, or `$XDG_CACHE_HOME/udmono`), whatever their source. The encoder goes to the
  Hugging Face cache (`~/.cache/huggingface`, or `$HF_HOME`), shared with other transformers use. Each download
  prints one line to stderr saying where it goes.
- `udmono download fi_tdt en_ewt` fetches packs and the encoder ahead of time; after that, `HF_HUB_OFFLINE=1` runs
  without network access.
- A Hub source can name a release: `TurkuNLP/udmono-models@ud2.18-v1` (`docs/PACKS.md`, "Hub repository").
- To use other models, set `--models` (or `models=` in Python, or `$UDMONO_MODELS`) to a local directory, a Hub
  repo or a URL; several, comma-separated, are tried in order (`docs/PACKS.md`, "Sources").

**Until the models are published** (the default repo does not exist yet), you do have to set the source:
- on Roihu (CSC): `export UDMONO_MODELS=/scratch/project_2000539/filip/tnpp-reborn/packs/r218` (all 188 treebanks);
- elsewhere: copy a few treebank directories from there into a directory of your own and set `UDMONO_MODELS` to it.
  The encoder still comes from the Hub on first use.

The examples below set it once with `export UDMONO_MODELS=...`; once the models are published, leave it unset.

## 1. Install

```bash
pip install git+https://github.com/fginter/turku-neural-parser-reborn      # or: pip install -e <checkout>
# Linux without a GPU: first  pip install torch --index-url https://download.pytorch.org/whl/cpu  (skips ~3 GB of CUDA)
# web demo too:  pip install 'udmono[demo] @ git+https://github.com/fginter/turku-neural-parser-reborn'
```

Python ≥ 3.10. A GPU helps (2–5k tokens/s on a GH200) but is not needed (8 CPU threads: 130–220 tokens/s).

On **Roihu**: `module load python-pytorch`, then `python -m venv --system-site-packages venv && source
venv/bin/activate` and the `pip install` above (torch comes from the module). Use a GPU node via Slurm for big
jobs; a login node is fine for a few sentences. Keep `--system-site-packages`: without it pip installs its own torch, whose cuDNN
does not load inside the module's container, and every GPU parse fails with `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`.

## 2. Command line

```bash
export UDMONO_MODELS=/scratch/project_2000539/filip/tnpp-reborn/packs/r218
echo "Tämä on testi. Toinen lause." | udmono parse -t fi_tdt            # stdin -> stdout
udmono parse -t en_ewt input.txt -o output.conllu -v                    # -v: counts and speed to stderr
udmono parse -t en_ewt -f sentences lines.txt                           # one sentence per line
udmono parse -t en_ewt -f tokenized tokens.txt                          # one sentence per line, space-separated tokens
udmono parse -t en_ewt -f conllu --keep misc,upos in.conllu             # re-annotate CoNLL-U, keep chosen columns
udmono parse -t fi_tdt test.txt -o out.conllu --gold test.conllu        # also score with the official CoNLL 2018 script
udmono list                                                             # available treebanks, license, train size
udmono download fi_tdt en_ewt                                           # fetch ahead (then works offline)
```

- In `text` input, blank lines are paragraph breaks (`# newpar`); with `--comment-lines`, lines starting with `# `
  are copied as metadata onto the next sentence.
- The output is byte-faithful: `# text` and token forms are exactly the input characters.
- Invalid UTF-8 stops with the byte offset; `--encoding-errors replace` substitutes U+FFFD instead.
- `--device cpu` forces CPU; `--batch-size` trades memory for speed (default 64).

## 3. Python

```python
from udmono import Pipeline
nlp = Pipeline(["fi_tdt", "en_ewt"])               # models: models="...", else $UDMONO_MODELS, else the default; one shared encoder
doc = nlp("Tämä on lause. Toinen lause.", treebank="fi_tdt")
print(doc.conllu)                                  # the whole document as CoNLL-U
for sent in doc:
    for w in sent.words:
        print(w.form, w.lemma, w.upos, w.feats, w.head, w.deprel)

nlp.parse_sentences(["One sentence.", "Another one"], treebank="en_ewt")
nlp.parse_tokenized([["Already", "tokenized", "."]], treebank="en_ewt")
nlp.parse_conllu(open("in.conllu").read(), keep=("misc", "upos"), treebank="en_ewt")
nlp.unload("en_ewt")                               # free memory in long-running services
```

Memory: ~2.5 GB for the shared encoder + ~0.2 GB per loaded treebank (10 treebanks: 3.8 GB GPU). Treebanks
load on first use.

## 4. Web demo

```bash
pip install 'udmono[demo] @ git+https://github.com/fginter/turku-neural-parser-reborn'
udmono demo --preload fi_tdt                       # http://localhost:7860
udmono demo --share                                # temporary public *.gradio.live link
udmono demo --host 0.0.0.0 --port 8080             # serve on the network
```

Trees, CoNLL-U and a download button. `--max-loaded N` (default 8) bounds how many treebanks stay in memory.

## 5. Google Colab

Open `notebooks/colab_quickstart.ipynb` in Colab (File → Upload notebook, or from GitHub). Runtime → Change
runtime type → GPU. The free T4 has no bf16, so it runs in fp32: correct, somewhat slower; scores may differ
from the published ones in rare near-ties. The notebook installs the package, parses text, and can start the web
demo with a public link.

## 6. Container (Docker / Podman, also Rahti)

```bash
docker build -f deploy/rahti/Dockerfile -t udmono-demo .
docker run --rm -p 7860:7860 -v udmono-cache:/cache -e UDMONO_MODELS=<root> udmono-demo     # the web demo, CPU
docker run --rm -i -v udmono-cache:/cache -e UDMONO_MODELS=<root> udmono-demo udmono parse -t fi_tdt < in.txt
```

The image holds no models; they are cached in the `/cache` volume. Rahti deployment: `deploy/rahti/README.md`.

## 7. Hugging Face Space

The online demo runs the same app on HF Spaces (`space/`); deploying it: `docs/DEPLOY.md`.

## Trying it out: what to report

When testing, these are the most useful things to send back:
- the exact command or code, the treebank, and the full error message;
- inputs where the output looks wrong: sentence splitting, tokenization, lemmas, trees (with the CoNLL-U);
- speed and memory on your machine (`-v` prints chars, tokens and tokens/s);
- anything in these docs that was unclear or did not work as written.
