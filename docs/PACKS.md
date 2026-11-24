# Model packs: format and distribution

A **pack** is everything one treebank's models need on top of the shared base encoder. A **model root** is a
directory (local, or a Hugging Face Hub model repo) of packs plus a catalog. Code: `udmono/packs.py`.

## Layout

```
<root>/
  catalog.json
  fi_tdt/
    meta.json
    parser.safetensors    parser_config.json    vocabs.json
    seg.safetensors       seg_config.json
  en_ewt/
    …
```

- **Directory name = UD treebank code** (`fi_tdt`): the prefix of the treebank's `*-ud-train.conllu`.
  Treebanks are only ever named by this code. There are no language-code defaults yet (`fi` is rejected, with a
  list of the `fi_*` treebanks available).
- **`*.safetensors`:** the trained state dict as saved by training, fp32, keys unchanged:
  - `encoder.…lora_A/B.default.weight` are the LoRA weights;
  - everything else is heads (tagger, parser, char decoder, segmenter head).
  - Only trainable parameters are stored; the base encoder weights are not in a pack.
- **`parser_config.json` / `seg_config.json`:** the training configuration. `encoder` (HF id of the base model) and
  `lora_r` must agree across all packs loaded into one `Pipeline`. The other keys select model variants (e.g.
  `feats_mode`, `lemma_tags_after`), so old packs keep loading as the code evolves.
- **`vocabs.json`:** the parser's label sets (UPOS, XPOS, FEATS bundles, deprels, characters, decoder tags), which
  are treebank-specific.
- **`meta.json`:**

  ```json
  {"format": 1, "code": "fi_tdt", "language": "fi", "language_name": "Finnish", "treebank": "UD_Finnish-TDT",
   "ud_version": "2.18", "license": "CC BY-SA 4.0", "train_sentences": 12217,
   "dev_scores": {"parser": {"UPOS": …, "Lemmas": …, "LAS": …, …}, "segmenter": {"Tokens": …, "Sentences": …, "Words": …}}}
  ```

  - `license` is the training treebank's license, copied from its README. The models themselves are Apache-2.0
    (README, "License"); this field is there so users can check the data license, e.g. before commercial use.
  - `dev_scores`: the selected checkpoints' dev scores. The parser's are on gold tokens, the segmenter's on raw
    dev text.
- **`catalog.json`:** `{"format": 1, "treebanks": {code: {language, language_name, treebank, ud_version, license,
  train_sentences}}}`.
  - Written by `python -m udmono.packs catalog ROOT`.
  - A local root without one works too: the catalog is then built from the packs present, so copying a few pack
    directories is enough.

## Loading

```python
nlp = Pipeline(["fi_tdt", "en_ewt"], models="ROOT")   # or models="org/repo" on the Hub
```

1. **Catalog.** Read `catalog.json`. From the Hub only that file is downloaded at first, then each pack when it
   is first used (`huggingface_hub.snapshot_download` with `allow_patterns`, so it is cached).
2. **Base encoder.** Loaded once from the HF Hub cache (`encoder` in the config).
3. **Adapters.** Every (treebank, stage) becomes a named peft adapter, `fi_tdt__parse` and `fi_tdt__seg`. The
   first adapter resolves peft's `all-linear` target set; later adapters reuse that resolved module list.
4. **Heads.** Each treebank's heads are separate small modules that point at the shared encoder.
5. **Switching.** Before each stage the right adapter is activated. Nothing is copied or reloaded.

## Exporting

From training run directories (`<code>_<tag>_parser/` with `model.pt`, `config.json`, `vocabs.json`,
`scores.json`; `<code>_<tag>_seg/` with `seg.pt`, `seg_config.json`, `seg_scores.json`):

```bash
python -m udmono.packs export --parser RUN_parser --seg RUN_seg --ud-dir UD_Finnish-TDT --ud-version 2.18 --out ROOT
python -m udmono.packs catalog ROOT
# a whole build:
bash tools/export_packs.sh roihu/release218.txt r218 $BASE/packs/r218 $BASE/data/ud-2.18/prep
```

Use the `--ud-dir` the model was trained on. It supplies the code, language, license and train size; with
`prep/`, a carved dev split is reflected in `train_sentences`.

## Sources: Hub, URL, local

`--models` / `models=` / `$UDMONO_MODELS` names a root of one of three kinds (`udmono/packs.py`, "sources"). With
none of them set, the default is `DEFAULT_MODELS` in `packs.py`, the Hub repo `TurkuNLP/udmono-models` (not created
yet). Packs are fetched per treebank on first use and cached; nothing has to be set up beforehand:

| Root | Example | How files are obtained |
|---|---|---|
| local directory | `packs/ud218` | read in place; `catalog.json` optional |
| Hugging Face Hub model repo | `TurkuNLP/udmono-models[@ud2.18-v1]` | `huggingface_hub`, cache `$UDMONO_CACHE/hub` |
| URL of a static copy of a root | `https://a3s.fi/udmono-models/ud2.18-v1` | plain HTTPS (stdlib), cache `$UDMONO_CACHE/url` |

- **Cache:** `$UDMONO_CACHE`, default `~/.cache/udmono` (or `$XDG_CACHE_HOME/udmono`). Each download prints its
  source and destination to stderr. The base encoder from the Hub stays in the Hugging Face cache (`$HF_HOME`).
- **Fallback:** several roots separated by commas are tried in order, e.g.
  `UDMONO_MODELS=TurkuNLP/udmono-models,https://a3s.fi/udmono-models/ud2.18-v1`. The first root whose catalog can be read is
  used for the whole session.
- **URL roots need `catalog.json` written with `--checksums`.** It lists every file of every pack with its size and
  sha256, because a static server has no directory listing. Downloads are verified, written to a temporary name and
  renamed, so an interrupted download is never mistaken for a complete one. Without `files` in the catalog the fixed
  pack file names are tried.
- **The catalog is refreshed on each start; packs are not.** A URL root should therefore be immutable: put the
  release in the path (`…/ud218-v1`). If the server is down, the cached catalog is used.
- **Base encoder.** Packs name it by HF id (`FacebookAI/xlm-roberta-large`). A root may hold its own copy in
  `ROOT/encoder/` (`python -m udmono.packs add-encoder ROOT`, 2.2 GB). It is used instead of the Hub, so a URL or
  local root with an encoder copy needs no Hugging Face access at all.
- **Offline use:** `udmono download fi_tdt en_ewt` fetches the packs and the base encoder; afterwards set
  `HF_HUB_OFFLINE=1` (Hub roots) or point `--models` at the cache.

### Publishing a URL root (e.g. CSC Allas)

```bash
ROOT=$BASE/packs/ud218
python -m udmono.packs add-encoder $ROOT                 # optional: Hub-free root
python -m udmono.packs catalog $ROOT --checksums         # reads every file (~33 GB): run it in a Slurm job
# upload the directory as is, e.g. to a public Allas bucket (served as https://a3s.fi/<bucket>/<path>):
module load allas && allas-conf --mode s3cmd
s3cmd sync --acl-public $ROOT/ s3://udmono/ud218-v1/
```

## Hub repository

- One model repo with the layout above, plus a README model card generated by `tools/model_card.py ROOT --name …
  --repo … --runs … --ud …`. The card lists each treebank's license and test scores, and states that every pack needs
  `FacebookAI/xlm-roberta-large`. Upload: `docs/DEPLOY.md`.
- Versioning: one repo, one git tag per release (`ud2.18-v1`; `ud2.18-v2` for a retrained 2.18 set, `ud2.19-v1`
  for the next UD release). `main` always holds the newest release ("latest"); older releases stay available under
  their tags. A source names a revision with `@`: `TurkuNLP/udmono-models@ud2.18-v1` (a tag, branch or commit);
  without `@` it is `main`. Each package release pins its default to one tag (`DEFAULT_MODELS`), so a given udmono
  version always gives the same models; a new UD release comes with a package release that moves the pin.
  `meta.json` records the UD version of each pack.
- It is the default source (`DEFAULT_MODELS` in `packs.py`; not created yet); override with `--models` or `$UDMONO_MODELS`.
