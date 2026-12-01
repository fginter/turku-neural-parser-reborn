# Training models for a treebank

Everything needed to train the two models of one treebank (segmenter + parser), evaluate them on raw text, and turn
them into a pack that `udmono parse` and the Python API can use. Building all 188 treebanks of a UD release on
Roihu is in `docs/REPRODUCE.md`.

## What you need

- **A GPU with bf16** (compute capability ≥ 8: A100, H100, GH200, RTX 30xx/40xx) and ~40 GB of GPU memory for
  XLM-R-large with the default batch sizes. Older GPUs train in fp32 (`udmono/precision.py`): slower, more memory.
  CPU training is possible but impractically slow.
- **The package installed from a checkout** (training code is part of the package, but you will want the tools):
  `git clone … && cd … && pip install -e .`
- **A UD treebank directory** with `<code>-ud-train.conllu`, `<code>-ud-dev.conllu`, and the raw text of each
  split, `<code>-ud-train.txt` / `<code>-ud-dev.txt` (and `-test.txt` for raw-text evaluation). UD releases ship
  the `.txt` files. If yours lacks them, make them with UD's `conllu_to_text.pl` (UniversalDependencies/tools):
  the segmenter learns from the alignment of the `.txt` to the `.conllu`, so the text must be what the treebank's
  tokens were cut from.
- **No dev split?** `python3 tools/carve_dev.py SRC OUT` makes a copy of a UD release where every treebank with
  train but no dev gets a dev split carved from train (every k-th document, ~10%, ≤ 1000 sentences). Dev is used
  only to pick the best checkpoint; never put test there.

## Train, evaluate, export

```bash
TB=UD_Finnish-TDT; C=fi_tdt; ENC=FacebookAI/xlm-roberta-large
# 1. segmenter: sentence and token boundaries from raw text (~10-15 min on a GH200)
python -m udmono.seg_train --encoder $ENC --train $TB/$C-ud-train.conllu --dev $TB/$C-ud-dev.conllu \
  --out runs/${C}_seg
# 2. parser: MWT, tags, features, lemmas, trees on gold tokens (~10 min to ~2 h, scales with treebank size)
python -m udmono.train --encoder $ENC --train $TB/$C-ud-train.conllu --dev $TB/$C-ud-dev.conllu \
  --out runs/${C}_parser
# 3. raw-text evaluation with the official CoNLL 2018 scorer (prints "RAW Tokens=… LAS=…" to stderr)
python -m udmono.pipeline --seg runs/${C}_seg --parser runs/${C}_parser \
  --input $TB/$C-ud-test.txt --output runs/${C}_test.conllu --gold $TB/$C-ud-test.conllu
# 4. pack, then use it like any released model
python -m udmono.packs export --parser runs/${C}_parser --seg runs/${C}_seg --ud-dir $TB --ud-version 2.18 --out packs
udmono parse --models packs -t $C input.txt
```

Measured on one GH200 (release build): fi_tdt 12k sentences, segmenter 12 min + parser 54 min; cs_pdtc 171k
sentences, 12 min + 1 h 44 min; kk_ktb 28 sentences, 10 min + 9 min.

## What the training does (and what not to change)

The recipe is frozen (`DESIGN.md`, "Training recipe"): every released model was trained with the defaults, and
results across treebanks are comparable because of that. The options exist for development, not for tuning.

- **Parser** (`udmono/train.py`): LoRA r=32 on all linear layers of the encoder, plus task heads. Training length
  scales with the data: 25·√(train words) steps, clipped to [2000, 20000]. Every ~5% of training it parses dev,
  scores it with the official script, and keeps the checkpoint with the best mean of LAS, MLAS and BLEX (EMA
  weights). Casing augmentation (`--case-aug`, default 0.1): a tenth of the training sentences are seen in ALL CAPS,
  Title Case or lowercase with the gold annotation unchanged, so that shouting or headline casing does not change the
  lemmas and tags; it switches itself off for treebanks whose lemmas copy the form's casing (`udmono/caseaug.py`).
  `--test` is for development only: the release build never passes it (test is parsed only by step 3).
- **Segmenter** (`udmono/seg_train.py`): 3000 steps over random windows of the training text, with noise
  (re-wrapped lines, lowercased sentence starts, case changes; dropped sentence-final punctuation only where the
  treebank itself often has unpunctuated sentence ends). Best checkpoint by mean of dev Tokens and Sentences F1.
- **Output of a run:** `model.pt` / `seg.pt` (only the trained weights: LoRA + heads, ~100 / ~75 MB),
  `config.json`, `vocabs.json` (treebank label sets), `train.log` / `seg_train.log` (every evaluation), and
  `scores.json` (dev scores of the selected checkpoint).
- **Seeds:** `--seed` (default 1) fixes data order and initialization. GPU kernels are not bit-deterministic, so a
  rerun can differ slightly.

## Checks before trusting a new model

- The dev scores in `train.log` should rise and flatten; the last `EVAL-EMA` lines show where.
- Step 3 prints raw-text test scores. Compare them with the published numbers (`docs/RESULTS.md`) only for the
  same UD version.
- Code changes to training must pass `python tests/test_mst.py` and the overfit test
  `tests/run_tests.sh <UD_French-GSD dir>` (near 100% on 50 training sentences); on Roihu `roihu/gate.sbatch` runs
  these and more.

## On Roihu (CSC)

`roihu/release218.sbatch` runs steps 1–3 for one treebank per Slurm array task (list in `roihu/release218.txt`);
`tools/export_packs.sh` does step 4 for a whole build. Setup and the full procedure: `docs/REPRODUCE.md`.
