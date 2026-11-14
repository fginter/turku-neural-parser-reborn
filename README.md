# udmono — stage 1

One monolithic UD model: encoder (+LoRA) → MWT detection/expansion → tagger (UPOS, XPOS, factored FEATS)
→ biaffine parser (Chu–Liu–Edmonds, single root) → seq2seq lemmatizer with copy.
Stage 1 = sentence level, **gold tokens** (forms + SpaceAfter from the input CoNLL-U); everything
else, including multiword-token expansion, is predicted. Deps: `transformers>=5` (also at runtime) + `peft`.

## Roihu

```bash
cd /path/to/udmono            # this directory
bash roihu/setup.sh           # once, on a login node: venv over python-pytorch + UD 2.5 (fi_tdt, en_ewt, fr_gsd)
mkdir -p logs
sbatch roihu/train.sbatch     # array 1-3 = TDT, EWT, GSD; mmBERT-base, LoRA r=32
# variants: ENCODER=FacebookAI/xlm-roberta-large sbatch --export=ALL roihu/train.sbatch
#           sbatch roihu/train.sbatch --lora-r 0      # full fine-tuning
```

Outputs in `$BASE/runs/<encoder>/<treebank>/`: `train.log`, best checkpoint (`model.pt` = LoRA + heads
only, `config.json`, `vocabs.json`), `dev/test.pred.conllu`, `scores.json` (official CoNLL 2018 eval, vendored).

Predict: `python -m udmono.predict --model RUNDIR --input x.conllu --output y.conllu [--eval]`

## Design notes

- **Subwords ↔ tokens:** the sentence text is rebuilt from tokens + SpaceAfter and tokenized once; subwords
  map to tokens by character overlap, so tokenizer boundaries never have to match UD's. Token vector = mean of
  overlapping subwords from a learned scalar mix of all layers. Junk guard: max 16 subwords per token
  (the first 15 plus the last). Sequences longer than `--max-len` are encoded in chunks (no overlap yet; that's stage 2).
- **Words:** word vector = token vector + "part k of MWT" embedding. MWT expansion is done by the same
  char decoder as lemmatization, with a task token.
- **Lemmatizer** (`decoder.py`): GRU pointer-generator with three-way output: generate | copy | copy-lowercased.
  The lowercase-copy channel replaces a separate casing head (e.g. it lowercases Greek capitals never seen in training).
  Conditioning is optional per example: `[task] [UPOS] [Feat=Val]… chars` + word vector or learned null.
  Training randomly drops tags/vector and mixes predicted/gold tags, so all modes work at inference.
  `--lexicon file.tsv` (form, lemma, upos, feats) adds context-free examples to every step
  (decoder only, no encoder cost). Standalone: `model.lemmatize_words([(form, upos|None, feats|None)])`.
- **Training:** AdamW, LoRA lr 5e-4 (3e-5 if full FT), heads 1e-3, 5% warmup + linear decay,
  steps = 25·√(train words), clipped to [2000, 20000]; equal loss weights; dev eval with the official script;
  selection on mean(LAS, MLAS, BLEX); non-finite losses are skipped (abort after 50).

## Tested (CPU, tiny random ModernBERT)
CLE matches brute force on 400 random graphs; overfitting 50 GSD sentences reaches Words 99.9 / Lemmas 99.4 /
LAS 92 in 300 steps; LoRA, chunking, lexicon, junk-guard and standalone-lemmatizer paths all run.
Not run: a real encoder (the sandbox couldn't reach the HF Hub), and the GPU path.

## Gate
Compare `scores.json` (test) with Trankit's published UD 2.5 numbers (Trankit-base = XLM-R-base) for the same treebanks.
Note: Trankit's headline numbers are from raw text; with gold tokens we should be clearly above them.
