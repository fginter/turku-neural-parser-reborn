# udmono design decisions (Nov 2026)

## Goal and scope
- Infrastructure: a maintained, permissively licensed, pip-installable, GPU-local raw-text → CoNLL-U parser.
  Motivation: Turku neural parser retired, Trankit unmaintained, Stanza still a BiLSTM-era design,
  UDPipe 2 models non-commercial (CC BY-NC-SA) and mostly used as a web service.
- Target: ≥ Trankit on almost everything. Parsing accuracy is near ceiling, so no LAS race and no ablation program.

## Architecture
> Original plan, kept for the record. The system as built differs: XLM-R-large (chosen over mmBERT-base in the
> encoder comparison), whole-bundle FEATS, chars-then-tags lemma input. The current description is `docs/ARCHITECTURE.md`.

- **Encoder:** mmBERT-base (ModernBERT architecture; 1833 languages, 8k context, MIT). Fallback if the gate
  fails: XLM-R-large (Trankit-large's encoder). Nobody has published an mmBERT vs XLM-R comparison on UD,
  so that's one decision gate, not a study. Per-language LoRA plus per-language heads on one shared base;
  label sets (XPOS, FEATS, deprel subtypes) are treebank-specific.
- **Subwords vs UD tokens vs UD words:** subwords are internal only. The text is tokenized once; subwords map
  to UD tokens by character overlap. Token vector = mean of overlapping subwords (scalar mix of layers).
  Word vector = token vector + "part k of MWT" embedding.
- **Tagger:** UPOS, XPOS, factored FEATS (one classifier per feature).
- **Parser:** biaffine arcs + labels (Dozat & Manning), Chu–Liu–Edmonds with a single root.
  - Transition-based parsing was considered and rejected: with strong encoders, the transition/graph gap is
    ~gone (Kulmizev et al. 2019); linear time is irrelevant at sentence length; biaffine is simpler.
- **Lemmatizer:** char seq2seq with pointer-generator copy, as in the earlier Turku/Kanerva OpenNMT lemmatizer,
  which beat Trankit's. Output = generate | copy | copy-lowercased (the last replaces a casing head).
  Every conditioning source is optional: `[task][UPOS][Feat=Val]… chars` + context vector or learned null.
  (Planned use: training on context-free lexicon data alongside treebank words. The `--lexicon` training option
  was not evaluated and was removed in e0226f2; restore it from `e0226f2^` on a branch if needed.)
  **Edit-tree classification was rejected.**
- **MWT expansion:** the same decoder with a task token.

## Raw text (stage 2)
- Character-level head on encoder states: token start/continue/outside, sentence end, MWT flag.
  Character level because UD token boundaries fall inside subwords.
- Overlapping windows (e.g. 1024 subwords, stride ~768) with ModernBERT local attention respected (band mask).
  Snap strides to sentence boundaries: emit only complete sentences from the window's central region, and
  start the next window before the first unemitted sentence. Every sentence then gets full left/right context in one pass.
  - Rejected: streaming/incremental parsing (the parser must see the end of the sentence); KV-cache /
    Transformer-XL recurrence (works approximately, but the ~1.3× overlap cost is cheaper than the machinery).
- Junk guards: ≤16 subwords per token encoded (done), forced sentence split at ~250 words, length caps on
  runs without whitespace, input normalization only on the model side with an offset map back to the original.
- Training: pseudo-documents from UD (real order where `# newdoc` exists), with heavy noise augmentation
  (drop final punctuation, random case, junk/emoji spans, no paragraph breaks).

## Training recipe (frozen)
- AdamW; LoRA (r = 32) lr 5e-4; heads 1e-3; 5% warmup + linear decay; grad clip 1.0; bf16 on GPU.
- Steps = 25·√(train words), clipped to [2000, 20000]. Equal loss weights, each loss normalized per word.
- EMA of the trainable weights (LoRA + heads), decay 0.999; evals score and save the EMA weights.
- FEATS: one softmax over whole FEATS strings seen in training ("bundle").
- Segmenter: punctuation-drop augmentation only if < 95% of train sentence ends are punctuated.
- Regularization: 15% of input subwords replaced by <mask> in training; arc/label MLP dropout 0.33; label smoothing
  0.1 on arc (over valid heads only) and label losses.
- Casing augmentation (added 2026-12-01, after r218): 10% of training sentences have their forms rewritten in ALL CAPS
  (half of them), Title Case or lowercase, gold annotation unchanged; off for treebanks whose lemmas copy the casing of
  the form (sentence-initial common-word lemmas capitalized in >= 30% of >= 20 cases). On fi/en/fr/de/tr dev with gold
  tokens: ALL CAPS lemmas fi 74.2 -> 95.6, fr 71.5 -> 98.3, de 63.0 -> 97.1, tr 64.2 -> 91.3; normal dev within 0.3.
- Selection: dev mean(LAS, MLAS, BLEX) via the official script.
- Planned for all-treebank runs: multilingual stage-1 adapter as initialization for small treebanks;
  regression gate against the previous release; Slurm array, idempotent and resumable.

## Dependencies
- 2026-11-14: `transformers>=5` is an allowed dependency throughout, at training and at runtime,
  in every stage. This supersedes the earlier stage-3 plan (port the encoder to pure torch, parity test against
  transformers, no transformers at runtime), which is dropped.
- Encoder access still goes through `UDModel.encode()` only, so the rest of the code does not depend on
  transformers internals.
- `peft` stays at runtime too (2026-11-14): LoRA is not merged at export, because the per-treebank
  adapters share one base encoder (see "Packaging and API").

## Packaging and API (branch `api`, 2026-11-14)
- **Packs.** A released model is a per-treebank pack: `parser.safetensors` + `seg.safetensors` (LoRA weights and
  heads, fp32 as trained, ~170 MB), configs, vocabs and `meta.json` (UD version, the treebank's license from its README,
  train size). The XLM-R-large base (2.2 GB) is downloaded once from the HF Hub. Packs come from a local directory
  or a Hub model repo (`catalog.json` + one folder per treebank), downloaded per treebank on first use.
- **One encoder, many adapters.** `packs.Store` loads the base once; every (treebank, stage) is a named peft
  adapter on it, and switching treebank or stage is `set_adapter` (nothing copied or reloaded). Output is
  byte-identical to loading the run directories separately (`tests/test_packs.py`, fi/en/fr UD 2.18, switching
  fi→en→fr→fi). GPU memory with three treebanks loaded: 2.6 GB vs 4.4 GB for one treebank loaded the old way.
- **Treebank codes only** (`fi_tdt`), no language-code defaults until a reviewed defaults table exists
  (2026-11-14); an unknown name lists the same-language candidates.
- **Interfaces.** Python `Pipeline("fi_tdt")` / `.load()` / `treebank=` on every `parse_*`, returning a
  `Document` (list of Sentences with `.conllu`); CLI `udmono parse|list|download|demo`; web demo
  `udmono/demo.py` (Gradio, `[demo]` extra; the same app runs locally, in Colab, as an HF Space on ZeroGPU and
  on Rahti). Public name `udmono` ("udmono: Turku Neural Parser Reborn"; 2026-11-24).
- **Model sources (2026-11-23):** a pack root is a directory, a Hub repo or a plain URL (static copy, e.g. Allas);
  comma-separated roots are fallbacks; a root may carry its own base-encoder copy, so the models do not depend on
  the Hub (`docs/PACKS.md`).
- **Precision (2026-11-23):** bf16 autocast only on GPUs with native bf16 (capability ≥ 8), fp32 elsewhere
  (`udmono/precision.py`); the free Colab T4 would otherwise fail or emulate bf16.

## Considered and parked
- Longer left context: possible via windows, expected to help tagging/lemmas more than parsing; not a priority.
- LLM-based bidirectionalized encoders (LLM2Vec-style): possible "accurate" variant later; throughput cost
  2–25×. If tried, start from the base LLM, truncate to the middle layers, and compare LAS per GPU-hour.

## Findings
(append here: tokenizer quirks, throughput, failure modes)
- 2026-11-12, mmBERT-base LoRA on fi_tdt: one run died at step 2087 because a finite loss came with an inf/nan
  gradient. clip_grad_norm_ then scaled every grad by nan, and AdamW wrote NaN into all weights. train.py now
  skips steps whose grad norm is non-finite and logs the affected parameters (a `nan_dump.pt` replay dump existed
  until 2026-11-23; it never fired with XLM-R-large in the 188-treebank build and was removed).
  An identical rerun did not hit it, so it is intermittent. Pre-clip grad norm is 40–300 early in training and
  ~1–8 late. Throughput on GH200: ~0.26 s/step at batch 32; a fi_tdt run is ~45 min including evals.
- fi_tdt has only 199 MWTs in train (mostly ettei-type), so a batch has 0–2. `mwt_exp` was averaged per MWT
  example, which broke the "normalized per word" rule and made one rare word as heavy as the whole parser loss.
  It is now summed over examples and divided by the batch's token count.
- Tokenizer alignment on fi_tdt (all splits, `tests/check_alignment.py`): mmBERT-base 2.31 subwords/token, max 592
  per sentence (so it is chunked at max_len 512). XLM-R-large 1.83 subwords/token, max 443. Neither has UD tokens
  without a subword. About 1% of tokens (0.8% mmBERT, 1.3% XLM-R) share a subword with a neighbour, almost all
  punctuation clusters like `."` and `..?`, and these tokens get identical vectors.
- Encoder comparison on fi_tdt, gold tok, frozen recipe, **dev** sel = mean(LAS, MLAS, BLEX) (job 3040678 + 3039932):
  XLM-R-large LoRA 90.41/90.37 (2 seeds; LAS 93.02/93.01). XLM-R-large full FT 90.74. mmBERT-base LoRA 89.27/88.77.
  mmBERT-base full FT 88.97. XLM-R-base LoRA 88.47. XLM-R-large beats mmBERT-base by +1.4 sel / +0.9 LAS / +1.8 MLAS;
  full FT adds only about +0.35 on XLM-R-large and nothing on mmBERT. **Decision: XLM-R-large + LoRA.**
  XLM-R-large runs as fast as mmBERT-base here (~0.32 s/step) because Finnish needs 20% fewer subwords.
  Lemmas hardly depend on the encoder. LoRA dev sel was still rising at the last step (+0.13 over the last 1000).
- Per-task layer mix and longer training on fi_tdt (XLM-R-large LoRA, dev sel; jobs 3042993 and 3044776):
  shared mix at 10k steps: 90.41/90.37; at 20k: 90.17; at 30k: 89.78. Per-task mix at 10k: 90.20; at 20k:
  90.47 (s1) and 90.02 (s2); at 30k: 89.85. The seed spread of per-task mix at 20k is 0.45, so neither change
  is a gain. 30k is clearly worse, and dev UFeats falls from 97.5 to 97.2, which looks like overfitting. The
  learned per-task weights differ (parse peaks at layers 18–20, char decoder at 11–13) but are flat.
  **Kept: shared mix, steps = 25·√words** (10k for fi_tdt).
- Decisions are made on dev only. fi_tdt dev is harder than test: test LAS came out 0.35–0.7 above dev.
- Stage-1 fi_tdt test (gold tok/sents, job 3035121): LAS 92.79 MLAS 87.51 BLEX 88.23 Lemmas 96.72, which beats
  Trankit-base (91.94/86.55/86.00/95.39) and is below Trankit-large (93.77/88.97/88.02/95.59), except on lemmas/BLEX.
- **Subword tokenization per token, not per sentence (merged 2026-11-13).** Running-text tokenization lets one
  subword span two UD tokens (`koira.` → `▁koira.`). Such words had LAS 39% vs 93% on fi_tdt dev. Tokenizing each
  token separately, in a single pass, gives dev sel fi_tdt 90.60 (base 90.39) and fr_gsd 91.46 (base 91.06).
  Lemmas are unchanged. It costs nothing on fi and is 12–40% slower on fr.
  Rejected: a Trankit-style second encoder pass over the words of MWT sentences (about 1.6× slower, no gain on fr);
  Trankit-sized parser heads (shared d→256 projection; neutral to slightly worse).
- **EMA (adopted 2026-11-13).** Best dev sel, live → EMA: fi_tdt 90.67→90.76 / 90.70→90.75, fr_gsd 91.62→91.59 /
  91.45→91.49, en_ewt 88.93→88.96 / 88.84→89.15 (mean +0.08). EMA is never clearly worse, peaks earlier, and costs
  nothing at inference. Its big mid-training lead disappears as the LR decays.
- **No task-gradient conflict.** The cosine between the lemma-decoder and parser gradients on the shared token vectors
  stays at about 0.000–0.004 for the whole run (tagger vs parser: about +0.05 early). So loss balancing and gradient
  surgery won't help. Late in training the parser's train loss goes to about 0, which inflates the other tasks' gradient ratios.
- Run-to-run noise: identical configs differ by up to ±0.15 dev sel (not bit-reproducible); with seeds, about 0.1–0.3.
- **Inference guards + torture test (2026-11-13, job 3074459).** Caps: sentences > 400 tokens are parsed in chunks
  and merged (chunk roots → first root, `dep`); tokens > 128 chars get no MWT expansion and lemma = form; ≤ 16k subwords
  per batch; the segmenter labels documents in 200k-char slices; plus the existing 300-token forced sentence break and
  16 subwords per token. `tests/torture.py`: 47 adversarial cases × fi/en/fr models gave 138/141 PASS. Every input
  character was kept, outputs load in conll18_ud_eval, peak GPU memory was ≤ 7.0 GB and max RSS 5.8 GB. Examples: a
  100k-token sentence in 7–11 s, a 1M-char document in 40 s, a 1M-char token in 4 s. The only failure is the CLI on an
  invalid-UTF-8 file (strict decoding). Guarded output on fi_tdt dev is byte-identical to the unguarded output.
- **Regularization (adopted 2026-11-13, on fi_tdt evidence).** Without it the parser memorizes train
  (train LAS 99.99 vs dev ~93.6). With it (sub-mask 0.15, head dropout 0.33, label smoothing 0.1): fi_tdt dev best
  sel 90.79 / 91.21 vs 90.95 / 90.76 / 90.75 for the previous recipe. Mean +0.18 sel, LAS +0.27, Lemmas −0.12. Train LAS ends at ~99.1.
  Not yet confirmed on other languages.
- **Whole-bundle FEATS (adopted 2026-11-14).** Per-feature softmaxes lost significantly to Trankit-large on test
  UFeats for eu_bdt (−1.67), grc_proiel (−1.55) and cs_pdt (−0.48). Bundle vs factored on dev (mean of 2 seeds): UFeats eu
  +1.79, grc +2.37, cs +0.62 (1 seed), fi +0.20, tr −0.44; MLAS follows; LAS and Lemmas within ±0.2. Bundle dev UFeats ≥
  Trankit-L dev on all five. This matches earlier experience with the Turku Neural Parser (predicting the whole bundle beats per-feature).
- **Conditional punctuation-drop augmentation (adopted 2026-11-14).** Dropping sentence-final punctuation teaches
  "a sentence may end unpunctuated". In treebanks whose ends are ~100% punctuated (ga_idt keeps titles and verse inside the
  next sentence) this produced only spurious splits. Applied only if < 95% of train ends are punctuated. Dev Sentences
  (2 seeds): ga +2.25 (99.5, Trankit-L 98.2), de +0.57, vi +0.38, fr +0.14, he 0. Old-recipe seed noise up to 2 points.
- **Lemma decoder input order: characters, then tags (adopted 2026-11-14).** As in the Universal Lemmatizer
  (Kanerva et al., NLE 2021: `l i v e s UPOS=NOUN XPOS=NNS Number=Plur`), instead of tags first. Dev, UD 2.18:
  fi_tdt Lemmas +0.22 / BLEX +0.35 (2 seeds each, all runs above both baselines); tr_imst +0.46 / +1.03; eu_bdt,
  en_ewt, grc_proiel within ±0.1 Lemmas (grc BLEX −0.54 with unchanged lemmas = parser seed noise). Small but never
  harmful, no cost. The only order since the 2026-11-17 cleanup (models with the old order no longer load). It
  does **not** fix unseen paradigms (fi deverbal -in nouns: jäsennin →
  "jäsenti", kirjoitin → "kirjoitti" even context-free with Case=Nom): a gated three-source variant (branch
  `lemma-gate`, not adopted) showed the tags get 0.5–0.6 of the gate on these words, so it is missing data, not
  ignored tags; lexicon/transducer augmentation is the remedy (deferred).
- **UD 2.18 data (2026-11-14).** LINDAT was down, so the 28 treebanks come from the GitHub `r2.18` tags; `.txt` is
  generated with UD `tools/conllu_to_text.pl --language xx`. Validated on UD 2.5: 83/84 files byte-identical to the
  release; et_edt train differs by one line break after an overlong URL (the old tool's wrap; the new file is more
  faithful). Split train files are merged as the release does (cs_pdtc 12 parts, ru_syntagrus 3). **ar_padt dev
  has an empty node inside a multiword token (`48-49` / `48.1`), which `conll18_ud_eval.py` cannot load**; the 11
  empty-node lines were removed from the dev gold (basic metrics ignore empty nodes; original kept as `.orig`).
  Train has the same pattern (our reader drops empty nodes); test is clean.
- **Slurm `aftercorr` can drop array tasks silently.** In the UD 2.18 build, 6 of 28 raw tasks (15, 23–27) never ran
  and left no accounting record, although their seg and parser tasks completed. After every dependent array, check
  per-task outputs, not just the queue.
- **Stanza 1.15 on UD 2.18 (2026-11-14, 27/28 treebanks, ar pending).** Three configurations: `default`,
  `default_accurate` (transformer only for POS + depparse, 20/28 languages; tokenizer and lemmatizer never), and
  `tb` = treebank-matched models preferring transformer > charlm > nocharlm (the controlled comparison; Stanza's
  defaults are multi-treebank "combined" models for fi en fr ja de he it es el and other treebanks for grc, fa).
  Ours vs `tb`, paired bootstrap per treebank + Wilcoxon: LAS 25/27 wins (24 significant, 0 significant losses,
  mean +3.60), Lemmas 27/27 (26 sig.), BLEX 26/27, UPOS +1.17, UFeats +1.29. Significant losses only on ur_udtb
  tagging (UFeats −1.15, MLAS −1.30; Stanza uses MuRIL-large), id_gsd UPOS −0.33 and tr_imst AllTags; hi_hdtb ties
  on everything. We win even against large language-specific encoders (en ELECTRA-large +0.87 LAS, fr
  CamemBERT-large +1.20, vi PhoBERT-large +8.53). Speed (test raw text, excl. loading): GPU, ours 1.6–5.5k tok/s vs
  Stanza `tb` 0.35–3.6k (faster on every treebank); CPU 8 threads, fi/en/fr: ours 177/129/222 tok/s, Stanza `tb`
  39/45/17, Stanza `default` 159/168/208. Stanza quirks: overlong tokens are written as `<UNK>` (restored from
  MISC offsets before scoring, `tools/stanza_fix_unk.py`); `default_accurate` ja crashes (`KeyError: 'INTJ'`).
  Tables: `$BASE/runs/signif/ud218_{tb,default_accurate,default}/table.{md,html,tex}`, `speed.md`
  (`bash tools/compare_stanza.sh logs/stanza_ud218_3086742.out`).
- **Empty nodes in CoNLL-U input (2026-11-15).** They used to be dropped on read, silently. Now `conllu.Sentence.empties`
  holds them as (preceding word id, columns) and the writer puts them back in place, so read → write is
  byte-identical (en_ewt, fi_tdt, cs_pdtc test, ar_padt dev with an empty node inside an MWT;
  `tests/test_conllu.py`). We don't predict the enhanced graph, so parse output keeps them only with `--keep deps`
  and an aligned word split (`words,deps`). Otherwise they are dropped with a warning.
- **PyPI torch in a venv on the python-pytorch module fails on GPU (2026-11-24, job 3370607).** The module's `python`
  is a wrapper that runs inside CSC's PyTorch container. A venv without `--system-site-packages` gets torch 2.15 from
  PyPI with its own cuDNN 9.26, whose `libcudnn_engines_runtime_compiled` does not load in that container: every
  GPU forward pass dies in `scaled_dot_product_attention` with `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`. CPU works.
  On Roihu use `--system-site-packages` (module torch); `roihu/test_install.sbatch` tests PyPI torch on CPU only.
- **Model license (2026-11-24).** The code and the trained models are Apache-2.0: a trained model does
  not inherit the license of its training data. `meta.json`/`catalog.json` `license` is the training treebank's
  license, kept so users can check it; README and the model card say that commercial users should establish that
  their use is compatible with that treebank's license.
