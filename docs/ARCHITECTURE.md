# Architecture

What the released models are and how a document flows through them. Design history and rejected alternatives
are in `DESIGN.md`; this file describes the system as built (release recipe, UD 2.18). Numbers in brackets are
the release configuration (`parser_config.json`, `seg_config.json` in every pack).

## Overview

```
raw text ──► segmenter ──► tokens + sentences ──► parser ──► CoNLL-U
             (adapter <tb>__seg)                   (adapter <tb>__parse)
                          └─────── one shared XLM-R-large encoder ───────┘
```

- **Encoder:** `FacebookAI/xlm-roberta-large` (24 layers, d = 1024), frozen. Each treebank trains two LoRA adapters
  on it, one for the segmenter and one for the parser [r = 32, α = 64, dropout 0.05, all linear layers].
- **Two models per treebank, one encoder in memory.** At inference all adapters of all loaded treebanks sit on
  one base model, and switching treebank or stage is peft's `set_adapter` (`udmono/packs.py`). Output is
  byte-identical to running each model on its own (`tests/test_packs.py`).
- Every model reads a **scalar mix** of all 25 hidden states (softmax weights + scale), not just the last layer.

## 1. Segmenter (`udmono/segment.py`, `rawtext.py`)

Predicts sentences and tokens from raw text: it labels every character O (inside a token or whitespace), T (last
character of a token) or S (last character of a token that ends a sentence).

- **Labels per character, not per subword**, because UD token boundaries often fall inside a subword
  (`koira.` → `▁koira.`, `don't`, CJK pieces spanning two words).
- **Input per character:**
  - the mixed encoder vector of the subword containing it, projected to 256;
  - a hashed character embedding (16384 buckets);
  - the character's position in its subword (alone / first / inside / last / outside);
  - the whitespace type before and after (none / space / newline / blank line).
  These are summed, then pass through two width-5 1-D convolutions and a 3-way classifier [seg_dim 256].
- **Long documents:** overlapping windows of 510 subwords with stride 384. Each character takes its label from
  the window in which it is most central, so the whole input is labelled in one pass with context on both sides.
- **Training** (`udmono/seg_train.py`):
  - On the release `*-ud-train.txt` aligned to its CoNLL-U, so the input looks like real running text: hard
    wraps, paragraphs, sentences that are not split by layout.
  - Random windows with light augmentation (case changes; dropping final punctuation when fewer than 95% of the
    treebank's sentences end in punctuation).
  - 3000 steps, batch 16, lr 5e-4 (LoRA) / 1e-3 (head).
  - The checkpoint is selected on dev raw text by the mean of Tokens and Sentences F1.
- **Guard:** a sentence is force-closed at 300 tokens.

## 2. Parser (`udmono/model.py`)

Input is sentences of tokens (from the segmenter, or given). Everything after tokenization is one model with
shared encoder states.

- **Token vectors:** each sentence is encoded on its own [max 512 subwords; longer sentences in consecutive
  pieces]. A token vector is the mean of its subwords, capped at 16 per token.
- **MWT:**
  - A binary classifier on each token vector decides whether the token is a multiword token.
  - If it is, the char decoder (below, task token `MWT`) generates its words.
  - Each word vector = its token vector + an embedding of its part index (1st, 2nd, … part of the MWT; 0 = plain
    word).
- **Tagging** on word vectors, each an MLP + softmax:
  - UPOS and XPOS.
  - FEATS as one softmax over the whole FEATS strings seen in training ("bundle"), which beat per-feature
    classifiers on our dev sets.
- **Dependencies:**
  - Biaffine arc scorer [arc MLP 512] and biaffine label scorer [label MLP 128] (Dozat & Manning), over word
    vectors plus a learned root vector.
  - Decoding is Chu–Liu–Edmonds maximum spanning tree with exactly one root (`udmono/mst.py`).
- **Lemmas** (`udmono/decoder.py`): character seq2seq with attention and pointer-generator copy.
  - Source sequence: `[task] chars [UPOS=…] [Feat=Val] …`, the characters of the form followed by the predicted
    tags. This is the Universal Lemmatizer order (Kanerva et al.).
  - BiGRU encoder (emb 128, hidden 256), GRU decoder (512).
  - **Context vector:** the word's encoder vector conditions the decoder initial state and the output layer at
    every step, so the lemma can depend on the sentence and not just the form and tags.
  - The output distribution mixes generation, copying a source character, and copying it lowercased (three
    learned gates).
  - Greedy decoding, up to 20 characters beyond the longest source in the batch.
  - In training the tag inputs are randomly the predicted or the gold ones (p = 0.5); UPOS and FEATS are each
    dropped with p = 0.15 and the context vector with p = 0.1, so every input is optional.
- **Losses:** one per task, equal weights, each normalized per word. Arc and label losses use label smoothing 0.1
  (arc smoothing only over valid heads).

### Training recipe (frozen; `udmono/train.py` defaults)

- AdamW: LoRA lr 5e-4, heads 1e-3; 5% warmup, linear decay; gradient clip 1.0; bf16 (fp32 on GPUs without bf16,
  `udmono/precision.py`); batch 32 sentences.
- Steps = 25·√(train words), clipped to [2000, 20000].
- Regularization:
  - 15% of input subwords replaced by `<mask>`;
  - dropout 0.2 in tagger MLPs, 0.33 in arc and label MLPs;
  - label smoothing 0.1.
- EMA of the trainable weights (decay 0.999). Evaluations score and save the EMA weights.
- Checkpoint selection on dev: mean of LAS, MLAS and BLEX (official CoNLL 2018 script, gold tokens).
- One seed (1) per treebank. No per-treebank tuning: every treebank gets the same recipe.

## 3. Inference guards

The pipeline must never crash on, or lose characters of, real input (torture-tested: very long lines, no
whitespace, binary junk, huge tokens):

- every input character ends up in exactly one token (`# text`, `SpaceAfter=No` and forms reproduce the input);
- sentences over 400 tokens are parsed in chunks; the root of each later chunk attaches to the first chunk's root
  with `dep`;
- tokens over 128 characters are not MWT-expanded and get lemma = form;
- batches are capped by sentence count and by 16384 subwords.

How often each guard fired is logged (`-v`).

## 4. Sizes and speed

- **Pack size:** a pack (both adapters, heads, vocabularies) is about 170 MB in fp32. The base encoder is 2.2 GB
  and is shared by all treebanks.
- **GPU memory:** 2.6 GB with three treebanks loaded, against 4.4 GB for one treebank loaded the old way.
- **Throughput (UD 2.18 test, raw text in, model loading excluded):**
  - one GH200 GPU: about 1,500–5,500 tokens/s, depending on the language;
  - 8 Grace CPU threads: about 130–220 tokens/s.
  - Per-treebank speeds are in `docs/internal/COMPARISON.md`.
