# Stage 2: raw text → tokens and sentences (design draft, 2026-11-13, for owner review)

Goal: `udmono` reads plain text and writes CoNLL-U, and on UD 2.5 raw-text evaluation matches or beats Trankit
on Tokens, Sentences and everything downstream. Stage 1 (tagging, parsing, lemmas, MWT expansion over given
tokens) stays as it is: stage 2 adds a segmenter in front of it.

## 1. How it is evaluated (CoNLL 2018 protocol, also used by Trankit)

- Input: `*-ud-test.txt` from the UD release. Output: CoNLL-U, scored against gold with `conll18_ud_eval.py`,
  which aligns on characters, so tokenization and sentence errors propagate to every metric.
- What the `.txt` files look like in UD 2.5 (checked):
  - The text is one stream per paragraph, hard-wrapped at about 80 columns. **Newlines inside a paragraph mean
    nothing.**
  - Blank lines appear only where the treebank has `# newpar`, or `# newdoc` in some cases (EWT: a blank line
    per document).
  - Only 31 of the 105 training treebanks have `# newdoc`, and 14 have `# newpar`. fi_tdt, fr_gsd, de_gsd,
    zh_gsd and ja_gsd test are each a single unbroken stream.
  - In zh/ja, sentences are concatenated with no whitespace at all.
  - Titles without punctuation run straight into the next sentence. Example from fi_tdt test:
    "Taas teatteriin Tänäänkin pitäisi…", where "Taas teatteriin" is a sentence on its own.
- So sentence splitting has to work from content alone, on long unbroken streams. Layout gives almost no help
  in the benchmark. Real-world input is different: there, newlines and blank lines do carry information.

## 2. What existing systems do

This section is written from memory; verify the details before the paper.

| system | unit | model | labels | context |
|---|---|---|---|---|
| UDPipe 1 (also the tokenizer behind UDPipe 2's CoNLL 2018 runs) | character | bidirectional GRU over char embeddings, fixed-length segments | per char: token break / sentence break / none; plus a spaces-after flag | segments of about 50 chars, sliding |
| Stanza | character | char BiLSTM + conv, optional dictionary features (zh/th/vi) | per char: 0 none, 1 token end, 2 sentence end, 3 MWT end, 4 MWT + sentence end | paragraphs (newpar); chunked |
| Trankit | XLM-R wordpiece | XLM-R + adapters, linear head | per wordpiece: end of token / end of sentence / end of MWT / other | windows of about 512 wordpieces over paragraphs |

All of them do joint token+sentence labelling on the last unit of a token, and train on the training data
rendered as running text. MWT detection happens in the tokenizer (Stanza, Trankit) and expansion is a separate
seq2seq step.

Known weak spots, from CoNLL 2018 and later:
- treebanks whose sentence ends are not punctuation-marked (spoken: Naija, Slovenian-SST, spoken French; Sentences F1 is far below 90 for every system)
- EWT web text (headers, sign-offs, lists)
- titles and headlines
- Arabic, where treebank conventions split inside long sentences
- languages without spaces, where Tokens is the bottleneck

Trankit's sentence-splitting lead over Stanza comes from a large pretrained encoder with wide context, which we
also have. Trankit-large fi_tdt reference: Sentences 97.22, Tokens 99.71.

One weakness of Trankit's design: a UD token boundary can fall inside a wordpiece (`koira.` → `▁koira.`;
`don't` → `▁don` `'t`; CJK pieces spanning two words). Wordpiece labels can't express that directly. (I don't
remember how Trankit handles it; check its source before claiming anything.) **Our char-level head avoids the
problem by construction.**

## 3. Proposed design

### 3.1 Model
- **A separate LoRA adapter (`seg`) on the same frozen XLM-R-large base**, with its own small head, trained in
  its own job.
  - This keeps parser accuracy safe and lets the segmenter be retrained or iterated on independently.
  - The shipped artifact is base + `seg` adapter + parser adapter per treebank, a few tens of MB.
  - At prediction time, peft switches adapters on the same base.
- **Input:** a window of the raw document, up to 512 subwords.
  - The encoder text is the raw text with all whitespace runs shown as a single space, since sentencepiece drops
    `\n` anyway.
  - A char→subword map is kept, as the Aligner already does.
- **Per-character features**, for every char including whitespace:
  1. the encoder vector of the subword containing the char (whitespace chars get the vector of the preceding
     subword)
  2. a char embedding (a vocabulary from train plus a hashed unknown bucket)
  3. a position-in-subword embedding (first / inside / last / alone)
  4. a whitespace-type embedding for the gap before and after the char: none / space / newline / blank line
- **Head:** two 1D convolution layers (kernel 5) over these features, then a per-char softmax. Long-range context
  comes from the encoder, so the head only needs to be local.
- **Labels, on every char** (Stanza-style, without MWT):
  - `O`: not the end of a token. This includes whitespace and spaces inside a token (Vietnamese, "100 000").
  - `T`: the last char of a token.
  - `S`: the last char of a token that ends a sentence.
  - MWT detection and expansion stay in the parser model's per-token pass, which sees the whole sentence. This
    is one decision for the owner (§5).
- **Decoding:**
  - A token is a maximal span between label ends, with leading and trailing whitespace stripped.
  - SpaceAfter=No when no whitespace follows the token.
  - Sentence ends only at `S`.
  - Guards: force a sentence break at about 250 words or at the subword limit; never emit empty sentences or tokens.

### 3.2 Training data
- **Train on the release's own `*-ud-train.txt`**, aligned to the CoNLL-U tokens by walking both in order and
  skipping whitespace. The forms are substrings of the text, in order; Stanza does the same.
  - This reproduces the evaluation input exactly: 80-column wrapping, missing spaces in zh/ja, paragraph blank
    lines only where the treebank has them.
  - Fallback for any treebank where the alignment fails: render from `# text` joined with spaces (or with
    nothing for zh/ja), and blank lines at `# newpar`/`# newdoc`.
- **Windows:** random start positions in the stream. The window is the raw text covering up to 512 subwords, and
  a sentence can be cut at either window edge, which is the same at test time.
- **Augmentation,** to cover real-world input and stop over-reliance on layout. Kept modest, about 10% each, and
  must not hurt `dev.txt`:
  - re-flow whitespace: unwrap, re-wrap at a random width, or a paragraph break between some sentences
  - drop sentence-final punctuation
  - lowercase the first char of a sentence
  - whole-window case change (upper, lower)
- **Steps:** tokens are cheap labels and every window has hundreds of them, so a few thousand steps at batch 16
  should suffice. Tune on fi/en/fr dev.

### 3.3 Inference
1. Encode overlapping 512-subword windows with stride about 384, and label each char from the window where it is
   most central, so every char has at least about 64 subwords of context on each side.
2. Decode tokens and sentences (§3.1).
3. Pass each sentence to the stage-1 parser: per-token encoding, MWT detection and expansion, tagging, parsing,
   lemmas.
4. Output `# text` as the original slice, with internal newlines turned into spaces, plus SpaceAfter/SpacesAfter
   in MISC so the input can be reconstructed.

Snapping windows to sentence boundaries (DESIGN.md) is an optimization for later. Central-region labelling is
simpler and gives every char the same guarantee.

### 3.4 Evaluation
- Dev: `*-ud-dev.txt` → full pipeline → `conll18_ud_eval` against gold dev, with all metrics.
- Report the drop from gold tokens for every metric; tokenization and sentence errors are the only difference.
- Test: only for the final comparison with Trankit's published raw-text numbers (the dev-only rule applies).

## 4. Sentence splitting: where we can beat the others
1. **Context.** Stanza works per paragraph and UDPipe on short segments. We see ±64 or more subwords of
   pretrained context everywhere, the same as Trankit, and our char-level boundaries are more precise.
2. **Titles and unpunctuated breaks** (the fi_tdt "Taas teatteriin" case). With good context the model should
   learn "capitalized word following a noun phrase with no verb", and the augmentation (dropped punctuation)
   forces it to look beyond punctuation.
3. **Layout features without overfitting.** The whitespace-type embedding lets real-world newlines and blank
   lines help. Augmentation that re-flows whitespace keeps the model from trusting the benchmark's wrapping
   newlines.
4. **Treebank conventions** (what counts as a sentence: colons, semicolons, quotes, list items) are learned per
   treebank, since every treebank gets its own `seg` adapter.
5. **Not now:** a document-level re-ranker for sentence boundaries, or joint segmentation and parsing (letting
   parse quality vote on boundaries). That's a possible research section later.

## 5. Decisions for the owner
1. **Separate `seg` LoRA adapter (recommended) or one shared adapter** trained jointly with the parser. Shared
   means one adapter, but couples the two and risks stage-1 accuracy.
2. **Train on the release `.txt` (recommended; it matches the evaluation input) or re-render from `# text`.**
3. **MWT detection: keep it in the parser's per-token pass (recommended; it sees the whole sentence and is already
   trained) or move it into the segmenter** (Stanza/Trankit style). This interacts with per-token vs two-pass:
   with two-pass, the MWT detector already runs in pass 1.
4. **Head:** two convolution layers (recommended) or a char BiLSTM.
5. **Augmentation strength:** start at about 10% and check on `dev.txt`.

## 6. Plan to the 24 Nov go/no-go
| days | work |
|---|---|
| 1–2 | `.txt`↔CoNLL-U alignment + window sampler, with tests on all 105 training treebanks (CPU job). |
| 2–4 | segmenter model and training on fi/en/fr, tuned on dev `.txt` Tokens/Sentences. |
| 4–6 | end-to-end raw-text pipeline (segmenter → parser) and dev evaluation of every metric. |
| 6–8 | fixes. Launch segmenter + parser on all UD 2.5 training treebanks. |
| **Nov 24** | go/no-go: fi/en/fr raw-text dev numbers vs Trankit (test scores checked only at the end). |
