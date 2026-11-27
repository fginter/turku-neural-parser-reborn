<!--
Template of the Hugging Face Hub model card (README.md of the model repo). tools/model_card.py fills in the
{{...}} fields and writes the card into a publish root (roihu/publish_root.sbatch). Edit the text here, not in the
generated README.md. This comment is not copied into the card.
Fields: {{name}} display name, {{package}} pip/CLI name, {{ud}} UD version(s), {{n_treebanks}}, {{n_languages}},
{{languages}} the card's YAML language list, {{example}} a treebank code for the examples, {{table}} the per-treebank
table (license, train size and, with --runs/--ud, test scores).
-->
---
license: apache-2.0
library_name: {{package}}
base_model: FacebookAI/xlm-roberta-large
pipeline_tag: token-classification
tags:
- universal-dependencies
- dependency-parsing
- lemmatization
- part-of-speech
- morphology
- tokenization
- lora
language:
{{languages}}---

# {{name}} models (UD {{ud}})

Models for the **{{name}}** parser: raw text in, CoNLL-U out. One model per Universal Dependencies treebank does
sentence splitting, tokenization, multiword-token expansion, UPOS/XPOS/FEATS, lemmas and dependency trees.

- {{n_treebanks}} treebanks, {{n_languages}} languages, UD {{ud}}.
- Every treebank is a small pack (~170 MB: LoRA adapters + heads) on one shared base encoder,
  [FacebookAI/xlm-roberta-large](https://huggingface.co/FacebookAI/xlm-roberta-large) (downloaded once). Any
  number of treebanks can be loaded at once, and switching between them is instant.
- Packs are downloaded on first use; only the treebanks you ask for are fetched.

## Usage

```bash
pip install {{package}}
{{package}} parse -t {{example}} input.txt -o output.conllu
{{package}} list
```

```python
from {{package}} import Pipeline
nlp = Pipeline("{{example}}")
doc = nlp("Your text here.")
print(doc.conllu)
```

Treebanks are selected by UD treebank code (`{{example}}`), the prefix of the treebank's file names. See the table below
and the [UD website](https://universaldependencies.org/) for what each treebank contains.

## Treebanks and test scores

The scores are on the UD {{ud}} test sets, with raw text in: the model does its own sentence splitting and
tokenization. Scored with the official CoNLL 2018 evaluation script (F1).

{{table}}

## Licenses

The models are released under the Apache License 2.0. Our position is that a trained model does not inherit the
license of its training data. Each pack is trained on one UD treebank, and the treebanks come under various licenses
(the Treebank license column, from each treebank's README), some of them non-commercial (CC BY-NC-*). If you use
the models commercially, establish for yourself that your use is compatible with the license of the treebank the
model was trained on in your jurisdiction. The base encoder (`FacebookAI/xlm-roberta-large`) is MIT-licensed.

## Training

One recipe for every treebank, with no per-treebank tuning:
- a LoRA adapter (r = 32) for the segmenter and one for the parser on the frozen XLM-R-large;
- checkpoints selected on the dev set (carved from train where a treebank has no dev split).

Details are in the code repository: `docs/ARCHITECTURE.md`, `docs/REPRODUCE.md`, `docs/RESULTS.md` (test scores
per treebank).

## Citation

TBA.
