"""Python API.

    from udmono import Pipeline
    nlp = Pipeline("fi_tdt")                    # UD treebank code
    doc = nlp("Tämä on lause. Toinen lause.")   # raw text -> list of conllu.Sentence
    print(doc.conllu)
    nlp.load("en_ewt")                          # more treebanks share the same base encoder in memory
    doc = nlp("Hello world.", treebank="en_ewt")
    nlp.parse_sentences(["Tämä on lause.", "Toinen."], metadata=[{"id": "a"}, None], treebank="fi_tdt")
    nlp.parse_tokenized([["Tämä", "on", "lause", "."]], metadata=[["# source = x"]])
    nlp.parse_conllu(open("in.conllu").read(), keep=("misc", "words"))

Models come from `models`: a local pack root or a Hugging Face Hub repo id (default: $UDMONO_MODELS or
packs.DEFAULT_MODELS); packs are downloaded on first use (see packs.py). For development, Pipeline(parser=RUN_DIR,
seg=RUN_DIR) loads training run directories instead (one treebank, separate encoders).

Every parse_* returns a Document: a list of conllu.Sentence with .conllu (the CoNLL-U string). Metadata is a dict
(-> "# key = value") or a list of comment lines, one per sentence (None for none). treebank= selects a loaded (or
loads a new) treebank; default: the last one loaded. The segmenter is needed only for text and sentence input.
"""
import io
import logging

import torch

from . import formats
from .conllu import read_conllu, write_conllu
from .precision import autocast

log = logging.getLogger("udmono")


class Document(list):
    """List of conllu.Sentence; .conllu is the CoNLL-U text."""

    @property
    def conllu(self):
        """The document as one CoNLL-U string."""
        return Pipeline.to_string(self)

    def __str__(self):
        return self.conllu


class Pipeline:
    """Raw text / sentences / tokens / CoNLL-U -> parsed Document, for one or more treebanks (see the module
    docstring). Two modes: packs (the normal one; a packs.Store with one shared encoder) or training run directories
    (parser=, seg=; development only)."""

    def __init__(self, treebanks=None, *, models=None, parser=None, seg=None, device=None, batch_size=64):
        """treebanks: a code or list of codes to load now; models: model source spec (packs mode); parser/seg: run
        directories (development mode, instead of treebanks); device: default cuda if available; batch_size: parser
        sentences per batch."""
        self.parser_dir, self.seg_dir, self.batch_size = parser, seg, batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._parser = self._seg = None
        self._store = self._active = None
        if parser is None and seg is None:
            from .packs import Store
            self._store = Store(models, self.device)
            if treebanks:
                self.load(*([treebanks] if isinstance(treebanks, str) else treebanks))
        elif treebanks:
            raise ValueError("give either treebanks (packs) or parser/seg run directories, not both")

    # ---- treebanks -----------------------------------------------------------------------------------------------
    def load(self, *names):
        """Load treebanks (UD treebank codes) and make the last one the default; returns their codes."""
        if self._store is None:
            raise ValueError("this Pipeline was built from run directories (parser=/seg=)")
        codes = [self._store.get(n).code for n in names]
        if codes:
            self._active = codes[-1]
        return codes

    def unload(self, *names):
        """Free loaded treebanks (the shared encoder stays loaded)."""
        if self._store is None:
            raise ValueError("this Pipeline was built from run directories (parser=/seg=)")
        for n in names:
            code = self._store.resolve(n)
            self._store.unload(code)
            if self._active == code:
                self._active = None

    @property
    def treebanks(self):
        """Codes of the loaded treebanks."""
        return list(self._store.loaded) if self._store else []

    @property
    def available(self):
        """{code: catalog entry} of all treebanks in the model source."""
        return dict(self._store.catalog["treebanks"]) if self._store else {}

    def _use(self, treebank):
        """Make `treebank` the active one (loading it if needed); None keeps the current one."""
        if treebank is not None:
            if self._store is None:
                raise ValueError("treebank= needs packs (this Pipeline uses run directories)")
            self._active = self._store.get(treebank).code

    def _tb(self):
        """The active Treebank."""
        if self._active is None:
            raise ValueError("no treebank loaded: Pipeline('fi_tdt') or .load('fi_tdt')")
        return self._store.get(self._active)

    # ---- models (run directories are loaded on first use) --------------------------------------------------------
    def parser(self):
        """(UDModel, Aligner) of the active treebank, its parser adapter active."""
        if self._store is not None:
            return self._tb().stage("parse")
        if self._parser is None:
            from .train import load_model
            self._parser = load_model(self.parser_dir, self.device)
        return self._parser

    def segmenter(self):
        """(segmenter model, Aligner) of the active treebank, its segmenter adapter active."""
        if self._store is not None:
            return self._tb().stage("seg")
        if self.seg_dir is None:
            raise ValueError("this input format needs a segmenter model (seg=...)")
        if self._seg is None:
            from .seg_train import load_model
            self._seg = load_model(self.seg_dir, self.device)
        return self._seg

    def _predict(self, sents, keep_words=False):
        """Run the parser on token-level Sentences (with the inference guards; bf16 autocast where supported)."""
        model, aligner = self.parser()
        model.eval()
        dev = model.device
        with torch.no_grad(), autocast(dev):
            return model.predict_sentences(sents, aligner, self.batch_size, keep_words=keep_words)

    def _labels(self, text):
        """Segmenter: per-char O/T/S labels for raw text."""
        from .seg_train import segment_labels
        model, aligner = self.segmenter()
        return segment_labels(model, aligner, text)

    # ---- entry points ----
    def __call__(self, text, treebank=None, comment_lines=False):
        """Same as parse_text."""
        return self.parse_text(text, comment_lines, treebank=treebank)

    def parse_text(self, text, comment_lines=False, treebank=None):
        """Raw text -> Document. comment_lines: lines starting with '# ' are metadata for the next sentence, not text.
        A blank line before a sentence marks a new paragraph (# newpar), if the text has blank lines at all."""
        self._use(treebank)
        from .segment import decode, to_conllu
        sents, newpars = [], []
        blocks = formats.split_text_blocks(text, comment_lines)
        any_par = any("\n\n" in b.replace("\r\n", "\n") for _, b in blocks)
        for comments, block in blocks:
            spans = decode(block, self._labels(block)) if block.strip() else []
            if not spans:  # comments with no sentence after them: keep them on the previous sentence
                if comments and sents:
                    sents[-1].comments.extend(comments)
                continue
            new = to_conllu(block, spans)
            for k, (s, sp) in enumerate(zip(new, spans)):
                # the block's comments go to its first sentence; to_conllu's sent_id is dropped (finalize numbers them)
                s.comments = (list(comments) if k == 0 else []) + [c for c in s.comments if c.startswith("# text = ")]
                # new paragraph: the first sentence, or a blank line in the whitespace just before this sentence
                before = block[:sp[0][0]].replace("\r\n", "\n")
                newpars.append(any_par and (not sents and k == 0 or "\n\n" in before[len(before.rstrip()):]))
                sents.append(s)
        return self._finish(sents, newpars)

    def parse_sentences(self, lines, metadata=None, newpars=None, treebank=None):
        """One sentence per item, raw text; tokens are predicted, sentence boundaries are not."""
        self._use(treebank)
        from .segment import decode, to_conllu
        from .rawtext import S, T
        lines = list(lines)
        # segment all lines in one call (fewer, fuller windows), then cut the labels back per line
        joined = "\n".join(lines)
        lab = self._labels(joined) if joined.strip() else bytearray(len(joined))
        sents, flags, pos = [], [], 0
        for i, line in enumerate(lines):
            seg = bytearray(lab[pos:pos + len(line)])
            pos += len(line) + 1
            seg = bytearray(T if x == S else x for x in seg)  # sentence ends inside a line become token ends
            end = len(line.rstrip())
            if end:
                seg[end - 1] = T  # a line always ends a token
            spans = [sp for s in decode(line, seg, max_tokens=10 ** 9) for sp in s]
            if not spans:
                continue
            s = to_conllu(line, [spans])[0]
            s.comments = formats.metadata_comments(metadata[i] if metadata else None) + \
                [c for c in s.comments if c.startswith("# text = ")]
            sents.append(s)
            flags.append(bool(newpars and newpars[i]))
        return self._finish(sents, flags)

    def parse_tokenized(self, token_lists, metadata=None, newpars=None, treebank=None):
        """One sentence per item, already tokenized (list of token strings, or a whitespace-separated string)."""
        self._use(treebank)
        sents, flags = [], []
        for i, toks in enumerate(token_lists):
            line = toks if isinstance(toks, str) else " ".join(toks)
            if line.split():
                sents.append(formats.tokenized_sentence(line, formats.metadata_comments(
                    metadata[i] if metadata else None)))
                flags.append(bool(newpars and newpars[i]))
        return self._finish(sents, flags)

    def parse_conllu(self, conllu, keep=("misc",), treebank=None):
        """CoNLL-U string, path-like file object or list of Sentences. keep: subset of formats.KEEP; tokens and
        comments are always kept."""
        self._use(treebank)
        if isinstance(conllu, str):
            conllu = io.StringIO(conllu)
        sents = read_conllu(conllu) if not isinstance(conllu, list) else conllu
        bad = set(keep) - set(formats.KEEP)
        if bad:
            raise ValueError(f"unknown keep option(s) {sorted(bad)}; choose from {formats.KEEP}")
        pred = formats.merge_kept(sents, self._predict(sents, keep_words="words" in keep), keep)
        lost = sum(len(s.empties) for s in sents) - sum(len(s.empties) for s in pred)
        if lost:
            log.warning("%d empty nodes (enhanced UD) dropped; keep them with keep=('words', 'deps', ...)", lost)
        return Document(pred)

    def parse_lines(self, text, fmt, comment_lines=True, treebank=None):
        """Line formats ('sentences', 'tokenized') from a string, with '# ' comment lines and blank-line paragraphs.
        Used by the CLI and the demo."""
        rows = formats.read_lines(text, comment_lines)
        lines, meta, pars = [r[2] for r in rows], [r[0] for r in rows], [r[1] for r in rows]
        if fmt == "tokenized":
            return self.parse_tokenized(lines, meta, pars, treebank=treebank)
        return self.parse_sentences(lines, meta, pars, treebank=treebank)

    def _finish(self, sents, newpars=None):
        """Parse, then add sent_id / text / newpar comments (formats.finalize)."""
        return Document(formats.finalize(self._predict(sents), newpars))

    @staticmethod
    def to_string(sents):
        """Sentences -> CoNLL-U string."""
        f = io.StringIO()
        write_conllu(sents, f)
        return f.getvalue()
