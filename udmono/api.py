"""Python API.

    from udmono.api import Pipeline
    p = Pipeline(parser="runs/.../fi_tdt_pertoken_s1", seg="runs/.../fi_tdt_seg_s1")
    sents = p.parse_text("Tämä on lause. Toinen lause.")
    sents = p.parse_sentences(["Tämä on lause.", "Toinen."], metadata=[{"id": "a"}, None])
    sents = p.parse_tokenized([["Tämä", "on", "lause", "."]], metadata=[["# source = x"]])
    sents = p.parse_conllu(open("in.conllu").read(), keep=("misc", "words"))
    print(p.to_string(sents))

Every parse_* returns a list of conllu.Sentence. Metadata is a dict (-> "# key = value") or a list of comment lines,
one per sentence (None for none). The segmenter is needed only for parse_text and parse_sentences.
"""
import io

import torch

from . import formats
from .conllu import read_conllu, write_conllu


class Pipeline:
    def __init__(self, parser, seg=None, device=None, batch_size=64):
        self.parser_dir, self.seg_dir, self.batch_size = parser, seg, batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._parser = self._seg = None

    # ---- models (loaded on first use) ----
    def parser(self):
        if self._parser is None:
            from .train import load_model
            self._parser = load_model(self.parser_dir, self.device)
        return self._parser

    def segmenter(self):
        if self.seg_dir is None:
            raise ValueError("this input format needs a segmenter model (seg=...)")
        if self._seg is None:
            from .seg_train import load_model
            self._seg = load_model(self.seg_dir, self.device)
        return self._seg

    def _predict(self, sents, keep_words=False):
        model, aligner = self.parser()
        model.eval()
        dev = model.device
        with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return model.predict_sentences(sents, aligner, self.batch_size, keep_words=keep_words)

    def _labels(self, text):
        from .seg_train import segment_labels
        model, aligner = self.segmenter()
        return segment_labels(model, aligner, text)

    # ---- entry points ----
    def parse_text(self, text, comment_lines=False):
        """Raw text. comment_lines: lines starting with '# ' are metadata for the next sentence, not text."""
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
                s.comments = (list(comments) if k == 0 else []) + [c for c in s.comments if c.startswith("# text = ")]
                before = block[:sp[0][0]].replace("\r\n", "\n")
                newpars.append(any_par and (not sents and k == 0 or "\n\n" in before[len(before.rstrip()):]))
                sents.append(s)
        return self._finish(sents, newpars)

    def parse_sentences(self, lines, metadata=None, newpars=None):
        """One sentence per item, raw text; tokens are predicted, sentence boundaries are not."""
        from .segment import decode, to_conllu
        from .rawtext import S, T
        lines = list(lines)
        joined = "\n".join(lines)
        lab = self._labels(joined) if joined.strip() else bytearray(len(joined))
        sents, flags, pos = [], [], 0
        for i, line in enumerate(lines):
            seg = bytearray(lab[pos:pos + len(line)])
            pos += len(line) + 1
            seg = bytearray(T if x == S else x for x in seg)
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

    def parse_tokenized(self, token_lists, metadata=None, newpars=None):
        """One sentence per item, already tokenized (list of token strings, or a whitespace-separated string)."""
        sents, flags = [], []
        for i, toks in enumerate(token_lists):
            line = toks if isinstance(toks, str) else " ".join(toks)
            if line.split():
                sents.append(formats.tokenized_sentence(line, formats.metadata_comments(
                    metadata[i] if metadata else None)))
                flags.append(bool(newpars and newpars[i]))
        return self._finish(sents, flags)

    def parse_conllu(self, conllu, keep=("misc",)):
        """CoNLL-U string, path-like file object or list of Sentences. keep: subset of formats.KEEP; tokens and
        comments are always kept."""
        if isinstance(conllu, str):
            conllu = io.StringIO(conllu)
        sents = read_conllu(conllu) if not isinstance(conllu, list) else conllu
        bad = set(keep) - set(formats.KEEP)
        if bad:
            raise ValueError(f"unknown keep option(s) {sorted(bad)}; choose from {formats.KEEP}")
        pred = self._predict(sents, keep_words="words" in keep)
        return formats.merge_kept(sents, pred, keep)

    def parse_lines(self, text, fmt, comment_lines=True):
        """Line formats ('sentences', 'tokenized') from a string, with '# ' comment lines and blank-line paragraphs."""
        rows = formats.read_lines(text, comment_lines)
        lines, meta, pars = [r[2] for r in rows], [r[0] for r in rows], [r[1] for r in rows]
        if fmt == "tokenized":
            return self.parse_tokenized(lines, meta, pars)
        return self.parse_sentences(lines, meta, pars)

    def _finish(self, sents, newpars=None):
        return formats.finalize(self._predict(sents), newpars)

    @staticmethod
    def to_string(sents):
        f = io.StringIO()
        write_conllu(sents, f)
        return f.getvalue()
