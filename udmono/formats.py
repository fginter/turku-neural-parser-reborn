"""Input formats and metadata for the pipeline (no torch here, unit-testable).

Formats:
  text       raw text; the segmenter finds sentences and tokens
  sentences  one sentence per line, raw; the segmenter finds tokens only
  tokenized  one sentence per line, tokens separated by whitespace
  conllu     CoNLL-U; tokens (and with --keep, more) are taken from the input
In the line formats and (with comment_lines) in text, a line starting with "# " (or a bare "#") is a comment: it is
copied to the next sentence. A blank line in the line formats, or a blank line in text, starts a new paragraph
("# newpar" on its first sentence, only if the input has paragraph breaks at all).
"""
from .conllu import HEAD, MISC, Sentence, Token, Word

FORMATS = ("text", "sentences", "tokenized", "conllu")
KEEP = ("words", "upos", "xpos", "feats", "lemma", "tree", "deps", "misc")
_COL = {"upos": 3, "xpos": 4, "feats": 5, "lemma": 2}


def is_comment(line):
    """A metadata line: "# ..." or a bare "#" (not "#hashtag", which is text)."""
    return line == "#" or line.startswith("# ")


def metadata_comments(meta):
    """dict -> ['# key = value', ...]; a list of strings is taken as comment lines (a '# ' is added if missing)."""
    if not meta:
        return []
    if isinstance(meta, dict):
        return [f"# {k} = {v}" for k, v in meta.items()]
    return [m if is_comment(m) else "# " + m for m in meta]


def read_lines(text, comment_lines=True):
    """Line formats -> list of (comments, newpar, line) for each non-empty, non-comment line."""
    out, pend, newpar, any_blank = [], [], False, False
    for line in text.splitlines():
        if comment_lines and is_comment(line.rstrip()):
            pend.append(line.rstrip())
        elif not line.strip():
            newpar, any_blank = True, True
        else:
            out.append((pend, newpar or not out, line))
            pend, newpar = [], False
    if not any_blank:  # no blank lines at all: no paragraph marks (not even on the first line)
        out = [(c, False, l) for c, _, l in out]
    return out


def split_text_blocks(text, comment_lines):
    """Raw text -> list of (comments, block text). Without comment_lines the whole text is one block; with it,
    comment lines cut the text and attach to the first sentence of the following block. Comments after the last
    sentence come back as a final block with empty text (the caller appends them to the last sentence)."""
    if not comment_lines:
        return [([], text)]
    blocks, pend, cur = [], [], []
    for line in text.splitlines(keepends=True):
        if is_comment(line.rstrip("\r\n")):
            if cur:
                blocks.append((pend, "".join(cur)))
                pend, cur = [], []
            pend.append(line.rstrip("\r\n"))
        else:
            cur.append(line)
    blocks.append((pend, "".join(cur)))
    return blocks


def tokenized_sentence(line, comments):
    """A pre-tokenized line -> Sentence of single-word tokens with a placeholder tree (all attached to the first
    word), which the parser replaces. No SpaceAfter=No: the reconstructed text has spaces between all tokens."""
    toks = line.split()
    cols = lambda i, f: [str(i + 1), f, "_", "_", "_", "_", "0" if i == 0 else "1", "root" if i == 0 else "dep", "_", "_"]
    return Sentence(list(comments), [Token(f, "_", [Word(cols(i, f))]) for i, f in enumerate(toks)])


def finalize(sents, newpars=None):
    """Ensure every sentence has # sent_id and # text (input-given ones win) and add # newpar where flagged.
    Comment order: # newdoc, # newpar, the other given comments, # sent_id, # text."""
    for k, s in enumerate(sents):
        keys = {c[2:].split("=")[0].strip() for c in s.comments if c.startswith("# ") and "=" in c}
        texts = [c for c in s.comments if c.startswith("# text = ")]
        rest = [c for c in s.comments if not c.startswith("# text = ")]
        if newpars and newpars[k] and not any(c.startswith("# newpar") for c in rest):
            nd = sum(1 for c in rest if c.startswith("# newdoc"))  # UD order: newdoc, newpar, the rest
            rest = rest[:nd] + ["# newpar"] + rest[nd:]
        head = []
        if "sent_id" not in keys:
            rest.append(f"# sent_id = {k + 1}")
        if not texts:
            parts = []
            for i, t in enumerate(s.tokens):
                parts.append(t.form)
                if t.space_after and i < len(s.tokens) - 1:
                    parts.append(" ")
            texts = ["# text = " + "".join(parts)]
        s.comments = head + rest + texts
    return sents


def _valid_tree(heads):
    """heads[i] = head of word i+1 (0 = ROOT, -1 = missing): exactly one root, all heads in range, no cycles."""
    n = len(heads)
    if not heads or any(h < 0 or h > n for h in heads) or sum(1 for h in heads if h == 0) != 1:
        return False
    for d in range(1, n + 1):
        seen, v = set(), d
        while v != 0:  # walk up from each word: must reach ROOT without revisiting a word
            if v in seen:
                return False
            seen.add(v)
            v = heads[v - 1]
    return True


def merge_kept(inp, pred, keep):
    """Copy kept columns from input sentences into predictions. Word-level columns are copied per token only where
    the input and the prediction split the token into the same number of words (always true with 'words'). 'tree'
    keeps HEAD/DEPREL only if the input has a complete valid tree and the words align 1:1. Kept columns are copied
    verbatim, '_' included (in UD '_' is a value, e.g. FEATS '_' = no features): keep only columns that are annotated.
    Empty nodes (enhanced UD) are kept with 'deps' (and an aligned word split, e.g. 'words,deps'), else dropped."""
    keep = set(keep)
    for s_in, s_out in zip(inp, pred):
        aligned = len(s_in.tokens) == len(s_out.tokens) and all(
            len(a.words) == len(b.words) for a, b in zip(s_in.tokens, s_out.tokens))
        for a, b in zip(s_in.tokens, s_out.tokens):  # word-level columns, per token
            if len(a.words) != len(b.words):
                continue
            for wa, wb in zip(a.words, b.words):
                for name, ci in _COL.items():
                    if name in keep:
                        wb.cols[ci] = wa.cols[ci]
                if "misc" in keep and b.is_mwt:  # word MISC inside an MWT (token MISC is always the input's)
                    wb.cols[MISC] = wa.cols[MISC]
        if "deps" in keep and aligned:  # enhanced graph refers to word ids: only with a 1:1 word alignment
            for wa, wb in zip(s_in.words, s_out.words):
                wb.cols[8] = wa.cols[8]
            s_out.empties = list(s_in.empties)  # empty nodes belong to the enhanced graph
        if "tree" in keep and aligned:
            heads = [w.head for w in s_in.words]
            if _valid_tree(heads):
                for wa, wb in zip(s_in.words, s_out.words):
                    wb.cols[HEAD], wb.cols[7] = wa.cols[HEAD], wa.cols[7]
    return pred
