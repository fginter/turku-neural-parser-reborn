"""Input formats and metadata for the pipeline (no torch here, unit-testable).

Formats:
  text       raw text; the segmenter finds sentences and tokens
  sentences  one sentence per line, raw; the segmenter finds tokens only
  tokenized  one sentence per line, tokens separated by whitespace
  conllu     CoNLL-U; tokens (and with --keep, more) are taken from the input
In the line formats and (with comment_lines) in text, a line starting with "# " (or a bare "#") is a comment: it is
copied to the next sentence. A blank line in the line formats, or a blank line in text, starts a new paragraph
("# newpar" on its first sentence, only if the input has paragraph breaks at all).

Large inputs are parsed piece by piece (chunk_bounds; Pipeline.stream): pieces of about CHUNK_CHARS characters cut
at a blank line where possible, so memory does not grow with the input and output is written as it is produced.
"""
from .conllu import HEAD, MISC, Sentence, Token, Word

FORMATS = ("text", "sentences", "tokenized", "conllu")
KEEP = ("words", "upos", "xpos", "feats", "lemma", "tree", "deps", "misc")
_COL = {"upos": 3, "xpos": 4, "feats": 5, "lemma": 2}
# Input piece size for streaming (characters). Equal to seg_train.SEG_SLICE_CHARS, and raw text is cut at the same
# points as seg_train.slice_bounds, so each piece is segmented in one slice exactly as the whole text would be.
CHUNK_CHARS = 200_000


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


def read_lines(text, comment_lines=True, first=True, any_blank=None):
    """Line formats -> list of (comments, newpar, line) for each non-empty, non-comment line.
    For a later piece of a longer input (streaming): first=False (its first line starts a paragraph only after a
    blank line) and any_blank = has_blank_lines(whole input)."""
    out, pend, newpar, seen_blank = [], [], False, False
    for line in text.splitlines():
        if comment_lines and is_comment(line.rstrip()):
            pend.append(line.rstrip())
        elif not line.strip():
            newpar, seen_blank = True, True
        else:
            out.append((pend, newpar or (first and not out), line))
            pend, newpar = [], False
    if not (seen_blank if any_blank is None else any_blank):  # no blank lines: no paragraph marks at all
        out = [(c, False, l) for c, _, l in out]
    return out


def has_blank_lines(text):
    """Line formats: does the input have a blank line anywhere (then paragraphs are marked)?"""
    return any(not line.strip() for line in text.splitlines())


def has_paragraphs(text, comment_lines):
    """Text format: does the input have a paragraph break (a blank line inside a text block) anywhere?"""
    return any("\n\n" in b.replace("\r\n", "\n") for _, b in split_text_blocks(text, comment_lines))


def chunk_bounds(text, unit="text", size=CHUNK_CHARS, comment_lines=False):
    """Cut points [0, ..., len(text)] splitting an input into pieces that are parsed one at a time. Each cut is
    searched in the last fifth of a piece of at most `size` characters: the last blank line first, then
      text:   (with comment_lines) a line end, then any whitespace; a hard cut only if there is none. Without
              comment_lines these are exactly seg_train.slice_bounds' cut points. Cuts are at a "\n" or space, which
              starts the next piece, so a blank line before a paragraph stays visible to it.
      lines:  a line end; never inside a line (a longer line makes a longer piece). Cuts are at line starts.
      conllu: only after a blank line, i.e. never inside a sentence (a longer sentence makes a longer piece).
    comment_lines (text; always for lines): comment lines just before a cut move to the next piece, with the sentence
    they belong to. No character is skipped or repeated: the pieces concatenate to the text."""
    n, a, cuts = len(text), 0, [0]
    lines = unit == "lines" or comment_lines
    while n - a > size:
        lo, hi = a + size * 4 // 5, a + size
        e = text.rfind("\n\n", lo, hi)  # e: the "\n" ending the line before the cut, if the cut is at a line end
        if unit == "conllu":
            if e < 0:
                e = text.find("\n\n", hi)
            c = n if e < 0 else e + 2
        else:
            if e < 0 and lines:
                e = text.rfind("\n", lo, hi)
            if e < 0 and unit == "lines":
                e = text.find("\n", hi)
            if e >= 0 and comment_lines:
                e = _before_comments(text, a, e)
            if e >= 0:
                c = e + 1 if unit == "lines" else e
            else:  # text without a line end in the window: any whitespace, else a hard cut
                c = next((i for i in range(hi - 1, lo - 1, -1) if text[i].isspace()), hi)
                if comment_lines and is_comment(text[text.rfind("\n", a, c) + 1:c + 2].rstrip()):
                    # never inside a comment line (a very long one): cut after it instead
                    e = text.find("\n", c)
                    c = n if e < 0 else e
        c = max(c, a + 1) if c < n else n
        cuts.append(c)
        a = c
    if cuts[-1] != n:
        cuts.append(n)
    return cuts


def _before_comments(text, a, e):
    """e: index of a "\n" in text[a:]. Move it back past the comment and blank lines that end at e, so that they
    go to the next piece (comments belong to the sentence after them; a blank line before them marks its paragraph);
    returns the new "\n" index (e itself if there are none, or if everything back to a is such lines)."""
    best, end = e, e
    while end > a:
        k = text.rfind("\n", a, end)
        start = k + 1 if k >= 0 else a  # start of the line that ends at end
        line = text[start:end].rstrip()
        if line and not is_comment(line):
            return best
        if start - 1 < a:  # the piece would be only comments and blank lines: cut where we are
            return best
        best = end = start - 1
    return best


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


def finalize(sents, newpars=None, start=0):
    """Ensure every sentence has # sent_id and # text (input-given ones win) and add # newpar where flagged.
    Comment order: # newdoc, # newpar, the other given comments, # sent_id, # text. start: number of sentences
    before these ones (a later piece of a streamed input: sent_ids continue)."""
    for k, s in enumerate(sents):
        keys = {c[2:].split("=")[0].strip() for c in s.comments if c.startswith("# ") and "=" in c}
        texts = [c for c in s.comments if c.startswith("# text = ")]
        rest = [c for c in s.comments if not c.startswith("# text = ")]
        if newpars and newpars[k] and not any(c.startswith("# newpar") for c in rest):
            nd = sum(1 for c in rest if c.startswith("# newdoc"))  # UD order: newdoc, newpar, the rest
            rest = rest[:nd] + ["# newpar"] + rest[nd:]
        head = []
        if "sent_id" not in keys:
            rest.append(f"# sent_id = {start + k + 1}")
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
