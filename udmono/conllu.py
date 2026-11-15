"""Minimal CoNLL-U reader/writer. No third-party dependencies.

A Sentence holds comments and a list of surface Tokens; each Token holds one or
more syntactic Words (more than one = multiword token). Empty nodes (ID with '.', enhanced UD) are kept aside
in Sentence.empties as (preceding word id, columns) and written back after that word; they are not Words.
"""

ID, FORM, LEMMA, UPOS, XPOS, FEATS, HEAD, DEPREL, DEPS, MISC = range(10)


class Word:
    __slots__ = ("cols",)

    def __init__(self, cols):
        self.cols = cols  # list of 10 strings

    form = property(lambda s: s.cols[FORM])
    lemma = property(lambda s: s.cols[LEMMA])
    upos = property(lambda s: s.cols[UPOS])
    xpos = property(lambda s: s.cols[XPOS])
    feats = property(lambda s: s.cols[FEATS])
    deprel = property(lambda s: s.cols[DEPREL])

    @property
    def head(self):
        return int(self.cols[HEAD]) if self.cols[HEAD].isdigit() else -1


class Token:
    __slots__ = ("form", "misc", "words")

    def __init__(self, form, misc, words):
        self.form, self.misc, self.words = form, misc, words

    @property
    def is_mwt(self):
        return len(self.words) > 1

    @property
    def space_after(self):
        return "SpaceAfter=No" not in self.misc.split("|")


class Sentence:
    __slots__ = ("comments", "tokens", "empties")

    def __init__(self, comments, tokens, empties=None):
        self.comments, self.tokens = comments, tokens
        self.empties = empties if empties is not None else []  # [(word id it follows, 10 columns)]

    @property
    def words(self):
        return [w for t in self.tokens for w in t.words]

    def text_and_spans(self):
        """Reconstruct text from token forms + SpaceAfter; return (text, [(start,end)])."""
        parts, spans, pos = [], [], 0
        for i, t in enumerate(self.tokens):
            spans.append((pos, pos + len(t.form)))
            parts.append(t.form)
            pos += len(t.form)
            if t.space_after and i < len(self.tokens) - 1:
                parts.append(" ")
                pos += 1
        return "".join(parts), spans


def read_conllu(path):
    """path or text file object"""
    if hasattr(path, "read"):
        return _read(path, getattr(path, "name", "<stream>"))
    with open(path, encoding="utf-8") as f:
        return _read(f, path)


def _read(f, path):
    sents, comments, tokens, empties, pending = [], [], [], [], None  # pending = [end_id, Token]
    for line in f:
        line = line.rstrip("\n")
        if not line:
            if tokens:
                sents.append(Sentence(comments, tokens, empties))
            comments, tokens, empties, pending = [], [], [], None
            continue
        if line.startswith("#"):
            comments.append(line)
            continue
        cols = line.split("\t")
        if len(cols) != 10:
            raise ValueError(f"{path}: bad line: {line!r}")
        if "." in cols[ID]:
            empties.append((int(cols[ID].split(".")[0]), cols))
            continue
        if "-" in cols[ID]:
            a, b = cols[ID].split("-")
            tok = Token(cols[FORM], cols[MISC], [])
            tokens.append(tok)
            pending = [int(b), tok]
            continue
        wid = int(cols[ID])
        w = Word(cols)
        if pending is not None and wid <= pending[0]:
            pending[1].words.append(w)
            if wid == pending[0]:
                pending = None
        else:
            tokens.append(Token(cols[FORM], cols[MISC], [w]))
    if tokens:
        sents.append(Sentence(comments, tokens, empties))
    return sents


def write_conllu(sents, path_or_file):
    close = False
    f = path_or_file
    if isinstance(path_or_file, str):
        f, close = open(path_or_file, "w", encoding="utf-8"), True
    for s in sents:
        for c in s.comments:
            print(c, file=f)
        after = {}
        for k, cols in s.empties:
            after.setdefault(k, []).append(cols)
        for cols in after.get(0, ()):
            print("\t".join(cols), file=f)
        wid = 1
        for t in s.tokens:
            if t.is_mwt:
                print(f"{wid}-{wid + len(t.words) - 1}\t{t.form}\t_\t_\t_\t_\t_\t_\t_\t{t.misc or '_'}", file=f)
            for w in t.words:
                cols = list(w.cols)
                cols[ID] = str(wid)
                if not t.is_mwt:
                    cols[MISC] = t.misc or "_"
                print("\t".join(cols), file=f)
                for e in after.get(wid, ()):
                    print("\t".join(e), file=f)
                wid += 1
        print(file=f)
    if close:
        f.close()
