"""Raw text <-> UD tokens for the segmenter: alignment of a release .txt to its CoNLL-U, per-char labels,
whitespace-normalized encoder text with subword offsets, and inference windows. No torch here."""
# per-char segmenter labels
O, T, S = 0, 1, 2  # not a token end / token end / token end that also ends the sentence
# whitespace type of the gap before or after a char
WS_NONE, WS_SPACE, WS_NEWLINE, WS_BLANK = 0, 1, 2, 3


def is_cjk(ch):
    """Chars of scripts written without spaces between words (CJK ideographs, kana, fullwidth forms, Thai...)."""
    o = ord(ch)
    return (0x2E80 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0xFF00 <= o <= 0xFFEF or 0x20000 <= o <= 0x3FFFF
            or 0x0E00 <= o <= 0x0EFF or 0x1000 <= o <= 0x109F or 0x1780 <= o <= 0x17FF)


class AlignError(ValueError):
    """The CoNLL-U tokens do not match the raw text (the treebank's .txt and .conllu disagree)."""


def align(text, sents):
    """Find each surface token of sents in text, in order. Whitespace inside a token form matches any whitespace
    run in text (wrapped lines). Returns, per sentence, a list of (start, end) char spans."""
    p, n = 0, len(text)
    out = []
    for si, s in enumerate(sents):
        spans = []
        for t in s.tokens:  # skip whitespace, then match the form char by char
            while p < n and text[p].isspace():
                p += 1
            a = p
            form = t.form
            i = 0
            while i < len(form):
                if form[i].isspace():
                    if p >= n or not text[p].isspace():
                        raise AlignError(_ctx(text, p, si, form))
                    while i < len(form) and form[i].isspace():
                        i += 1
                    while p < n and text[p].isspace():
                        p += 1
                elif p < n and text[p] == form[i]:
                    i += 1
                    p += 1
                elif 0 < i and p < n and text[p].isspace():  # line wrap inside a token (zh/ja: no spaces)
                    while p < n and text[p].isspace():
                        p += 1
                else:
                    raise AlignError(_ctx(text, p, si, form))
            spans.append((a, p))
        out.append(spans)
    if text[p:].strip():
        raise AlignError(f"unaligned text left at {p}: {text[p:p + 60]!r}")
    return out


def _ctx(text, p, si, form):
    """Error message with 30 chars of text on each side of the failure point."""
    return f"sentence {si}: token {form!r} not found at {p}: {text[max(0, p - 30):p]!r} | {text[p:p + 30]!r}"


def char_labels(n, spans):
    """Per-char labels (bytearray of length n) from align() output."""
    lab = bytearray(n)
    for sent in spans:
        for _, b in sent:
            lab[b - 1] = T
        if sent:
            lab[sent[-1][1] - 1] = S
    return lab


def ws_types(text):
    """For each char: whitespace type of the gap before it and after it (two bytearrays)."""
    n = len(text)
    before, after = bytearray(n), bytearray(n)
    i = 0
    while i < n:
        if not text[i].isspace():
            i += 1
            continue
        j = i
        while j < n and text[j].isspace():
            j += 1
        nl = text.count("\n", i, j)
        typ = WS_BLANK if nl >= 2 else WS_NEWLINE if nl == 1 else WS_SPACE
        if i > 0:
            after[i - 1] = typ
        if j < n:
            before[j] = typ
        i = j
    return before, after


class RawDoc:
    """A raw text stream prepared for the encoder: whitespace runs shown to the tokenizer as one space, subword
    ids with their char spans in the ORIGINAL text, and char -> subword map (whitespace -> preceding subword)."""

    def __init__(self, text, tok, chunk=20000):
        """text: the raw text; tok: a fast tokenizer (offset mapping); chunk: characters per tokenizer call.
        Sets ids (subword ids), spans ((start, end) in text per subword) and char_sub (subword index per char)."""
        self.text = text
        norm, nmap = [], []  # normalized chars and their positions in text
        n = len(text)
        i = 0
        while i < n:
            if not text[i].isspace():
                norm.append(text[i])
                nmap.append(i)
                i += 1
                continue
            j = i
            while j < n and text[j].isspace():
                j += 1
            # a run becomes one space, except a line wrap between CJK chars (zh/ja wrap without spaces)
            if norm and j < n and not (text[i:j] == "\n" and is_cjk(text[i - 1]) and is_cjk(text[j])):
                norm.append(" ")
                nmap.append(i)
            i = j
        norm = "".join(norm)
        ids, spans = [], []
        st = 0
        while st < len(norm):  # tokenize in chunks cut at spaces; offsets are made global
            en = min(len(norm), st + chunk)
            if en < len(norm):
                cut = norm.rfind(" ", st, en)
                en = cut + 1 if cut > st else en
            enc = tok(norm[st:en], add_special_tokens=False, return_offsets_mapping=True)
            for sid, (a, b) in zip(enc["input_ids"], enc["offset_mapping"]):
                if b > a and norm[st + a:st + b].strip():  # drop subwords that cover nothing or only a space
                    a2, b2 = st + a, st + b
                    while norm[a2] == " ":  # sentencepiece "▁x" offsets may include the space
                        a2 += 1
                    ids.append(sid)
                    spans.append((nmap[a2], nmap[b2 - 1] + 1))
            st = en
        self.ids, self.spans = ids, spans
        c2s = [-1] * len(text)
        for k, (a, b) in enumerate(spans):
            for c in range(a, b):
                c2s[c] = k
        last = 0
        for c in range(len(text)):  # chars outside any subword (whitespace, dropped chars) -> preceding subword
            if c2s[c] < 0:
                c2s[c] = last
            else:
                last = c2s[c]
        self.char_sub = c2s

    def window(self, s0, n_sub):
        """Subwords [s0, s0+n_sub) and the char range they cover: (ids, char_start, char_end). The range runs to the
        next window subword's start, so whitespace after the last subword belongs to this window."""
        s1 = min(len(self.ids), s0 + n_sub)
        a = self.spans[s0][0] if s0 > 0 else 0
        b = self.spans[s1][0] if s1 < len(self.ids) else len(self.text)
        return self.ids[s0:s1], a, b

    def predict_windows(self, n_sub=510, stride=384):
        """Inference windows covering the document; each char is assigned to the window where it is most
        central. Yields (s0, char_start, char_end, own_start, own_end) with own_* the chars it labels."""
        starts = list(range(0, max(1, len(self.ids) - n_sub + stride), stride))  # last window reaches the end
        bounds = [(s0,) + self.window(s0, n_sub)[1:] for s0 in starts]
        # consecutive windows overlap; each overlap is split at its middle: (next window's start + this one's end) / 2
        cuts = [0] + [(a2 + b1) // 2 for (_, _, b1), (_, a2, _) in zip(bounds, bounds[1:])] + [len(self.text)]
        for k, (s0, a, b) in enumerate(bounds):
            yield s0, a, b, cuts[k], cuts[k + 1]
