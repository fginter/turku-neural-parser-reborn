"""Segmenter: raw text -> sentences of tokens.

Each character gets a label (rawtext.py): O (inside a token), T (last char of a token), S (last char of a token
that ends a sentence). Labelling characters, not subwords, is necessary because UD token boundaries often fall
inside a subword ("can't" -> "ca" "n't", Chinese without spaces). Per character, the vector of its subword (from the
encoder) is combined with features the subword vector cannot carry: the character itself (hashed), its position in
the subword, and the whitespace before and after it (none / space / newline / blank line); two residual
convolutions over neighbouring characters then predict the label. Long documents are labelled in overlapping
windows (rawtext.RawDoc.predict_windows), each character taken from the window where it is most central.
Design notes: STAGE2.md.
"""
import random
import unicodedata

from .conllu import Sentence, Token, Word
from .rawtext import O, S, T, RawDoc, is_cjk, ws_types

N_CHAR_BUCKETS = 16384  # characters are hashed (code point mod N): no vocabulary, any script works
FORCED_BREAKS = [0]  # sentence breaks forced by decode()'s max_tokens guard
POS_ALONE, POS_FIRST, POS_INSIDE, POS_LAST, POS_OUT = range(5)  # char position in its subword; OUT = whitespace


def char_feats(doc, s0, s1, a, b):
    """Features of chars [a, b) of doc for the subword window [s0, s1): (rel subword idx, char bucket,
    pos-in-subword, ws before, ws after), each a list of length b - a."""
    before, after = doc.ws_before, doc.ws_after
    sub, cid, pos = [], [], []
    for c in range(a, b):
        k = doc.char_sub[c]
        sa, sb = doc.spans[k]
        sub.append(min(max(k - s0, 0), s1 - s0 - 1))  # whitespace chars belong to a neighbouring subword; clamp
        cid.append(ord(doc.text[c]) % N_CHAR_BUCKETS)
        if not sa <= c < sb:  # c is not inside its subword's span: whitespace
            pos.append(POS_OUT)
        elif sb - sa == 1:
            pos.append(POS_ALONE)
        else:
            pos.append(POS_FIRST if c == sa else POS_LAST if c == sb - 1 else POS_INSIDE)
    return sub, cid, pos, list(before[a:b]), list(after[a:b])


def prepare(doc):
    """Attach the per-char whitespace features (ws_before, ws_after) that char_feats reads; returns doc."""
    doc.ws_before, doc.ws_after = ws_types(doc.text)
    return doc


# ---- training samples ----------------------------------------------------------------------------------------
def _sent_starts(text, lab):
    """Indices of the first non-space char after each S."""
    out, want = [], True
    for i, ch in enumerate(text):
        if want and not ch.isspace():
            out.append(i)
            want = False
        if lab[i] == S:
            want = True
    return out


def punct_end_rate(text, lab):
    """Share of sentence ends (S labels) whose last char is punctuation."""
    ends = [i for i, x in enumerate(lab) if x == S]
    return sum(1 for i in ends if unicodedata.category(text[i]).startswith("P")) / max(1, len(ends))


def augment(text, lab, rng, p=0.1, drop_punct=True):
    """Noise for robustness beyond the benchmark layout; text and per-char labels stay aligned.
    UD .txt files are tidy (one paragraph per line, sentences punctuated and capitalized). Real input is not, so
    the segmenter must not learn "newline = sentence end" or "capital letter = sentence start" as hard rules."""
    t, l = list(text), list(lab)
    if rng.random() < p:  # re-flow whitespace: unwrap, re-wrap at a random width, paragraph breaks
        for i, ch in enumerate(t):
            if ch == "\n":
                t[i] = " "
        if rng.random() < 0.5:
            w, col = rng.randint(30, 120), 0
            for i, ch in enumerate(t):
                col += 1
                if ch == " " and col > w:
                    t[i], col = "\n", 0
        else:
            for i in range(len(t) - 1, -1, -1):
                if l[i] == S and i + 1 < len(t) and t[i + 1] == " " and rng.random() < 0.3:
                    t[i + 1] = "\n"
                    t.insert(i + 1, "\n")
                    l.insert(i + 1, O)
    if rng.random() < p and drop_punct:  # drop sentence-final punctuation tokens (rng call kept: same stream)
        i = len(t) - 1
        while i > 0:
            if l[i] == S and unicodedata.category(t[i]).startswith("P") and (l[i - 1] != O or t[i - 1].isspace()) \
                    and rng.random() < 0.5:
                j = i - 1
                while j >= 0 and t[j].isspace():
                    j -= 1
                if j >= 0 and l[j] != O:
                    l[j] = S
                    del t[j + 1:i + 1], l[j + 1:i + 1]
                    i = j
            i -= 1
    if rng.random() < p:  # lowercase sentence starts
        for i in _sent_starts(t, l):
            lo = t[i].lower()
            if len(lo) == 1 and rng.random() < 0.5:
                t[i] = lo
    r = rng.random()
    if r < p / 2 or p / 2 <= r < p:  # whole-window case change
        f = str.upper if r < p / 2 else str.lower
        t = [f(ch) if len(f(ch)) == 1 else ch for ch in t]
    return "".join(t), bytes(l)


def sample(text, lab, tok, n_sub, chars_per_sub, rng, p_aug=0.1, edge=2, drop_punct=True):
    """A random training window: slice the stream, augment, tokenize, cut to n_sub subwords.
    Returns (ids, feats, labels) with label -100 on chars of the first/last `edge` subwords (cut tokens)."""
    # slice enough characters for n_sub subwords (+30%: subword density varies), from a random start
    L = int(1.3 * n_sub * chars_per_sub) + 16
    st = rng.randrange(max(1, len(text) - L))
    t, l = augment(text[st:st + L], lab[st:st + L], rng, p_aug, drop_punct)
    doc = prepare(RawDoc(t, tok))
    if not doc.ids:
        return None
    s1 = min(len(doc.ids), n_sub)
    ids, a, b = doc.window(0, s1)
    feats = char_feats(doc, 0, s1, a, b)
    y = list(l[a:b])
    # the slice may cut a token at either end: no loss on the first/last `edge` subwords unless the slice is at the
    # very start/end of the stream
    lo = doc.spans[min(edge, s1 - 1)][0] if st > 0 else a
    hi = doc.spans[max(s1 - edge, 0)][0] if s1 < len(doc.ids) or st + L < len(text) else b
    for c in range(a, b):
        if not lo <= c < hi:
            y[c - a] = -100
    return ids, feats, y


# ---- decoding --------------------------------------------------------------------------------------------------
def _clean(s):
    """Token form / sentence text: whitespace runs -> one space, wrap newlines between CJK chars removed."""
    out, i, n = [], 0, len(s)
    while i < n:
        if not s[i].isspace():
            out.append(s[i])
            i += 1
            continue
        j = i
        while j < n and s[j].isspace():
            j += 1
        if out and j < n and not (s[i:j] == "\n" and is_cjk(s[i - 1]) and is_cjk(s[j])):
            out.append(" ")
        i = j
    return "".join(out)


def decode(text, lab, max_tokens=300):
    """Per-char labels -> list of sentences, each a list of (start, end) token spans in text. Whitespace is never
    part of a token. A sentence is force-ended after max_tokens tokens, so text without any predicted sentence end
    (a list, a table, junk) cannot become one huge sentence for the parser."""
    sents, cur, start = [], [], None
    n = len(text)
    for i in range(n):
        if start is None:
            if text[i].isspace():
                if lab[i] == S and cur:  # sentence end predicted on whitespace after a token
                    sents.append(cur)
                    cur = []
                continue
            start = i
        if lab[i] != O or i == n - 1:  # token ends here (T or S, or end of text): trim trailing whitespace
            e = i + 1
            while e > start and text[e - 1].isspace():
                e -= 1
            if e > start:
                cur.append((start, e))
            start = None
            if len(cur) >= max_tokens:
                FORCED_BREAKS[0] += 1
            if (lab[i] == S or len(cur) >= max_tokens) and cur:
                sents.append(cur)
                cur = []
    if cur:
        sents.append(cur)
    return sents


def to_conllu(text, sents, doc_id=None):
    """Token-only CoNLL-U sentences (one word per token, flat tree) with # text and SpaceAfter=No."""
    out = []
    for k, sp in enumerate(sents):
        comments = [f"# sent_id = {k + 1}", "# text = " + _clean(text[sp[0][0]:sp[-1][1]])]
        if k == 0 and doc_id:
            comments.insert(0, f"# newdoc id = {doc_id}")
        toks = []
        for i, (a, b) in enumerate(sp):
            no_space = b < len(text) and not text[b].isspace()  # next char is not whitespace: SpaceAfter=No
            cols = [str(i + 1), _clean(text[a:b]), "_", "_", "_", "_", "0" if i == 0 else "1",
                    "root" if i == 0 else "dep", "_", "SpaceAfter=No" if no_space else "_"]
            toks.append(Token(cols[1], cols[9], [Word(cols)]))
        out.append(Sentence(comments, toks))
    return out


# ---- model -----------------------------------------------------------------------------------------------------
def build_model(cfg, load_pretrained=True, encoder=None):
    """The segmenter model (an nn.Module defined here so that torch is imported only when needed).
    cfg: the run config (encoder, lora_r, seg_dim, dropout); load_pretrained=False builds the encoder from its config
    only. encoder: an existing (peft-wrapped) encoder to share instead of building one (see packs.Store)."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoModel
    from .model import ScalarMix

    class SegModel(nn.Module):
        """Encoder (LoRA) + layer mix -> subword vectors projected to h; per char: its subword's vector + char,
        position and whitespace embeddings -> two residual 1-D convolutions (width 5) -> O/T/S logits."""

        def __init__(self):
            super().__init__()
            ecfg = encoder.config if encoder is not None else AutoConfig.from_pretrained(cfg["encoder"])
            if encoder is not None:
                enc = encoder
            else:
                enc = AutoModel.from_pretrained(cfg["encoder"]) if load_pretrained else AutoModel.from_config(ecfg)
            if encoder is None:
                from peft import LoraConfig, get_peft_model
                enc = get_peft_model(enc, LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"],
                                                     lora_dropout=0.05, target_modules="all-linear"))
            self.encoder = enc
            d, h = ecfg.hidden_size, cfg.get("seg_dim", 256)
            self.d = d
            self.mix = ScalarMix(ecfg.num_hidden_layers + 1)
            self.sub_proj = nn.Linear(d, h)
            self.char_emb = nn.Embedding(N_CHAR_BUCKETS, h)
            self.pos_emb = nn.Embedding(5, h)
            self.wsb_emb = nn.Embedding(4, h)
            self.wsa_emb = nn.Embedding(4, h)
            self.drop = nn.Dropout(cfg.get("dropout", 0.2))
            self.conv1 = nn.Conv1d(h, h, 5, padding=2)
            self.conv2 = nn.Conv1d(h, h, 5, padding=2)
            self.out = nn.Linear(h, 3)

        @property
        def device(self):
            """Device of the model's own layers."""
            return self.out.weight.device

        def forward(self, batch, prefix, suffix, pad_id):
            """batch: list of (ids, feats). Returns logits (B, C, 3) float and char mask (B, C)."""
            dev = self.device
            rows = [prefix + ids + suffix for ids, _ in batch]
            Ls = max(len(r) for r in rows)
            ids = torch.tensor([r + [pad_id] * (Ls - len(r)) for r in rows], device=dev)
            am = torch.tensor([[1] * len(r) + [0] * (Ls - len(r)) for r in rows], device=dev)
            hs = self.encoder(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
            sv = self.sub_proj(self.drop(self.mix(hs)))  # (B, Ls, h)
            C = max(len(f[0]) for _, f in batch)
            P = len(prefix)

            def pad(j, v=0):  # feature j of every window, padded to C chars -> (B, C) tensor
                return torch.tensor([f[j] + [v] * (C - len(f[j])) for _, f in batch], device=dev)
            # each char picks its subword's vector (shifted by the prefix specials) and adds its own features
            sub = pad(0) + P
            x = sv[torch.arange(len(batch), device=dev).unsqueeze(1), sub]
            x = x + (self.char_emb(pad(1)) + self.pos_emb(pad(2)) + self.wsb_emb(pad(3))
                     + self.wsa_emb(pad(4))).to(x.dtype)
            cmask = torch.tensor([[1] * len(f[0]) + [0] * (C - len(f[0])) for _, f in batch], device=dev).bool()
            # (B, C, h) -> (B, h, C) for Conv1d; two residual conv blocks look at +-2 chars each (+-4 together)
            x = self.drop(x).transpose(1, 2)
            x = x + nn.functional.gelu(self.conv1(x))
            x = self.drop(x)
            x = x + nn.functional.gelu(self.conv2(x))
            return self.out(x.transpose(1, 2)).float(), cmask

    return SegModel()


def predict_doc(model, doc, prefix, suffix, pad_id, n_sub=510, stride=384, batch_size=16):
    """Per-char labels (bytearray of O/T/S) for a whole RawDoc (prepared), each char from the window where it is most
    central. Windows of n_sub subwords every stride subwords (RawDoc.predict_windows), batch_size windows at a time.
    prefix/suffix/pad_id: the tokenizer's special tokens (data.Aligner)."""
    import torch
    from .precision import autocast
    lab = bytearray(len(doc.text))
    if not doc.ids:
        return lab
    wins = []
    for s0, a, b, oa, ob in doc.predict_windows(n_sub, stride):
        s1 = min(len(doc.ids), s0 + n_sub)
        wins.append((doc.ids[s0:s1], char_feats(doc, s0, s1, a, b), a, oa, ob))
    model.eval()
    dev = model.device
    with torch.no_grad(), autocast(dev):
        for k in range(0, len(wins), batch_size):
            chunk = wins[k:k + batch_size]
            logits, _ = model([(w[0], w[1]) for w in chunk], prefix, suffix, pad_id)
            pred = logits.argmax(-1).tolist()
            for (_, _, a, oa, ob), pr in zip(chunk, pred):  # keep only the window's own chars [oa, ob)
                for c in range(oa, ob):
                    lab[c] = pr[c - a]
    return lab
