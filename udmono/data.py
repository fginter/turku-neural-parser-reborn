"""Vocabularies, subword alignment, featurization and batching."""
import json
import random

from .conllu import read_conllu

MAX_PARTS = 4  # part embeddings: 0 = plain word, 1..MAX_PARTS = k-th part of an MWT (capped)


class Vocab:
    def __init__(self, itos=None, specials=("<unk>",)):
        self.itos = list(itos) if itos is not None else list(specials)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def add(self, s):
        if s not in self.stoi:
            self.stoi[s] = len(self.itos)
            self.itos.append(s)
        return self.stoi[s]

    def get(self, s, default=0):
        return self.stoi.get(s, default)

    def __len__(self):
        return len(self.itos)


def parse_feats(s):
    if s in ("_", ""):
        return {}
    out = {}
    for kv in s.split("|"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k] = v
    return out


def format_feats(d):
    if not d:
        return "_"
    return "|".join(f"{k}={d[k]}" for k in sorted(d, key=str.lower))


# ---- character / tag vocab for the lemma & MWT decoder -------------------------
PAD, UNK, BOS, EOS, SEP = 0, 1, 2, 3, 4
CHAR_SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>", "<sep>")
SEP_CHAR = ""  # private-use char joining MWT word forms in decoder targets
TASK_LEMMA, TASK_MWT = "<task:lemma>", "<task:mwt>"


class Vocabs:
    def __init__(self):
        self.upos = Vocab()
        self.xpos = Vocab()
        self.deprel = Vocab()
        self.feats = {}  # name -> Vocab, index 0 = "<none>"
        self.bundles = Vocab(specials=("_",))  # whole FEATS strings (normalized), for the bundle classifier
        self.chars = Vocab(specials=CHAR_SPECIALS)
        self.tags = Vocab(specials=("<unk>", TASK_LEMMA, TASK_MWT))  # decoder source tag symbols

    @property
    def feat_names(self):
        return sorted(self.feats)

    def build(self, sents, lexicon=()):
        for s in sents:
            for t in s.tokens:
                for ch in t.form:
                    self.chars.add(ch)
                for w in t.words:
                    self.upos.add(w.upos)
                    self.xpos.add(w.xpos)
                    self.deprel.add(w.deprel)
                    self.tags.add("UPOS=" + w.upos)
                    self.bundles.add(format_feats(parse_feats(w.feats)))
                    for k, v in parse_feats(w.feats).items():
                        self.feats.setdefault(k, Vocab(specials=("<none>",))).add(v)
                        self.tags.add(f"{k}={v}")
                    for ch in w.form + w.lemma:
                        self.chars.add(ch)
        for form, lemma, upos, feats in lexicon:
            for ch in form + lemma:
                self.chars.add(ch)
        return self

    def to_json(self):
        return {"upos": self.upos.itos, "xpos": self.xpos.itos, "deprel": self.deprel.itos,
                "feats": {k: v.itos for k, v in self.feats.items()}, "bundles": self.bundles.itos,
                "chars": self.chars.itos, "tags": self.tags.itos}

    @classmethod
    def from_json(cls, d):
        v = cls()
        v.upos, v.xpos, v.deprel = Vocab(d["upos"]), Vocab(d["xpos"]), Vocab(d["deprel"])
        v.feats = {k: Vocab(x) for k, x in d["feats"].items()}
        if "bundles" in d:
            v.bundles = Vocab(d["bundles"])
        v.chars, v.tags = Vocab(d["chars"]), Vocab(d["tags"])
        return v

    def tag_ids(self, upos, feats):
        """Decoder conditioning symbols for UPOS (str or None) and FEATS (dict or None)."""
        ids = []
        if upos is not None:
            ids.append(self.tags.get("UPOS=" + upos))
        if feats is not None:
            ids.extend(self.tags.get(f"{k}={v}") for k, v in sorted(feats.items()))
        return ids


def read_lexicon(path):
    """TSV: form, lemma, upos, feats (upos/feats may be '_')."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0] and p[1]:
                out.append((p[0], p[1], p[2] if len(p) > 2 else "_", p[3] if len(p) > 3 else "_"))
    return out


# ---- subword alignment -----------------------------------------------------------
class Aligner:
    """Tokenizes reconstructed sentence text once and maps subwords to UD tokens by char spans."""

    def __init__(self, tokenizer, max_sub_per_token=16):
        assert tokenizer.is_fast, "need a fast tokenizer (offset mapping)"
        self.tok = tokenizer
        self.k = max_sub_per_token
        w = tokenizer("a", add_special_tokens=True)["input_ids"]
        wo = tokenizer("a", add_special_tokens=False)["input_ids"]
        for i in range(len(w) - len(wo) + 1):
            if w[i:i + len(wo)] == wo:
                self.prefix, self.suffix = w[:i], w[i + len(wo):]
                break
        else:
            self.prefix, self.suffix = w[:1], w[-1:]

    def __call__(self, text, spans):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        # subword -> overlapping tokens (two-pointer over sorted spans)
        tok_subs = [[] for _ in spans]
        sub_toks = [[] for _ in ids]
        j0 = 0
        for si, (a, b) in enumerate(offs):
            if b <= a:
                continue
            while j0 < len(spans) and spans[j0][1] <= a:
                j0 += 1
            j = j0
            while j < len(spans) and spans[j][0] < b:
                if spans[j][1] > a:
                    tok_subs[j].append(si)
                    sub_toks[si].append(j)
                j += 1
        # junk guard: cap subwords per token (keep first k-1 and last)
        drop = set()
        for j, subs in enumerate(tok_subs):
            if len(subs) > self.k:
                for si in subs[self.k - 1:-1]:
                    if len(sub_toks[si]) == 1:
                        drop.add(si)
        if drop:
            keep = [i for i in range(len(ids)) if i not in drop]
            remap = {old: new for new, old in enumerate(keep)}
            ids = [ids[i] for i in keep]
            tok_subs = [[remap[s] for s in subs if s in remap] for subs in tok_subs]
        # tokens without any subword (e.g. chars removed by normalization): borrow neighbour
        for j, subs in enumerate(tok_subs):
            if not subs:
                prev = next((tok_subs[i][-1] for i in range(j - 1, -1, -1) if tok_subs[i]), 0)
                tok_subs[j] = [min(prev, max(len(ids) - 1, 0))]
        if not ids:  # degenerate: empty tokenization
            ids = [self.tok.unk_token_id or 0]
            tok_subs = [[0] for _ in spans]
        return ids, tok_subs


    def units(self, forms):
        """Subword-tokenize each unit (UD token) on its own, as Trankit does, so no subword is shared between
        units. Returns (ids, unit_subs) like __call__."""
        ids, unit_subs = [], []
        for u in self.tok(list(forms), add_special_tokens=False)["input_ids"]:
            if len(u) > self.k:  # junk guard: keep first k-1 and last
                u = u[:self.k - 1] + u[-1:]
            if not u:
                u = [self.tok.unk_token_id or 0]
            unit_subs.append(list(range(len(ids), len(ids) + len(u))))
            ids.extend(u)
        return ids, unit_subs


# ---- featurization -----------------------------------------------------------------
class Item:
    """One sentence, featurized. Gold fields are None at prediction time."""
    __slots__ = ("sent", "sub_ids", "tok_subs", "tok_forms", "mwt", "mwt_target",
                 "word_tok", "word_part", "word_forms", "upos", "xpos", "feats", "head",
                 "deprel", "lemma", "given_words", "bundle")


def featurize(sent, aligner, vocabs, gold=True):
    it = Item()
    it.sent = sent
    it.tok_forms = [t.form for t in sent.tokens]
    it.sub_ids, it.tok_subs = aligner.units(it.tok_forms)
    if not gold:
        return it
    it.mwt = [int(t.is_mwt) for t in sent.tokens]
    it.mwt_target = [SEP_CHAR.join(w.form for w in t.words) if t.is_mwt else None for t in sent.tokens]
    it.word_tok, it.word_part, it.word_forms = [], [], []
    it.upos, it.xpos, it.feats, it.head, it.deprel, it.lemma = [], [], [], [], [], []
    it.bundle = []
    names = vocabs.feat_names
    for ti, t in enumerate(sent.tokens):
        for k, w in enumerate(t.words):
            it.word_tok.append(ti)
            it.word_part.append(min(k + 1, MAX_PARTS) if t.is_mwt else 0)
            it.word_forms.append(w.form)
            it.upos.append(vocabs.upos.get(w.upos))
            it.xpos.append(vocabs.xpos.get(w.xpos))
            fd = parse_feats(w.feats)
            it.feats.append([vocabs.feats[n].get(fd[n]) if n in fd else 0 for n in names])
            it.bundle.append(vocabs.bundles.get(format_feats(fd)))
            it.head.append(w.head)
            it.deprel.append(vocabs.deprel.get(w.deprel))
            it.lemma.append(w.lemma)
    return it


def load_items(path, aligner, vocabs, gold=True):
    return [featurize(s, aligner, vocabs, gold) for s in read_conllu(path)]


def batches(items, batch_size, shuffle, seed=0):
    """Length-bucketed batches of indices."""
    order = sorted(range(len(items)), key=lambda i: len(items[i].sub_ids))
    bs = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.Random(seed).shuffle(bs)
    return bs


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
