"""Vocabularies (treebank label sets), subword tokenization of UD tokens, featurization of sentences, batching."""
import json
import random
from .casing import lower


MAX_PARTS = 4  # part embeddings: 0 = plain word, 1..MAX_PARTS = k-th part of an MWT (capped)


class Vocab:
    """String <-> id map. itos[i] = string, stoi[s] = id; ids of the specials come first. Unknown strings map to
    `default` in get() (0, which is "<unk>" for most vocabularies)."""

    def __init__(self, itos=None, specials=("<unk>",)):
        self.itos = list(itos) if itos is not None else list(specials)
        self.stoi = {s: i for i, s in enumerate(self.itos)}

    def add(self, s):
        """Add s if new; return its id."""
        if s not in self.stoi:
            self.stoi[s] = len(self.itos)
            self.itos.append(s)
        return self.stoi[s]

    def get(self, s, default=0):
        """Id of s, or default if unknown."""
        return self.stoi.get(s, default)

    def __len__(self):
        return len(self.itos)


def parse_feats(s):
    """FEATS string "Case=Nom|Number=Sing" -> {"Case": "Nom", "Number": "Sing"}; "_" or "" -> {}. Malformed parts
    without "=" are skipped."""
    if s in ("_", ""):
        return {}
    out = {}
    for kv in s.split("|"):
        if "=" in kv:
            k, v = kv.split("=", 1)
            out[k] = v
    return out


def format_feats(d):
    """Inverse of parse_feats, in the canonical UD order (sorted by name, case-insensitively); {} -> "_"."""
    if not d:
        return "_"
    return "|".join(f"{k}={d[k]}" for k in sorted(d, key=str.lower))


# ---- character / tag vocab for the lemma & MWT decoder -------------------------
PAD, UNK, BOS, EOS, SEP = 0, 1, 2, 3, 4
CHAR_SPECIALS = ("<pad>", "<unk>", "<bos>", "<eos>", "<sep>")
SEP_CHAR = ""  # private-use char joining MWT word forms in decoder targets
TASK_LEMMA, TASK_MWT = "<task:lemma>", "<task:mwt>"


class Vocabs:
    """All label sets of one treebank, built from its training data (build) and saved with the model
    (to_json/from_json). The heads' output sizes and the decoder's vocabularies come from here."""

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
        """Feature names in a fixed (sorted) order: the column order of Item.feats."""
        return sorted(self.feats)

    def build(self, sents):
        """Collect every label, FEATS bundle, feature value, decoder tag and character in the sentences."""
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
                    # + lowercased form and lemma: the case-invariant lemma decoder's source and targets (casing.py)
                    for ch in w.form + w.lemma + lower(w.form)[0] + lower(w.lemma)[0]:
                        self.chars.add(ch)
        return self

    def to_json(self):
        """Plain dict for vocabs.json."""
        return {"upos": self.upos.itos, "xpos": self.xpos.itos, "deprel": self.deprel.itos,
                "feats": {k: v.itos for k, v in self.feats.items()}, "bundles": self.bundles.itos,
                "chars": self.chars.itos, "tags": self.tags.itos}

    @classmethod
    def from_json(cls, d):
        """Inverse of to_json."""
        v = cls()
        v.upos, v.xpos, v.deprel = Vocab(d["upos"]), Vocab(d["xpos"]), Vocab(d["deprel"])
        v.feats = {k: Vocab(x) for k, x in d["feats"].items()}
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


# ---- subword alignment -----------------------------------------------------------
class Aligner:
    """Subword-tokenizes UD tokens for the parser (units()) and knows the special tokens the encoder wraps a
    sequence in (prefix/suffix, found by probing the tokenizer, since they differ between model families)."""

    def __init__(self, tokenizer, max_sub_per_token=16):
        """tokenizer: a fast Hugging Face tokenizer; max_sub_per_token: cap on subwords per UD token (junk guard)."""
        assert tokenizer.is_fast, "need a fast tokenizer (offset mapping)"
        self.tok = tokenizer
        self.k = max_sub_per_token
        # find where the bare "a" sits inside its with-specials encoding: what is before it is the prefix (<s> for
        # XLM-R), what is after it the suffix (</s>)
        w = tokenizer("a", add_special_tokens=True)["input_ids"]
        wo = tokenizer("a", add_special_tokens=False)["input_ids"]
        for i in range(len(w) - len(wo) + 1):
            if w[i:i + len(wo)] == wo:
                self.prefix, self.suffix = w[:i], w[i + len(wo):]
                break
        else:
            self.prefix, self.suffix = w[:1], w[-1:]

    def units(self, forms):
        """Subword-tokenize each unit (UD token) on its own, as Trankit does, so no subword is shared between
        units and every token has its own subwords to pool. Returns (ids, unit_subs): all subword ids of the
        sentence, and per unit the indices of its subwords in ids."""
        ids, unit_subs = [], []
        for u in self.tok(list(forms), add_special_tokens=False)["input_ids"]:
            if len(u) > self.k:  # junk guard (URLs, base64, long numbers): keep first k-1 and last subword
                u = u[:self.k - 1] + u[-1:]
            if not u:  # a token the tokenizer drops entirely (e.g. some control characters) still needs a subword
                u = [self.tok.unk_token_id or 0]
            unit_subs.append(list(range(len(ids), len(ids) + len(u))))
            ids.extend(u)
        return ids, unit_subs


# ---- featurization -----------------------------------------------------------------
class Item:
    """One sentence, featurized. Gold fields are None at prediction time.

    Always: sent (the conllu.Sentence), tok_forms, sub_ids (subword ids of the sentence, no specials), tok_subs (per
    token, indices into sub_ids). Gold (training): per token mwt (0/1) and mwt_target (parts joined with SEP_CHAR, or
    None); per word word_tok (its token index), word_part (part index, 0 = not an MWT), word_forms, upos, xpos,
    bundle (FEATS bundle id), feats (one value id per feat_names entry, 0 = absent), head (int), deprel, lemma (str).
    given_words: set by UDModel.predict_sentences(keep_words=True) to keep the input's MWT splits."""
    __slots__ = ("sent", "sub_ids", "tok_subs", "tok_forms", "mwt", "mwt_target",
                 "word_tok", "word_part", "word_forms", "upos", "xpos", "feats", "head",
                 "deprel", "lemma", "given_words", "bundle")


def featurize(sent, aligner, vocabs, gold=True):
    """conllu.Sentence -> Item. gold=False: subwords only (the sentence's words and annotation are not read)."""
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


def batches(items, batch_size, shuffle, seed=0):
    """Training batches: item indices sorted by subword length and cut into batches of batch_size (little padding);
    shuffle shuffles the order of the batches (not their contents), reproducibly with seed."""
    order = sorted(range(len(items)), key=lambda i: len(items[i].sub_ids))
    bs = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        random.Random(seed).shuffle(bs)
    return bs


def save_json(obj, path):
    """UTF-8 JSON, non-ASCII kept as is."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def load_json(path):
    """Read a UTF-8 JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)
