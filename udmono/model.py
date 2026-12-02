"""The parser: one model for everything after segmentation.

Data flow for a sentence of UD tokens (surface tokens as written; the segmenter produced them):
  subwords of each token -> encoder (XLM-R + LoRA) -> scalar mix of all layers -> token vector = mean of its subwords
  token vector -> MWT flag; flagged tokens are expanded into words by the character decoder (task MWT)
  word vector = its token's vector + embedding of its part index (so the words of "du" = "de"+"le" differ)
  word vectors -> UPOS, XPOS, FEATS (one class per whole FEATS string), biaffine arcs + labels, MST decoding
  word vector + form + predicted UPOS/FEATS -> character decoder (task lemma) -> lemma
Everything is predicted from the same encoder pass, so one forward per batch serves all tasks. Design choices and
their history: DESIGN.md; description: docs/ARCHITECTURE.md.
"""
import logging
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import mst
from .conllu import DEPREL, HEAD, Sentence, Token, Word
from .data import MAX_PARTS, SEP_CHAR, TASK_LEMMA, TASK_MWT, format_feats, parse_feats
from .decoder import CharDecoder, Example


# Inference guards: inputs beyond these are force-cut, never dropped. Every input character stays in the output.
# They bound time and memory on pathological input (a whole book without punctuation, a 1M-character "token");
# on UD test data they never fire.
MAX_SENT_TOKENS = 400   # longer sentences are parsed in chunks; chunk roots attach to the first chunk's root (dep)
MAX_DEC_CHARS = 128     # longer tokens are not MWT-expanded and get lemma = form (char decoder cost ~ form length)
MAX_BATCH_SUBS = 16384  # subword budget per inference batch (on top of the sentence count)
GUARD_COUNTS = {"sent_chunked": 0, "long_form_no_mwt": 0, "long_form_lemma_copy": 0}  # how often guards fired
log = logging.getLogger("udmono")


def smoothed_ce(logits, target, valid, eps):  # used for arcs: the candidate heads differ per sentence length
    """Cross-entropy with label smoothing spread over valid classes only (masked arc candidates excluded, which
    F.cross_entropy's label_smoothing would include at -1e9). target -100 = ignore."""
    if eps <= 0:
        return F.cross_entropy(logits.flatten(0, 1), target.flatten(), ignore_index=-100)
    logp = logits.log_softmax(-1)
    keep = target != -100
    nll = -logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    smooth = -(logp * valid).sum(-1) / valid.sum(-1).clamp(min=1)
    return (((1 - eps) * nll + eps * smooth) * keep).sum() / keep.sum().clamp(min=1)


def mlp(i, o, drop):
    """Linear(i -> o) + GELU + dropout: the projection used in front of every classifier and biaffine scorer."""
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Dropout(drop))


class ScalarMix(nn.Module):
    """Learned softmax-weighted sum of all encoder layers (ELMo-style): syntax lives in middle layers, lexical
    information lower, so the model picks its own mix instead of using the last layer."""

    def __init__(self, n):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, hs):
        """hs: tuple of (R, L, d) hidden states, embeddings first (len n) -> (R, L, d)."""
        w = self.w.softmax(0)
        return self.gamma * sum(wi * h for wi, h in zip(w, hs))


class UDModel(nn.Module):
    """Encoder + all word-level heads (see the module docstring for the data flow).

    Shapes used throughout: B sentences, T tokens, W words (after MWT expansion), d encoder width, R encoder rows
    (a sentence longer than max_len spans several rows), L subwords per row. Training: loss(items, aligner) -> dict
    of per-task losses. Inference: predict_sentences(sents, aligner) -> list of Sentences."""

    def __init__(self, cfg, vocabs, load_pretrained=True, encoder=None):
        """cfg: the run config (encoder name, lora_r, max_len, dims, dropouts, loss settings); vocabs: data.Vocabs.
        load_pretrained=False builds the encoder from its config only (weights come from a checkpoint afterwards).
        encoder: an existing (peft-wrapped) encoder to use instead of building one; shared between models in
        packs.Store, where each model's LoRA weights are a named adapter."""
        super().__init__()
        from transformers import AutoConfig, AutoModel
        self.cfg, self.vocabs = cfg, vocabs
        ecfg = encoder.config if encoder is not None else AutoConfig.from_pretrained(cfg["encoder"])
        if getattr(ecfg, "model_type", "") == "modernbert":
            ecfg.reference_compile = False  # no torch.compile surprises
        if encoder is not None:
            enc = encoder
        elif load_pretrained:
            enc = AutoModel.from_pretrained(cfg["encoder"], config=ecfg)
        else:
            enc = AutoModel.from_config(ecfg)
        if encoder is None:
            from peft import LoraConfig, get_peft_model
            enc = get_peft_model(enc, LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"],
                                                 lora_dropout=0.05, target_modules="all-linear"))
        self.encoder = enc
        d = ecfg.hidden_size
        self.d = d
        drop = cfg.get("dropout", 0.2)
        # ---- heads. Everything below is trained from scratch; only the encoder is pretrained (and LoRA-adapted).
        # one layer mix shared by all tasks (a ModuleDict only for the saved key names, mix.all.*)
        self.mix = nn.ModuleDict({"all": ScalarMix(ecfg.num_hidden_layers + 1)})
        self.drop = nn.Dropout(drop)
        # part index of a word within its token: 0 = the token is not an MWT, 1..MAX_PARTS = k-th part. Starts at
        # zero, so before training a word vector is exactly its token's vector.
        self.part_emb = nn.Embedding(MAX_PARTS + 1, d)
        nn.init.zeros_(self.part_emb.weight)
        self.mwt = nn.Linear(d, 2)  # per token: is it a multiword token?
        self.upos = nn.Sequential(mlp(d, d, drop), nn.Linear(d, len(vocabs.upos)))
        self.xpos = nn.Sequential(mlp(d, d, drop), nn.Linear(d, len(vocabs.xpos)))
        # FEATS: one softmax over whole FEATS strings seen in training (Trankit-style)
        self.feats = nn.Sequential(mlp(d, d, drop), nn.Linear(d, len(vocabs.bundles)))
        # Biaffine dependency scorer (Dozat & Manning): separate dependent/head projections; arcs score
        # dep_i U head_j + u . head_j (the head-only term is a prior on how good a head j is), labels score
        # dep_i U_l head_j + a linear term over both. self.root is a learned vector standing in for the ROOT word.
        a, l = cfg.get("arc_dim", 512), cfg.get("lab_dim", 128)
        self.root = nn.Parameter(torch.randn(d) * 0.02)
        hdrop = cfg.get("head_dropout", drop)
        self.arc_dep, self.arc_head = mlp(d, a, hdrop), mlp(d, a, hdrop)
        self.arc_U = nn.Parameter(torch.zeros(a, a))
        self.arc_u = nn.Linear(a, 1, bias=False)
        self.lab_dep, self.lab_head = mlp(d, l, hdrop), mlp(d, l, hdrop)
        self.lab_U = nn.Parameter(torch.zeros(len(vocabs.deprel), l, l))
        self.lab_lin = nn.Linear(2 * l, len(vocabs.deprel))
        # one character decoder for two tasks (lemmas, MWT expansion), told apart by a task tag
        self.task_lemma = vocabs.tags.get(TASK_LEMMA)
        self.task_mwt = vocabs.tags.get(TASK_MWT)
        # lemma_lower: case-invariant lemma decoding + casing head (decoder.py, casing.py); absent in older configs
        self.dec = CharDecoder(vocabs, d, lower_task=self.task_lemma if cfg.get("lemma_lower") else None)
        self.lexicon = None  # lemma lexicon veto (udmono/lexicon.py), set by the loaders when the model has one

    @property
    def device(self):
        """Device of the heads (the encoder is on the same one)."""
        return self.root.device

    # ---- encoder -------------------------------------------------------------------
    def encode(self, items, aligner):
        """Run the encoder over featurized items (data.featurize) -> token vectors (B, T, d) and token mask (B, T).

        A token's vector is the mean of its subwords' vectors (after the layer mix). aligner (data.Aligner) holds the
        tokenizer and the special tokens wrapped around each row. Training adds subword dropout (cfg sub_mask)."""
        dev = self.device
        maxc = self.cfg["max_len"] - len(aligner.prefix) - len(aligner.suffix)
        # A sentence longer than the encoder's max_len is cut into several rows (no overlap); where[b] = list of
        # (row, start subword) for item b, used below to gather each token's subwords back from the right row.
        rows, where = [], []
        p_mask = self.cfg.get("sub_mask", 0.0) if self.training else 0.0
        mask_id = aligner.tok.mask_token_id
        for it in items:
            w = []
            for st in range(0, len(it.sub_ids), maxc):
                w.append((len(rows), st))
                sub = it.sub_ids[st:st + maxc]
                if p_mask > 0 and mask_id is not None:  # input subword dropout: replace with <mask> (regularizer)
                    sub = [mask_id if random.random() < p_mask else x for x in sub]
                rows.append(aligner.prefix + sub + aligner.suffix)
            where.append(w)
        L = max(len(r) for r in rows)
        pad_id = aligner.tok.pad_token_id or 0
        ids = torch.tensor([r + [pad_id] * (L - len(r)) for r in rows], device=dev)
        am = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows], device=dev)
        # all hidden states, not just the last: ScalarMix below weighs every layer
        out = self.encoder(input_ids=ids, attention_mask=am, output_hidden_states=True)
        # Token pooling: mean over (possibly capped) subwords of each token, done as one gather. gidx[b, t, k] is the
        # flat index (row * L + position) of the k-th subword of token t of item b in the (R*L, d) layer-mixed
        # output; gmask marks the real entries (tokens have different subword counts, K is the largest).
        P = len(aligner.prefix)
        B = len(items)
        T = max(len(it.tok_subs) for it in items)
        K = max(len(s) for it in items for s in it.tok_subs)
        gidx = torch.zeros(B, T, K, dtype=torch.long)
        gmask = torch.zeros(B, T, K)
        for b, it in enumerate(items):
            for t, subs in enumerate(it.tok_subs):
                for k, si in enumerate(subs):
                    row, st = where[b][si // maxc]
                    gidx[b, t, k] = row * L + P + (si - st)
                    gmask[b, t, k] = 1
        gidx, gmask = gidx.to(dev), gmask.to(dev)
        tmask = gmask[:, :, 0] > 0  # a token exists iff it has a first subword
        flat = self.mix["all"](out.hidden_states).reshape(-1, self.d)  # (R*L, d)
        # (B, T, K, d) gathered subwords -> masked mean over K -> (B, T, d)
        tv = (flat[gidx] * gmask.unsqueeze(-1).to(flat.dtype)).sum(2) / gmask.sum(2, keepdim=True).clamp(min=1).to(flat.dtype)
        return self.drop(tv), tmask

    def word_vectors(self, tv, word_tok, word_part):
        """Token vectors (B, T, d) -> word vectors (B, W, d). word_tok[b, w] = the token word w belongs to,
        word_part[b, w] = its part index (0 for a plain token); the parts of an MWT share the token vector and differ
        by the part embedding."""
        B = tv.size(0)
        wv = tv[torch.arange(B, device=tv.device).unsqueeze(1), word_tok]
        return wv + self.part_emb(word_part).to(wv.dtype)

    # ---- heads -----------------------------------------------------------------------
    def arc_scores(self, wv, wmask):
        """Biaffine arc scores. wv (B, W, d) word vectors, wmask (B, W) real words.

        Returns s (B, W, W+1) float32, s[b, i, j] = score of word i+1 having head j (j = 0 is ROOT, j > 0 word j),
        padded heads set to -1e9; and hv (B, W+1, d), the head-side vectors (ROOT + words), reused by lab_scores."""
        B = wv.size(0)
        hv = torch.cat([self.root.to(wv.dtype).expand(B, 1, -1), wv], 1)
        dep, head = self.arc_dep(wv), self.arc_head(hv)
        # bilinear term dep_i U head_j for all (i, j) at once, + head-only prior u . head_j broadcast over i
        s = torch.einsum("bia,ac,bjc->bij", dep, self.arc_U.to(dep.dtype), head) + self.arc_u(head).transpose(1, 2)
        hmask = torch.cat([torch.ones_like(wmask[:, :1]), wmask], 1)
        return s.float().masked_fill(~hmask.unsqueeze(1), -1e9), hv

    def lab_scores(self, wv, hv, heads):
        """Dependency label scores (B, W, n_deprels) float32 for given heads (B, W) (gold in training, MST output at
        inference): each word is scored only against its own head, so labels never compete across heads."""
        dep = self.lab_dep(wv)
        hall = self.lab_head(hv)
        h = hall[torch.arange(wv.size(0), device=wv.device).unsqueeze(1), heads]  # (B, W, l): each word's head
        # one bilinear form per label: s[b, w, l] = dep[b, w] U_l h[b, w]
        s = torch.einsum("bwi,lij,bwj->bwl", dep, self.lab_U.to(dep.dtype), h)
        return (s + self.lab_lin(torch.cat([dep, h], -1))).float()

    def feat_dicts(self, wv):
        """Predicted FEATS per word as dicts, (B, W) nested lists."""
        ids = self.feats(wv).float().argmax(-1).tolist()
        return [[parse_feats(self.vocabs.bundles.itos[i]) for i in row] for row in ids]

    # ---- training ----------------------------------------------------------------------
    def _pad(self, rows, v=0):
        """List of int lists -> (len(rows), longest) long tensor on the model's device, padded with v."""
        L = max(len(r) for r in rows)
        return torch.tensor([r + [v] * (L - len(r)) for r in rows], device=self.device)

    def loss(self, items, aligner):
        """Training losses for a batch of featurized items (gold tokens, words and annotation):
        {"mwt", "upos", "xpos", "feats", "arc", "lab", "lemma", "mwt_exp"} -> scalar tensors (the last two are missing
        when the batch has no example for them). train.py sums them with equal weights."""
        cfg = self.cfg
        tv, tmask = self.encode(items, aligner)
        losses = {}
        # MWT detection
        mwt_gold = self._pad([it.mwt for it in items], -100)
        losses["mwt"] = F.cross_entropy(self.mwt(tv).float().flatten(0, 1), mwt_gold.flatten(), ignore_index=-100)
        # words: gold MWT expansion in training (word_tok/word_part come from the treebank)
        word_tok = self._pad([it.word_tok for it in items])
        word_part = self._pad([it.word_part for it in items])
        wmask = self._pad([[1] * len(it.word_tok) for it in items]).bool()
        wv = self.word_vectors(tv, word_tok, word_part)
        ign = lambda key: self._pad([getattr(it, key) for it in items], -100)
        upos_l, xpos_l = self.upos(wv).float(), self.xpos(wv).float()
        losses["upos"] = F.cross_entropy(upos_l.flatten(0, 1), ign("upos").flatten(), ignore_index=-100)
        losses["xpos"] = F.cross_entropy(xpos_l.flatten(0, 1), ign("xpos").flatten(), ignore_index=-100)
        losses["feats"] = F.cross_entropy(self.feats(wv).float().flatten(0, 1), ign("bundle").flatten(),
                                          ignore_index=-100)
        # arcs: a softmax over candidate heads per word (no tree constraint in training); labels given the gold head
        arc, hv = self.arc_scores(wv, wmask)
        heads = ign("head")
        ls = cfg.get("label_smoothing", 0.0)
        losses["arc"] = smoothed_ce(arc, heads, arc > -1e8, ls)
        lab = self.lab_scores(wv, hv, heads.clamp(min=0))
        losses["lab"] = F.cross_entropy(lab.flatten(0, 1), ign("deprel").flatten(), ignore_index=-100,
                                        label_smoothing=ls)
        # decoder examples: lemmas and MWT expansions.
        # The lemmatizer is trained on a mix of gold and predicted tags (p_pred_tags), because at inference it only
        # sees predicted ones; and every conditioning input (UPOS, FEATS, context vector) is dropped at random, so it
        # also works when one of them is wrong or missing.
        with torch.no_grad():
            pu = upos_l.argmax(-1).tolist()
            pfd = self.feat_dicts(wv)
        cond_rows, exs = [], []
        names = self.vocabs.feat_names
        flat_wv = wv.reshape(-1, self.d)
        W = wv.size(1)
        for b, it in enumerate(items):
            for i, lem in enumerate(it.lemma):
                if lem == "_" and it.word_forms[i] != "_":  # no lemma annotated: nothing to learn from
                    continue
                if random.random() < cfg.get("p_pred_tags", 0.5):
                    up = self.vocabs.upos.itos[pu[b][i]]
                    fd = pfd[b][i]
                else:
                    up = self.vocabs.upos.itos[it.upos[i]]
                    fd = {n: self.vocabs.feats[n].itos[v] for n, v in zip(names, it.feats[i]) if v > 0}
                # FEATS is only used together with UPOS (dropping UPOS drops both)
                r = random.random()
                use_up = r > cfg.get("p_drop_upos", 0.15)
                use_f = use_up and random.random() > cfg.get("p_drop_feats", 0.15)
                tags = self.vocabs.tag_ids(up if use_up else None, fd if use_f else None)
                use_vec = random.random() > cfg.get("p_drop_vec", 0.1)
                exs.append(Example(self.task_lemma, tags, it.word_forms[i], lem, b * W + i if use_vec else -1))
        lem_loss = self.dec.loss(exs, flat_wv)
        if lem_loss is not None:
            losses["lemma"] = lem_loss
        # MWT expansion examples: every gold MWT token, conditioned on its token vector (index b * T + t into flat_tv)
        flat_tv = tv.reshape(-1, self.d)
        T = tmask.size(1)
        mexs = [Example(self.task_mwt, [], it.tok_forms[t], it.mwt_target[t], b * T + t)
                for b, it in enumerate(items) for t in range(len(it.tok_forms)) if it.mwt[t]]
        if mexs:  # normalized per token, not per MWT: rare MWTs (fi_tdt) must not dominate the batch
            losses["mwt_exp"] = self.dec.loss(mexs, flat_tv, reduce="sum") / sum(len(it.tok_forms) for it in items)
        return losses

    # ---- prediction ----------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, items, aligner):
        """Predict one batch of featurized items -> list of Sentences (same tokens, comments and token MISC as the
        input; words, tags, lemmas and trees predicted). No guards here: use predict_sentences.

        Steps: encode -> MWT flags -> expand flagged tokens (char decoder) -> word vectors -> UPOS/XPOS/FEATS ->
        arc scores -> MST per sentence (CPU) -> labels for the chosen heads -> lemmas (char decoder) -> Sentences."""
        tv, tmask = self.encode(items, aligner)
        B, T = tmask.size(0), tmask.size(1)
        flat_tv = tv.reshape(-1, self.d)
        is_mwt = self.mwt(tv).argmax(-1).tolist()
        mexs, mpos = [], []
        expansions = {}
        for b, it in enumerate(items):
            given = getattr(it, "given_words", None)
            if given is not None:  # the input's word split is kept: no MWT detection or expansion
                expansions.update({(b, t): g for t, g in enumerate(given) if g})
                continue
            for t in range(len(it.tok_forms)):
                if is_mwt[b][t] and len(it.tok_forms[t]) > MAX_DEC_CHARS:
                    GUARD_COUNTS["long_form_no_mwt"] += 1
                if is_mwt[b][t] and len(it.tok_forms[t]) <= MAX_DEC_CHARS:
                    mexs.append(Example(self.task_mwt, [], it.tok_forms[t], None, b * T + t))
                    mpos.append((b, t))
        # an expansion is used only if it has at least two parts; otherwise the token stays one word
        for (b, t), s in zip(mpos, self.dec.generate(mexs, flat_tv)):
            parts = [p for p in s.split(SEP_CHAR) if p]
            if len(parts) >= 2:
                expansions[(b, t)] = parts
        # words of each sentence: the expansion's parts for MWT tokens, the token itself otherwise
        word_tok, word_part, word_forms = [], [], []
        for b, it in enumerate(items):
            wt, wp, wf = [], [], []
            for t, form in enumerate(it.tok_forms):
                parts = expansions.get((b, t))
                if parts:
                    for k, p in enumerate(parts):
                        wt.append(t); wp.append(min(k + 1, MAX_PARTS)); wf.append(p)
                else:
                    wt.append(t); wp.append(0); wf.append(form)
            word_tok.append(wt); word_part.append(wp); word_forms.append(wf)
        wmask = self._pad([[1] * len(w) for w in word_tok]).bool()
        wt, wp = self._pad(word_tok), self._pad(word_part)
        wv = self.word_vectors(tv, wt, wp)
        W = wv.size(1)
        upos = self.upos(wv).argmax(-1).tolist()
        xpos = self.xpos(wv).argmax(-1).tolist()
        fdict = self.feat_dicts(wv)
        arc, hv = self.arc_scores(wv, wmask)
        arc = arc.log_softmax(-1).cpu().numpy()  # log-probabilities: MST maximizes their sum = the tree's probability
        # MST per sentence on the CPU. S is (n+1, n+1) with row 0 (ROOT has no head) left at 0: mst.decode wants a
        # square matrix S[dep, head] and returns heads[0] = -1 for ROOT, dropped by [1:].
        heads = []
        for b in range(B):
            n = len(word_tok[b])
            S = np.zeros((n + 1, n + 1))
            S[1:, :] = arc[b, :n, :n + 1]
            heads.append(mst.decode(S)[1:].tolist())
        hp = self._pad(heads)
        labs = self.lab_scores(wv, hv, hp).argmax(-1).tolist()
        V = self.vocabs
        feats = [[fdict[b][i] for i in range(len(word_tok[b]))] for b in range(B)]
        # lemmas: one decoder example per word, conditioned on the predicted UPOS + FEATS and the word vector
        flat_wv = wv.reshape(-1, self.d)
        lexs, long_forms = [], []
        for b in range(B):
            for i, f in enumerate(word_forms[b]):
                if len(f) > MAX_DEC_CHARS:  # guard: lemma = form, no decoding
                    GUARD_COUNTS["long_form_lemma_copy"] += 1
                    long_forms.append(f)
                    continue
                tags = V.tag_ids(V.upos.itos[upos[b][i]], feats[b][i])
                lexs.append(Example(self.task_lemma, tags, f, None, b * W + i))
        # put lemmas back in word order: guarded (long) forms are their own lemma, the rest come from the decoder
        gen = self.dec.generate(lexs, flat_wv)
        lex = self.lexicon
        if lex is not None:  # lexicon veto (udmono/lexicon.py): re-decode unknown greedy lemmas with a beam
            unk = [j for j, g in enumerate(gen) if not lex.known(g)]
            for j, cands in zip(unk, self.dec.beam([lexs[j] for j in unk], flat_wv, lex.k)):
                gen[j] = lex.choose(cands) or gen[j]
        gen = iter(gen)
        lemmas = iter([f if len(f) > MAX_DEC_CHARS else next(gen) for b in range(B) for f in word_forms[b]])
        # build Sentences: the input's tokens with predicted words; an empty lemma falls back to the form
        out = []
        for b, it in enumerate(items):
            toks, wi = [], 0
            for t, tok in enumerate(it.sent.tokens):
                ws = []
                while wi < len(word_tok[b]) and word_tok[b][wi] == t:
                    lem = next(lemmas) or word_forms[b][wi]
                    ws.append(Word([str(wi + 1), word_forms[b][wi], lem, V.upos.itos[upos[b][wi]],
                                    V.xpos.itos[xpos[b][wi]], format_feats(feats[b][wi]),
                                    str(heads[b][wi]), V.deprel.itos[labs[b][wi]], "_", "_"]))
                    wi += 1
                misc = tok.misc if tok.misc else "_"  # token MISC is input metadata: always kept as is
                toks.append(Token(tok.form, misc, ws))
            out.append(Sentence(it.sent.comments, toks))
        return out

    def predict_sentences(self, sents, aligner, batch_size=64, keep_words=False):
        """Predict any list of token-level Sentences with the inference guards: sentences over MAX_SENT_TOKENS are
        parsed in chunks and merged back into one sentence; batches are capped by sentence count and subwords.
        keep_words: use the sentences' own multiword-token splits instead of predicting them."""
        from .data import featurize
        chunks, owner = [], []  # chunk Sentences and (sentence index, word offset unknown yet)
        for si, s in enumerate(sents):
            if len(s.tokens) > MAX_SENT_TOKENS:
                GUARD_COUNTS["sent_chunked"] += 1
                log.warning("sentence %d has %d tokens; parsed in chunks of %d", si, len(s.tokens), MAX_SENT_TOKENS)
            for k in range(0, max(1, len(s.tokens)), MAX_SENT_TOKENS):
                chunks.append(Sentence(s.comments if k == 0 else [], s.tokens[k:k + MAX_SENT_TOKENS]))
                owner.append(si)
        items = [featurize(c, aligner, self.vocabs, gold=False) for c in chunks]  # tokens -> subword ids
        if keep_words:
            for it, c in zip(items, chunks):
                it.given_words = [[w.form for w in t.words] if t.is_mwt else None for t in c.tokens]
        # Batches of similar length (sorted by subword count: little padding); a batch is cut when it reaches
        # batch_size sentences or MAX_BATCH_SUBS subwords. i = None at the end flushes the last batch.
        order = sorted(range(len(items)), key=lambda i: len(items[i].sub_ids))
        pred = [None] * len(items)
        batch, subs = [], 0
        for i in order + [None]:
            n = len(items[i].sub_ids) if i is not None else 0
            if batch and (i is None or len(batch) >= batch_size or subs + n > MAX_BATCH_SUBS):
                for j, p in zip(batch, self.predict([items[j] for j in batch], aligner)):
                    pred[j] = p
                batch, subs = [], 0
            if i is not None:
                batch.append(i)
                subs += n
        # Chunks of a long sentence are joined back: word ids and heads are shifted, and each later chunk's root is
        # attached to the first chunk's root with 'dep', so the result is still one valid tree.
        out = [None] * len(sents)
        for ci, (si, p) in enumerate(zip(owner, pred)):
            if out[si] is None:
                out[si] = p
                continue
            merged = out[si]
            off = sum(len(t.words) for t in merged.tokens)
            root = next(i + 1 for i, w in enumerate(merged.words) if w.cols[HEAD] == "0")
            for t in p.tokens:
                for w in t.words:
                    h = int(w.cols[HEAD])
                    w.cols[HEAD] = str(root) if h == 0 else str(h + off)
                    if h == 0:
                        w.cols[DEPREL] = "dep"
                merged.tokens.append(t)
        return out
