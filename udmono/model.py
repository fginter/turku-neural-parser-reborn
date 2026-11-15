"""Monolithic UD model: encoder (+LoRA) -> token vectors -> MWT -> word vectors ->
tagger / biaffine parser / seq2seq lemmatizer."""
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


MIX_GROUPS = ("tag", "parse", "dec")
# Inference guards: inputs beyond these are force-cut, never dropped. Every input character stays in the output.
MAX_SENT_TOKENS = 400   # longer sentences are parsed in chunks; chunk roots attach to the first chunk's root (dep)
MAX_DEC_CHARS = 128     # longer tokens are not MWT-expanded and get lemma = form (char decoder cost ~ form length)
MAX_BATCH_SUBS = 16384  # subword budget per inference batch (on top of the sentence count)
GUARD_COUNTS = {"sent_chunked": 0, "long_form_no_mwt": 0, "long_form_lemma_copy": 0}  # how often guards fired
log = logging.getLogger("udmono")


def smoothed_ce(logits, target, valid, eps):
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
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Dropout(drop))


class ScalarMix(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(n))
        self.gamma = nn.Parameter(torch.ones(1))

    def forward(self, hs):
        w = self.w.softmax(0)
        return self.gamma * sum(wi * h for wi, h in zip(w, hs))


class UDModel(nn.Module):
    def __init__(self, cfg, vocabs, load_pretrained=True, encoder=None):
        """encoder: an existing (peft-wrapped) encoder to use instead of building one; shared between models in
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
        if cfg["lora_r"] > 0 and encoder is None:
            from peft import LoraConfig, get_peft_model
            enc = get_peft_model(enc, LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"],
                                                 lora_dropout=0.05, target_modules="all-linear"))
        self.encoder = enc
        d = ecfg.hidden_size
        self.d = d
        drop = cfg.get("dropout", 0.2)
        # layer mix: one shared, or one per task group (tag: mwt/upos/xpos/feats, parse: arcs/labels,
        # dec: lemma + mwt expansion conditioning)
        self.mix_groups = MIX_GROUPS if cfg.get("per_task_mix") else ("all",)
        self.mix = nn.ModuleDict({g: ScalarMix(ecfg.num_hidden_layers + 1) for g in self.mix_groups})
        self.drop = nn.Dropout(drop)
        self.part_emb = nn.Embedding(MAX_PARTS + 1, d)
        nn.init.zeros_(self.part_emb.weight)
        self.mwt = nn.Linear(d, 2)
        self.upos = nn.Sequential(mlp(d, d, drop), nn.Linear(d, len(vocabs.upos)))
        self.xpos = nn.Sequential(mlp(d, d, drop), nn.Linear(d, len(vocabs.xpos)))
        # FEATS: "factored" = one softmax per feature (can combine unseen bundles); "bundle" = one softmax over whole
        # FEATS strings seen in training (Trankit-style)
        self.feats_mode = cfg.get("feats_mode", "factored")
        self.feat_sizes = [len(vocabs.feats[n]) for n in vocabs.feat_names]
        n_out = len(vocabs.bundles) if self.feats_mode == "bundle" else max(sum(self.feat_sizes), 1)
        self.feats = nn.Sequential(mlp(d, d, drop), nn.Linear(d, n_out))
        a, l = cfg.get("arc_dim", 512), cfg.get("lab_dim", 128)
        self.root = nn.Parameter(torch.randn(d) * 0.02)
        hdrop = cfg.get("head_dropout", drop)
        self.arc_dep, self.arc_head = mlp(d, a, hdrop), mlp(d, a, hdrop)
        self.arc_U = nn.Parameter(torch.zeros(a, a))
        self.arc_u = nn.Linear(a, 1, bias=False)
        self.lab_dep, self.lab_head = mlp(d, l, hdrop), mlp(d, l, hdrop)
        self.lab_U = nn.Parameter(torch.zeros(len(vocabs.deprel), l, l))
        self.lab_lin = nn.Linear(2 * l, len(vocabs.deprel))
        self.dec = CharDecoder(vocabs, d, tags_after=cfg.get("lemma_tags_after", False))
        self.task_lemma = vocabs.tags.get(TASK_LEMMA)
        self.task_mwt = vocabs.tags.get(TASK_MWT)

    @property
    def device(self):
        return self.root.device

    # ---- encoder -------------------------------------------------------------------
    def encode(self, items, aligner):
        """Return {task group: token vectors (B, T, d)} and token mask."""
        dev = self.device
        maxc = self.cfg["max_len"] - len(aligner.prefix) - len(aligner.suffix)
        rows, where = [], []  # where[b] = list of (row, start)
        p_mask = self.cfg.get("sub_mask", 0.0) if self.training else 0.0
        mask_id = aligner.tok.mask_token_id
        for it in items:
            w = []
            for st in range(0, len(it.sub_ids), maxc):
                w.append((len(rows), st))
                sub = it.sub_ids[st:st + maxc]
                if p_mask > 0 and mask_id is not None:  # input subword dropout: replace with <mask>
                    sub = [mask_id if random.random() < p_mask else x for x in sub]
                rows.append(aligner.prefix + sub + aligner.suffix)
            where.append(w)
        L = max(len(r) for r in rows)
        pad_id = aligner.tok.pad_token_id or 0
        ids = torch.tensor([r + [pad_id] * (L - len(r)) for r in rows], device=dev)
        am = torch.tensor([[1] * len(r) + [0] * (L - len(r)) for r in rows], device=dev)
        out = self.encoder(input_ids=ids, attention_mask=am, output_hidden_states=True)
        # token pooling: mean over (possibly capped) subwords of each token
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
        tmask = gmask[:, :, 0] > 0
        tvs = {}
        for g, mix in self.mix.items():
            flat = mix(out.hidden_states).reshape(-1, self.d)  # (R*L, d)
            tv = (flat[gidx] * gmask.unsqueeze(-1).to(flat.dtype)).sum(2) / gmask.sum(2, keepdim=True).clamp(min=1).to(flat.dtype)
            tvs[g] = self.drop(tv)
        if "all" in tvs:
            tvs = {g: tvs["all"] for g in MIX_GROUPS}
        return tvs, tmask

    def word_vectors(self, tv, word_tok, word_part):
        B = tv.size(0)
        wv = tv[torch.arange(B, device=tv.device).unsqueeze(1), word_tok]
        return wv + self.part_emb(word_part).to(wv.dtype)

    # ---- heads -----------------------------------------------------------------------
    def arc_scores(self, wv, wmask):
        B = wv.size(0)
        hv = torch.cat([self.root.to(wv.dtype).expand(B, 1, -1), wv], 1)
        dep, head = self.arc_dep(wv), self.arc_head(hv)
        s = torch.einsum("bia,ac,bjc->bij", dep, self.arc_U.to(dep.dtype), head) + self.arc_u(head).transpose(1, 2)
        hmask = torch.cat([torch.ones_like(wmask[:, :1]), wmask], 1)
        return s.float().masked_fill(~hmask.unsqueeze(1), -1e9), hv

    def lab_scores(self, wv, hv, heads):
        dep = self.lab_dep(wv)
        hall = self.lab_head(hv)
        h = hall[torch.arange(wv.size(0), device=wv.device).unsqueeze(1), heads]
        s = torch.einsum("bwi,lij,bwj->bwl", dep, self.lab_U.to(dep.dtype), h)
        return (s + self.lab_lin(torch.cat([dep, h], -1))).float()

    def feat_logits(self, wv):
        return self.feats(wv).float().split(self.feat_sizes, -1) if self.feat_sizes else []

    def feat_dicts(self, wv):
        """Predicted FEATS per word as dicts, (B, W) nested lists, for either FEATS mode."""
        V = self.vocabs
        if self.feats_mode == "bundle":
            ids = self.feats(wv).float().argmax(-1).tolist()
            return [[parse_feats(V.bundles.itos[i]) for i in row] for row in ids]
        names = V.feat_names
        fl = [l.argmax(-1).tolist() for l in self.feat_logits(wv)]
        B, W = wv.size(0), wv.size(1)
        return [[{n: V.feats[n].itos[fl[k][b][i]] for k, n in enumerate(names) if fl[k][b][i] > 0}
                 for i in range(W)] for b in range(B)]

    # ---- training ----------------------------------------------------------------------
    def _pad(self, rows, v=0):
        L = max(len(r) for r in rows)
        return torch.tensor([r + [v] * (L - len(r)) for r in rows], device=self.device)

    def loss(self, items, aligner, lexicon_batch=()):
        dev = self.device
        cfg = self.cfg
        tvs, tmask = self.encode(items, aligner)
        self.last_tv = tvs["tag"]  # shared token vectors (with a shared mix): where task gradients meet
        losses = {}
        # MWT detection
        mwt_gold = self._pad([it.mwt for it in items], -100)
        losses["mwt"] = F.cross_entropy(self.mwt(tvs["tag"]).float().flatten(0, 1), mwt_gold.flatten(), ignore_index=-100)
        # words
        word_tok = self._pad([it.word_tok for it in items])
        word_part = self._pad([it.word_part for it in items])
        wmask = self._pad([[1] * len(it.word_tok) for it in items]).bool()
        wvs = {g: self.word_vectors(tvs[g], word_tok, word_part) for g in MIX_GROUPS}
        wv = wvs["tag"]
        ign = lambda key: self._pad([getattr(it, key) for it in items], -100)
        upos_l, xpos_l = self.upos(wv).float(), self.xpos(wv).float()
        losses["upos"] = F.cross_entropy(upos_l.flatten(0, 1), ign("upos").flatten(), ignore_index=-100)
        losses["xpos"] = F.cross_entropy(xpos_l.flatten(0, 1), ign("xpos").flatten(), ignore_index=-100)
        fl = self.feat_logits(wv) if self.feats_mode != "bundle" else []
        if self.feats_mode == "bundle":
            losses["feats"] = F.cross_entropy(self.feats(wv).float().flatten(0, 1), ign("bundle").flatten(),
                                              ignore_index=-100)
        elif fl:
            Fn = len(fl)
            W = wv.size(1)
            fg = torch.full((len(items), W, Fn), -100, dtype=torch.long)
            for b, it in enumerate(items):
                if it.feats:
                    fg[b, :len(it.feats)] = torch.tensor(it.feats)
            fg = fg.to(dev)
            losses["feats"] = sum(F.cross_entropy(l.flatten(0, 1), fg[:, :, i].flatten(), ignore_index=-100)
                                  for i, l in enumerate(fl)) / Fn
        arc, hv = self.arc_scores(wvs["parse"], wmask)
        heads = ign("head")
        ls = cfg.get("label_smoothing", 0.0)
        losses["arc"] = smoothed_ce(arc, heads, arc > -1e8, ls)
        lab = self.lab_scores(wvs["parse"], hv, heads.clamp(min=0))
        losses["lab"] = F.cross_entropy(lab.flatten(0, 1), ign("deprel").flatten(), ignore_index=-100,
                                        label_smoothing=ls)
        # decoder examples: lemmas (treebank + lexicon) and MWT expansions
        with torch.no_grad():
            pu = upos_l.argmax(-1).tolist()
            pfd = self.feat_dicts(wv)
        cond_rows, exs = [], []
        names = self.vocabs.feat_names
        flat_wv = wvs["dec"].reshape(-1, self.d)
        W = wv.size(1)
        for b, it in enumerate(items):
            for i, lem in enumerate(it.lemma):
                if lem == "_" and it.word_forms[i] != "_":
                    continue
                if random.random() < cfg.get("p_pred_tags", 0.5):
                    up = self.vocabs.upos.itos[pu[b][i]]
                    fd = pfd[b][i]
                else:
                    up = self.vocabs.upos.itos[it.upos[i]]
                    fd = {n: self.vocabs.feats[n].itos[v] for n, v in zip(names, it.feats[i]) if v > 0}
                r = random.random()
                use_up = r > cfg.get("p_drop_upos", 0.15)
                use_f = use_up and random.random() > cfg.get("p_drop_feats", 0.15)
                tags = self.vocabs.tag_ids(up if use_up else None, fd if use_f else None)
                use_vec = random.random() > cfg.get("p_drop_vec", 0.1)
                exs.append(Example(self.task_lemma, tags, it.word_forms[i], lem, b * W + i if use_vec else -1))
        for form, lemma, up, ft in lexicon_batch:
            from .data import parse_feats
            exs.append(Example(self.task_lemma,
                               self.vocabs.tag_ids(None if up == "_" else up, parse_feats(ft) if up != "_" else None),
                               form, lemma, -1))
        lem_loss = self.dec.loss(exs, flat_wv)
        if lem_loss is not None:
            losses["lemma"] = lem_loss
        flat_tv = tvs["dec"].reshape(-1, self.d)
        T = tmask.size(1)
        mexs = [Example(self.task_mwt, [], it.tok_forms[t], it.mwt_target[t], b * T + t)
                for b, it in enumerate(items) for t in range(len(it.tok_forms)) if it.mwt[t]]
        if mexs:  # normalized per token, not per MWT: rare MWTs (fi_tdt) must not dominate the batch
            losses["mwt_exp"] = self.dec.loss(mexs, flat_tv, reduce="sum") / sum(len(it.tok_forms) for it in items)
        return losses

    # ---- prediction ----------------------------------------------------------------------
    @torch.no_grad()
    def predict(self, items, aligner, use_tags=True, use_vec=True):
        """Returns list of predicted Sentences (same tokens/comments as input)."""
        tvs, tmask = self.encode(items, aligner)
        B, T = tmask.size(0), tmask.size(1)
        flat_tv = tvs["dec"].reshape(-1, self.d)
        is_mwt = self.mwt(tvs["tag"]).argmax(-1).tolist()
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
        for (b, t), s in zip(mpos, self.dec.generate(mexs, flat_tv)):
            parts = [p for p in s.split(SEP_CHAR) if p]
            if len(parts) >= 2:
                expansions[(b, t)] = parts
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
        wvs = {g: self.word_vectors(tvs[g], wt, wp) for g in MIX_GROUPS}
        wv = wvs["tag"]
        W = wv.size(1)
        upos = self.upos(wv).argmax(-1).tolist()
        xpos = self.xpos(wv).argmax(-1).tolist()
        fdict = self.feat_dicts(wv)
        arc, hv = self.arc_scores(wvs["parse"], wmask)
        arc = arc.log_softmax(-1).cpu().numpy()
        heads = []
        for b in range(B):
            n = len(word_tok[b])
            S = np.zeros((n + 1, n + 1))
            S[1:, :] = arc[b, :n, :n + 1]
            heads.append(mst.decode(S)[1:].tolist())
        hp = self._pad(heads)
        labs = self.lab_scores(wvs["parse"], hv, hp).argmax(-1).tolist()
        V = self.vocabs
        names = V.feat_names
        feats = [[fdict[b][i] for i in range(len(word_tok[b]))] for b in range(B)]
        flat_wv = wvs["dec"].reshape(-1, self.d)
        lexs, long_forms = [], []
        for b in range(B):
            for i, f in enumerate(word_forms[b]):
                if len(f) > MAX_DEC_CHARS:  # guard: lemma = form, no decoding
                    GUARD_COUNTS["long_form_lemma_copy"] += 1
                    long_forms.append(f)
                    continue
                tags = V.tag_ids(V.upos.itos[upos[b][i]], feats[b][i]) if use_tags else []
                lexs.append(Example(self.task_lemma, tags, f, None, b * W + i if use_vec else -1))
        gen = iter(self.dec.generate(lexs, flat_wv))
        lemmas = iter([f if len(f) > MAX_DEC_CHARS else next(gen) for b in range(B) for f in word_forms[b]])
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
        items = [featurize(c, aligner, self.vocabs, gold=False) for c in chunks]
        if keep_words:
            for it, c in zip(items, chunks):
                it.given_words = [[w.form for w in t.words] if t.is_mwt else None for t in c.tokens]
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

    # ---- standalone lemmatizer API (no context) ----------------------------------------
    @torch.no_grad()
    def lemmatize_words(self, triples):
        """triples: (form, upos or None, feats-string or None) -> lemmas, no encoder involved."""
        from .data import parse_feats
        exs = [Example(self.task_lemma, self.vocabs.tag_ids(u, parse_feats(f) if f is not None else None), w, None, -1)
               for w, u, f in triples]
        return self.dec.generate(exs, None)
