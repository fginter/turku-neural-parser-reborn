"""Character seq2seq decoder with pointer-generator copy (as-is and lowercased copy).

Used for lemmatization and multiword-token expansion. The tags and the context vector are
optional (MWT expansion has no tags; training drops them at random):

  source sequence : [task] chars [UPOS=..] [Feat=Val]...  (Universal Lemmatizer order)
  decoder init    : f(context vector or learned null, source summary)
  output dist     : g_gen * P_vocab + g_copy * Copy(src) + g_low * Copy(lower(src))

Why copying: most lemmas are mostly the form (Finnish "taloissa" -> "talo"), so copying characters generalizes to
unseen words and to characters never seen in training (out-of-vocabulary chars get temporary ids, "ext" below).
The lowercased copy handles sentence-initial capitals without a separate casing model. The context vector (the word's
encoder vector) lets the lemma depend on the sentence, e.g. for ambiguous forms; it stays.

Case-invariant lemmas (lower_task set, config "lemma_lower"; udmono/casing.py): for that task the source is the
lowercased form and the target the lowercased lemma, so "Öitä" and "öitä" are the same input to the character model;
every source character also gets embeddings of the Unicode category and script of the ORIGINAL character (where the
capitals were), and a casing head on (context, source summary) predicts the casing class that restores the lemma.
Models without the flag have none of these modules (their checkpoints load unchanged).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import casing
from .data import PAD, UNK, BOS, EOS, SEP, SEP_CHAR


class Example:
    """One decoder input. task: the task tag id (TASK_LEMMA or TASK_MWT); tags: tag ids (UPOS, Feat=Val) appended
    after the characters; src: the input form; tgt: the target string (None at inference; MWT parts joined with
    SEP_CHAR); cond: row of the context-vector matrix passed to loss/generate, or -1 for none (learned null)."""
    __slots__ = ("task", "tags", "src", "tgt", "cond")

    def __init__(self, task, tags, src, tgt=None, cond=-1):
        # task: tag id; tags: list of tag ids; src/tgt: str; cond: row in cond matrix or -1
        self.task, self.tags, self.src, self.tgt, self.cond = task, tags, src, tgt, cond


class CharDecoder(nn.Module):
    """BiGRU encoder over the source sequence, GRU decoder with attention and a three-way output mixture (generate /
    copy / copy lowercased). Greedy decoding (beam() only for the lemma lexicon veto). Runs in fp32 (autocast off) whatever the model's precision.

    Ids: target characters are 0..V-1 (vocabs.chars; the first ids are PAD, UNK, BOS, EOS, SEP); source tags are
    V + tag id in the same source embedding. Characters outside the vocabulary get per-example extended ids V, V+1,
    ... ("ext"), so the copy distribution can still produce them."""

    def __init__(self, vocabs, cond_dim, emb=128, hid=256, dec=512, dropout=0.2, lower_task=None):
        """cond_dim: width of the context vectors (the encoder's d); emb: char/tag embedding size; hid: encoder GRU
        size per direction; dec: decoder GRU size. lower_task: the task tag id decoded case-invariantly (the
        lemma task), or None."""
        super().__init__()
        self.V = len(vocabs.chars)
        self.vocabs = vocabs
        self.src_emb = nn.Embedding(self.V + len(vocabs.tags), emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(self.V, emb, padding_idx=PAD)
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.cond_proj = nn.Linear(cond_dim, dec)       # context vector -> decoder space
        self.null_cond = nn.Parameter(torch.zeros(dec))  # used when an example has no context vector (cond = -1)
        self.init = nn.Linear(dec + 2 * hid, dec)        # initial decoder state from (context, source summary)
        self.cell = nn.GRUCell(emb + 2 * hid, dec)       # input: previous char + previous attention context
        self.att = nn.Linear(dec, 2 * hid, bias=False)   # bilinear attention: state W h_s
        self.out = nn.Linear(dec + 2 * hid + dec, self.V)  # vocabulary distribution from (state, attention, context)
        self.gate = nn.Linear(dec + 2 * hid + emb, 3)    # mixture weights: generate, copy, copy lowercased
        self.drop = nn.Dropout(dropout)
        self.lower_task = lower_task
        if lower_task is not None:
            self.cat_emb = nn.Embedding(casing.N_CAT, emb, padding_idx=0)
            self.script_emb = nn.Embedding(casing.N_SCRIPT, emb, padding_idx=0)
            self.case_head = nn.Sequential(nn.Linear(dec + 2 * hid, 256), nn.Tanh(),
                                           nn.Linear(256, len(casing.CLASSES)))

    # ---- tensorization ---------------------------------------------------------
    def _char_id(self, ch):
        """Vocabulary id of a source character (UNK if unseen; the copy path uses ext ids instead)."""
        return self.vocabs.chars.get(ch, UNK)

    def tensorize(self, exs, device):
        """Examples -> batch dict of padded tensors:
          src (n, S)        task tag, character ids, tags (tags as V + id)
          copy_ok (n, S)    True at character positions (only characters can be copied, never tags)
          ext, ext_low      copy target id of each source position as is / lowercased (in-vocab id or ext id)
          len, n_oov, oovs  source lengths; most ext ids in an example; per-example {char: ext id}
          cond_idx (n,)     context-vector row or -1
          tgt_in, tgt_out   with targets only: decoder input (BOS + target, ext ids as UNK) and output (target + EOS)
        """
        V = self.V
        n = len(exs)
        srcs, copy_ok, ext, ext_low, oovs, tgts = [], [], [], [], [], []
        cats, scripts, case_cls = [], [], []
        for e in exs:
            oov = {}

            def ext_id(ch):  # in-vocab id, else this example's extended id for the character
                i = self.vocabs.chars.get(ch, -1)
                if i >= 0:
                    return i
                if ch not in oov:
                    oov[ch] = V + len(oov)
                return oov[ch]

            tags = [V + t for t in e.tags]
            prefix, suffix = [V + e.task], tags
            low = self.lower_task is not None and e.task == self.lower_task
            if low:  # lowercased source; category/script features of the original character each piece came from
                lo, orig = casing.lower(e.src)
                chars, fsrc = list(lo), [e.src[i] for i in orig]
            else:
                chars = fsrc = list(e.src)
            tgt_str, cls = e.tgt, -100
            if low and e.tgt is not None:
                tgt_str, cls = casing.gold(e.tgt, e.src)
            if self.lower_task is not None:
                cf = [casing.char_feats(c) for c in fsrc]
                pad0 = [0] * len(prefix)
                cats.append(pad0 + [f[0] for f in cf] + [0] * len(suffix))
                scripts.append(pad0 + [f[1] for f in cf] + [0] * len(suffix))
                case_cls.append(cls)
            src = prefix + [self._char_id(c) for c in chars] + suffix
            ok = [0] * len(prefix) + [1] * len(chars) + [0] * len(suffix)
            ex = [0] * len(prefix) + [ext_id(c) for c in chars] + [0] * len(suffix)
            lows = [c.lower() if len(c.lower()) == 1 else c for c in chars]  # keep 1:1 ('İ'.lower() is 2 chars)
            exl = [0] * len(prefix) + [ext_id(c) for c in lows] + [0] * len(suffix)
            srcs.append(src); copy_ok.append(ok); ext.append(ex); ext_low.append(exl); oovs.append(oov)
            if e.tgt is not None:
                t = []
                for c in tgt_str:
                    if c == SEP_CHAR:  # MWT part boundary
                        t.append(SEP)
                    else:
                        i = self.vocabs.chars.get(c, -1)
                        t.append(i if i >= 0 else oov.get(c, UNK))  # unseen and not in the source: unlearnable
                tgts.append(t + [EOS])
        S = max(len(s) for s in srcs)

        def pad(rows, L, v=0):
            return torch.tensor([r + [v] * (L - len(r)) for r in rows], dtype=torch.long, device=device)

        b = {"src": pad(srcs, S), "copy_ok": pad(copy_ok, S).bool(), "ext": pad(ext, S),
             "ext_low": pad(ext_low, S), "len": torch.tensor([len(s) for s in srcs]),
             "n_oov": max(len(o) for o in oovs), "oovs": oovs,
             "cond_idx": torch.tensor([e.cond for e in exs], dtype=torch.long, device=device)}
        if self.lower_task is not None:
            b["cat"], b["script"] = pad(cats, S), pad(scripts, S)
            b["case_cls"] = torch.tensor(case_cls, dtype=torch.long, device=device)
            b["lower"] = [self.lower_task == e.task for e in exs]
        if tgts:
            T = max(len(t) for t in tgts)
            out = pad(tgts, T, PAD)
            inp = torch.cat([torch.full((n, 1), BOS, device=device), out[:, :-1]], 1)
            b["tgt_in"] = inp.masked_fill(inp >= V, UNK)
            b["tgt_out"] = out
        return b

    # ---- model -------------------------------------------------------------------
    def _encode(self, b, cond):
        """Encode the source. cond: (rows, cond_dim) context vectors indexed by cond_idx, or None.
        Returns h (n, S, 2*hid) encoder states, mask (n, S), c (n, dec) projected context (or null) and h0, the
        initial decoder state."""
        src = b["src"]
        mask = src != PAD
        e = self.src_emb(src)
        if self.lower_task is not None:
            e = e + self.cat_emb(b["cat"]) + self.script_emb(b["script"])
        e = self.drop(e)
        packed = nn.utils.rnn.pack_padded_sequence(e, b["len"], batch_first=True, enforce_sorted=False)
        h, _ = self.enc(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=src.size(1))
        summ = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)  # mean of the encoder states
        ci = b["cond_idx"]
        c = self.null_cond.expand(src.size(0), -1)
        if cond is not None and (ci >= 0).any():
            pc = self.cond_proj(self.drop(cond[ci.clamp(min=0)].float()))
            c = torch.where((ci >= 0).unsqueeze(-1), pc, c)
        h0 = torch.tanh(self.init(torch.cat([c, summ], -1)))
        if self.lower_task is not None:
            b["case_logits"] = self.case_head(self.drop(torch.cat([c, summ], -1)))
        return h, mask, c, h0

    def _step(self, y_prev, state, ctx, h, mask, b, c):
        """One decoder step: previous char ids (n,) -> P (n, V + n_oov) output probabilities, new state, new ctx.

        P = g_gen * softmax(out) on the vocabulary + g_copy * attention scattered onto the source characters' ext ids
        + g_low * the same onto their lowercased ext ids. Copy attention is the same scores as the context attention
        but over characters only. Examples without characters (empty src) can only generate."""
        emb = self.drop(self.tgt_emb(y_prev))
        state = self.cell(torch.cat([emb, ctx], -1), state)
        sc = torch.einsum("bd,bsd->bs", self.att(state), h)
        att = sc.masked_fill(~mask, -1e9).softmax(-1)
        catt = sc.masked_fill(~b["copy_ok"], -1e9).softmax(-1)
        has_copy = b["copy_ok"].any(1, keepdim=True)
        ctx = torch.einsum("bs,bsd->bd", att, h)
        feat = torch.cat([state, ctx], -1)
        p_gen = self.out(self.drop(torch.cat([feat, c], -1))).softmax(-1)
        g = self.gate(torch.cat([feat, emb], -1))
        # copy gates are disabled (-inf) where there is nothing to copy
        g = g.masked_fill(torch.cat([torch.zeros_like(has_copy), ~has_copy, ~has_copy], 1), -1e9).softmax(-1)
        P = torch.zeros(p_gen.size(0), self.V + b["n_oov"], device=p_gen.device, dtype=p_gen.dtype)
        P[:, :self.V] = g[:, :1] * p_gen
        P.scatter_add_(1, b["ext"], g[:, 1:2] * catt)
        P.scatter_add_(1, b["ext_low"], g[:, 2:3] * catt)
        return P, state, ctx

    def loss(self, exs, cond, reduce="mean"):
        """Teacher-forced training loss: mean (or sum, reduce="sum") over examples of the summed character NLL,
        including EOS. cond: context-vector matrix the examples' cond indices point into. None if exs is empty."""
        if not exs:
            return None
        dev = self.null_cond.device
        b = self.tensorize(exs, dev)
        with torch.autocast(device_type=dev.type, enabled=False):
            h, mask, c, state = self._encode(b, cond)
            ctx = torch.zeros(h.size(0), h.size(2), device=dev)
            nll = torch.zeros(h.size(0), device=dev)
            for t in range(b["tgt_in"].size(1)):
                P, state, ctx = self._step(b["tgt_in"][:, t], state, ctx, h, mask, b, c)
                y = b["tgt_out"][:, t]
                # P is a mixture of probabilities (not logits), so log of the gathered probability; padding masked
                lp = torch.log(P.gather(1, y.unsqueeze(1)).squeeze(1) + 1e-12)
                nll = nll - lp * (y != PAD)
            if self.lower_task is not None:  # casing class of case-invariant examples (others: -100, no loss)
                nll = nll + F.cross_entropy(b["case_logits"], b["case_cls"], ignore_index=-100, reduction="none")
        return nll.sum() if reduce == "sum" else nll.mean()

    @torch.no_grad()
    def generate(self, exs, cond, max_extra=20, chunk=2048):
        """Greedy decoding -> one string per example (MWT parts joined with SEP_CHAR). At most len(src) + max_extra
        characters; examples are processed in chunks of `chunk` to bound memory."""
        out = []
        for i in range(0, len(exs), chunk):
            out.extend(self._generate(exs[i:i + chunk], cond, max_extra))
        return out

    def _generate(self, exs, cond, max_extra):
        """generate() for one chunk: all examples step together until every one has produced EOS."""
        if not exs:
            return []
        dev = self.null_cond.device
        b = self.tensorize(exs, dev)
        inv = [{v: k for k, v in o.items()} for o in b["oovs"]]
        with torch.autocast(device_type=dev.type, enabled=False):
            h, mask, c, state = self._encode(b, cond)
            n = h.size(0)
            ctx = torch.zeros(n, h.size(2), device=dev)
            y = torch.full((n,), BOS, dtype=torch.long, device=dev)
            done = torch.zeros(n, dtype=torch.bool, device=dev)
            outs = []
            for _ in range(max(len(e.src) for e in exs) + max_extra):
                P, state, ctx = self._step(y, state, ctx, h, mask, b, c)
                nxt = P.argmax(-1)
                nxt = nxt.masked_fill(done, PAD)  # finished examples emit PAD
                outs.append(nxt)
                done = done | (nxt == EOS)
                if done.all():
                    break
                y = nxt.masked_fill(nxt >= self.V, UNK)  # a copied OOV char is fed back as UNK (no embedding)
        # ids -> strings: stop at EOS/PAD, SEP -> SEP_CHAR, ext ids -> the source character, skip other specials
        ids = torch.stack(outs, 1).tolist()
        res = [self._ids_to_str(row, inv[k]) for k, row in enumerate(ids)]
        if self.lower_task is not None:
            cls = b["case_logits"].argmax(-1).tolist()
            res = [casing.restore(r, casing.CLASSES[k], e.src) if low else r
                   for r, k, e, low in zip(res, cls, exs, b["lower"])]
        return res

    def _ids_to_str(self, row, inv):
        """Decoded ids -> string: stop at EOS/PAD, SEP -> SEP_CHAR, ext ids -> the source character."""
        s, itos = [], self.vocabs.chars.itos
        for i in row:
            if i in (EOS, PAD):
                break
            if i == SEP:
                s.append(SEP_CHAR)
            elif i >= self.V:
                s.append(inv.get(i, ""))
            elif i > SEP:
                s.append(itos[i])
        return "".join(s)

    @torch.no_grad()
    def beam(self, exs, cond, k, max_extra=20, chunk=512):
        """Beam search of width k -> per example [(string, summed log-prob)] best first, duplicates (after casing
        restoration) dropped. Used only for the lemma lexicon veto (udmono/lexicon.py) on the few words whose greedy
        lemma is unknown, so it favours simplicity over speed."""
        out = []
        for i in range(0, len(exs), chunk):
            out.extend(self._beam(exs[i:i + chunk], cond, k, max_extra))
        return out

    def _beam(self, exs, cond, K, max_extra):
        if not exs:
            return []
        dev = self.null_cond.device
        b = self.tensorize(exs, dev)
        inv = [{v: k for k, v in o.items()} for o in b["oovs"]]
        with torch.autocast(device_type=dev.type, enabled=False):
            h, mask, c, state = self._encode(b, cond)
            n, Vx = h.size(0), self.V + b["n_oov"]

            def rep(x):
                return x.repeat_interleave(K, 0)
            h, mask, c, state = rep(h), rep(mask), rep(c), rep(state)
            bb = {"copy_ok": rep(b["copy_ok"]), "ext": rep(b["ext"]), "ext_low": rep(b["ext_low"]), "n_oov": b["n_oov"]}
            ctx = torch.zeros(n * K, h.size(2), device=dev)
            y = torch.full((n * K,), BOS, dtype=torch.long, device=dev)
            scores = torch.full((n, K), float("-inf"), device=dev)
            scores[:, 0] = 0  # one live hypothesis per example at the start
            done = torch.zeros(n * K, dtype=torch.bool, device=dev)
            hist = torch.zeros(n * K, 0, dtype=torch.long, device=dev)
            base = (torch.arange(n, device=dev) * K).unsqueeze(1)
            for _ in range(max(len(e.src) for e in exs) + max_extra):
                P, state, ctx = self._step(y, state, ctx, h, mask, bb, c)
                lp = torch.log(P + 1e-12)
                lp[done] = float("-inf")  # a finished hypothesis only extends with PAD, at no cost
                lp[done, PAD] = 0.0
                top, idx = (scores.view(-1, 1) + lp).view(n, K * Vx).topk(K, -1)
                rows = (base + idx // Vx).view(-1)
                tok = (idx % Vx).view(-1)
                state, ctx, done, hist = state[rows], ctx[rows], done[rows], hist[rows]
                hist = torch.cat([hist, tok.unsqueeze(1)], 1)
                done = done | (tok == EOS)
                scores = top
                if done.all():
                    break
                y = tok.masked_fill(tok >= self.V, UNK)
        cls = b["case_logits"].argmax(-1).tolist() if self.lower_task is not None else None
        hist, scores = hist.tolist(), scores.tolist()
        res = []
        for i in range(n):
            seen, cands = set(), []
            for j in range(K):
                if scores[i][j] == float("-inf"):
                    continue
                s = self._ids_to_str(hist[i * K + j], inv[i])
                if cls is not None and b["lower"][i]:
                    s = casing.restore(s, casing.CLASSES[cls[i]], exs[i].src)
                if s not in seen:
                    seen.add(s)
                    cands.append((s, scores[i][j]))
            res.append(cands)
        return res
