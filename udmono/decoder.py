"""Character seq2seq decoder with pointer-generator copy (as-is and lowercased copy).

Used for lemmatization and multiword-token expansion. The tags and the context vector are
optional (MWT expansion has no tags; training drops them at random):

  source sequence : [task] chars [UPOS=..] [Feat=Val]...  (Universal Lemmatizer order)
  decoder init    : f(context vector or learned null, source summary)
  output dist     : g_gen * P_vocab + g_copy * Copy(src) + g_low * Copy(lower(src))

Why copying: most lemmas are mostly the form (Finnish "taloissa" -> "talo"), so copying characters generalizes to
unseen words and to characters never seen in training (out-of-vocabulary chars get temporary ids, "ext" below).
The lowercased copy handles sentence-initial capitals without a separate casing model. The context vector (the word's
encoder vector) lets the lemma depend on the sentence, e.g. for ambiguous forms; it stays (owner decision).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import PAD, UNK, BOS, EOS, SEP, SEP_CHAR


class Example:
    __slots__ = ("task", "tags", "src", "tgt", "cond")

    def __init__(self, task, tags, src, tgt=None, cond=-1):
        # task: tag id; tags: list of tag ids; src/tgt: str; cond: row in cond matrix or -1
        self.task, self.tags, self.src, self.tgt, self.cond = task, tags, src, tgt, cond


class CharDecoder(nn.Module):
    def __init__(self, vocabs, cond_dim, emb=128, hid=256, dec=512, dropout=0.2):
        super().__init__()
        self.V = len(vocabs.chars)
        self.vocabs = vocabs
        self.src_emb = nn.Embedding(self.V + len(vocabs.tags), emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(self.V, emb, padding_idx=PAD)
        self.enc = nn.GRU(emb, hid, batch_first=True, bidirectional=True)
        self.cond_proj = nn.Linear(cond_dim, dec)
        self.null_cond = nn.Parameter(torch.zeros(dec))
        self.init = nn.Linear(dec + 2 * hid, dec)
        self.cell = nn.GRUCell(emb + 2 * hid, dec)
        self.att = nn.Linear(dec, 2 * hid, bias=False)
        self.out = nn.Linear(dec + 2 * hid + dec, self.V)
        self.gate = nn.Linear(dec + 2 * hid + emb, 3)
        self.drop = nn.Dropout(dropout)

    # ---- tensorization ---------------------------------------------------------
    def _char_id(self, ch):
        return self.vocabs.chars.get(ch, UNK)

    def tensorize(self, exs, device):
        V = self.V
        n = len(exs)
        srcs, copy_ok, ext, ext_low, oovs, tgts = [], [], [], [], [], []
        for e in exs:
            oov = {}

            def ext_id(ch):
                i = self.vocabs.chars.get(ch, -1)
                if i >= 0:
                    return i
                if ch not in oov:
                    oov[ch] = V + len(oov)
                return oov[ch]

            tags = [V + t for t in e.tags]
            prefix, suffix = [V + e.task], tags
            chars = list(e.src)
            src = prefix + [self._char_id(c) for c in chars] + suffix
            ok = [0] * len(prefix) + [1] * len(chars) + [0] * len(suffix)
            ex = [0] * len(prefix) + [ext_id(c) for c in chars] + [0] * len(suffix)
            lows = [c.lower() if len(c.lower()) == 1 else c for c in chars]
            exl = [0] * len(prefix) + [ext_id(c) for c in lows] + [0] * len(suffix)
            srcs.append(src); copy_ok.append(ok); ext.append(ex); ext_low.append(exl); oovs.append(oov)
            if e.tgt is not None:
                t = []
                for c in e.tgt:
                    if c == SEP_CHAR:
                        t.append(SEP)
                    else:
                        i = self.vocabs.chars.get(c, -1)
                        t.append(i if i >= 0 else oov.get(c, UNK))
                tgts.append(t + [EOS])
        S = max(len(s) for s in srcs)

        def pad(rows, L, v=0):
            return torch.tensor([r + [v] * (L - len(r)) for r in rows], dtype=torch.long, device=device)

        b = {"src": pad(srcs, S), "copy_ok": pad(copy_ok, S).bool(), "ext": pad(ext, S),
             "ext_low": pad(ext_low, S), "len": torch.tensor([len(s) for s in srcs]),
             "n_oov": max(len(o) for o in oovs), "oovs": oovs,
             "cond_idx": torch.tensor([e.cond for e in exs], dtype=torch.long, device=device)}
        if tgts:
            T = max(len(t) for t in tgts)
            out = pad(tgts, T, PAD)
            inp = torch.cat([torch.full((n, 1), BOS, device=device), out[:, :-1]], 1)
            b["tgt_in"] = inp.masked_fill(inp >= V, UNK)
            b["tgt_out"] = out
        return b

    # ---- model -------------------------------------------------------------------
    def _encode(self, b, cond):
        src = b["src"]
        mask = src != PAD
        e = self.drop(self.src_emb(src))
        packed = nn.utils.rnn.pack_padded_sequence(e, b["len"], batch_first=True, enforce_sorted=False)
        h, _ = self.enc(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True, total_length=src.size(1))
        summ = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        ci = b["cond_idx"]
        c = self.null_cond.expand(src.size(0), -1)
        if cond is not None and (ci >= 0).any():
            pc = self.cond_proj(self.drop(cond[ci.clamp(min=0)].float()))
            c = torch.where((ci >= 0).unsqueeze(-1), pc, c)
        h0 = torch.tanh(self.init(torch.cat([c, summ], -1)))
        return h, mask, c, h0

    def _step(self, y_prev, state, ctx, h, mask, b, c):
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
        g = g.masked_fill(torch.cat([torch.zeros_like(has_copy), ~has_copy, ~has_copy], 1), -1e9).softmax(-1)
        P = torch.zeros(p_gen.size(0), self.V + b["n_oov"], device=p_gen.device, dtype=p_gen.dtype)
        P[:, :self.V] = g[:, :1] * p_gen
        P.scatter_add_(1, b["ext"], g[:, 1:2] * catt)
        P.scatter_add_(1, b["ext_low"], g[:, 2:3] * catt)
        return P, state, ctx

    def loss(self, exs, cond, reduce="mean"):
        """Mean (or sum, reduce="sum") over examples of summed char NLL."""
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
                lp = torch.log(P.gather(1, y.unsqueeze(1)).squeeze(1) + 1e-12)
                nll = nll - lp * (y != PAD)
        return nll.sum() if reduce == "sum" else nll.mean()

    @torch.no_grad()
    def generate(self, exs, cond, max_extra=20, chunk=2048):
        out = []
        for i in range(0, len(exs), chunk):
            out.extend(self._generate(exs[i:i + chunk], cond, max_extra))
        return out

    def _generate(self, exs, cond, max_extra):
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
                nxt = nxt.masked_fill(done, PAD)
                outs.append(nxt)
                done = done | (nxt == EOS)
                if done.all():
                    break
                y = nxt.masked_fill(nxt >= self.V, UNK)
        ids = torch.stack(outs, 1).tolist()
        res = []
        itos = self.vocabs.chars.itos
        for k, row in enumerate(ids):
            s = []
            for i in row:
                if i in (EOS, PAD):
                    break
                if i == SEP:
                    s.append(SEP_CHAR)
                elif i >= self.V:
                    s.append(inv[k].get(i, ""))
                elif i > SEP:
                    s.append(itos[i])
            res.append("".join(s))
        return res
