"""Train: python -m udmono.train --encoder jhu-clsp/mmBERT-base --train X --dev Y [--test Z] --out DIR"""
import argparse
import io
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

from . import conll18_ud_eval as ude
from .conllu import read_conllu, write_conllu
from .data import Aligner, Vocabs, batches, load_items, read_lexicon, save_json, load_json, featurize
from .model import UDModel

METRICS = ["Tokens", "Words", "UPOS", "XPOS", "UFeats", "AllTags", "Lemmas", "UAS", "LAS", "CLAS", "MLAS", "BLEX"]


def evaluate_files(gold_path, sys_path):
    g = ude.load_conllu_file(gold_path)
    s = ude.load_conllu_file(sys_path)
    r = ude.evaluate(g, s)
    return {m: 100 * r[m].f1 for m in METRICS}


def predict_file(model, aligner, inp, outp, batch_size=64):
    model.eval()
    sents = read_conllu(inp)
    dev = model.device
    with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        pred = model.predict_sentences(sents, aligner, batch_size)
    write_conllu(pred, outp)


TASK_GROUPS = {"parse": ("arc", "lab"), "tag": ("mwt", "upos", "xpos", "feats"), "lemma": ("lemma", "mwt_exp")}


def grad_diag(losses, tv):
    """Per task group, the gradient of its loss w.r.t. the shared token vectors (heads only, no encoder backward):
    cosines between groups and norm ratios against parse."""
    g = {}
    for name, keys in TASK_GROUPS.items():
        l = sum(losses[k] for k in keys if k in losses)
        if torch.is_tensor(l) and l.requires_grad:
            gr = torch.autograd.grad(l, tv, retain_graph=True, allow_unused=True)[0]
            if gr is not None:
                g[name] = gr.float().flatten()
    out = {}
    names = list(g)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = g[names[i]], g[names[j]]
            out[f"cos_{names[i]}_{names[j]}"] = (a @ b / (a.norm() * b.norm()).clamp(min=1e-12)).item()
    if "parse" in g:
        for n in names:
            if n != "parse":
                out[f"norm_{n}/parse"] = (g[n].norm() / g["parse"].norm().clamp(min=1e-12)).item()
    return out


def save_model(model, out):
    os.makedirs(out, exist_ok=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
          if k in trainable or not k.startswith("encoder.")}
    torch.save(sd, os.path.join(out, "model.pt"))
    save_json(model.cfg, os.path.join(out, "config.json"))
    save_json(model.vocabs.to_json(), os.path.join(out, "vocabs.json"))


def load_model(path, device):
    from transformers import AutoTokenizer
    cfg = load_json(os.path.join(path, "config.json"))
    vocabs = Vocabs.from_json(load_json(os.path.join(path, "vocabs.json")))
    model = UDModel(cfg, vocabs)
    sd = torch.load(os.path.join(path, "model.pt"), map_location="cpu")
    sd = {("mix.all." + k[4:] if k in ("mix.w", "mix.gamma") else k): v for k, v in sd.items()}  # pre-ModuleDict models
    missing, unexpected = model.load_state_dict(sd, strict=False)
    bad = [k for k in missing if not k.startswith("encoder.")]
    assert not bad and not unexpected, (bad, unexpected)
    model.to(device).eval()
    aligner = Aligner(AutoTokenizer.from_pretrained(cfg["encoder"]), cfg.get("max_sub_per_token", 16))
    return model, aligner


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--dev", required=True)
    ap.add_argument("--test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lexicon", help="TSV form/lemma/upos/feats for extra lemmatizer training")
    ap.add_argument("--lexicon-batch", type=int, default=256)
    ap.add_argument("--lora-r", type=int, default=32, help="0 = full fine-tuning")
    ap.add_argument("--lr-enc", type=float, default=None)
    ap.add_argument("--lr-heads", type=float, default=1e-3)
    ap.add_argument("--per-task-mix", action="store_true", help="separate layer mixes for tagging, parsing, char decoder")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-steps", type=int, default=0, help="0 = auto: 25*sqrt(train words), clipped to [2000, 20000]")
    ap.add_argument("--eval-every", type=int, default=0, help="0 = auto")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of trainable weights; evals score and save "
                    "the EMA weights; 0 = off (live weights)")
    ap.add_argument("--eval-live", action="store_true", help="with --ema, also score the live weights at every eval")
    ap.add_argument("--sub-mask", type=float, default=0.15, help="train: replace input subwords with <mask> at this rate")
    ap.add_argument("--head-dropout", type=float, default=0.33, help="dropout of the arc/label MLPs")
    ap.add_argument("--label-smoothing", type=float, default=0.1, help="on arc and label losses")
    ap.add_argument("--feats-mode", choices=("factored", "bundle"), default="bundle",
                    help="FEATS head: one softmax per feature, or one over whole FEATS strings seen in training")
    ap.add_argument("--lemma-tags-after", action=argparse.BooleanOptionalAction, default=True,
                    help="lemma decoder source = chars then tags (Universal Lemmatizer order; default since "
                    "2026-11-14); --no-lemma-tags-after = the earlier tags-then-chars order")
    ap.add_argument("--train-eval", type=int, default=0, help="also score this many fixed train sentences at every eval")
    ap.add_argument("--grad-diag-every", type=int, default=0, help="log task-gradient cosines on token vectors every N "
                    "steps; 0 = off")
    ap.add_argument("--overfit", type=int, default=0, help="debug: train and dev on first N train sentences")
    a = ap.parse_args(argv)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    log = open(os.path.join(a.out, "train.log"), "a")

    def p(*x):
        s = " ".join(str(y) for y in x)
        print(s, flush=True)
        print(s, file=log, flush=True)

    p("args " + " ".join(f"{k}={v}" for k, v in vars(a).items()))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.encoder)
    aligner = Aligner(tok)
    train_sents = read_conllu(a.train)
    dev_path = a.dev
    if a.overfit:
        train_sents = train_sents[:a.overfit]
        dev_path = os.path.join(a.out, "overfit.conllu")
        write_conllu(train_sents, dev_path)
    lexicon = read_lexicon(a.lexicon) if a.lexicon else []
    vocabs = Vocabs().build(train_sents, lexicon)
    train_eval_path = None
    if a.train_eval:  # fixed subset of train, for train-vs-dev curves
        train_eval_path = os.path.join(a.out, "train_sub.conllu")
        write_conllu(random.Random(0).sample(train_sents, min(a.train_eval, len(train_sents))), train_eval_path)
    items = [featurize(s, aligner, vocabs) for s in train_sents]
    n_words = sum(len(it.word_tok) for it in items)
    max_steps = a.max_steps or int(min(max(25 * math.sqrt(n_words), 2000), 20000))
    eval_every = a.eval_every or max(250, min(1000, max_steps // 20))
    lr_enc = a.lr_enc or (5e-4 if a.lora_r > 0 else 3e-5)
    cfg = {"encoder": a.encoder, "lora_r": a.lora_r, "max_len": a.max_len, "max_sub_per_token": 16,
           "per_task_mix": a.per_task_mix, "sub_mask": a.sub_mask, "label_smoothing": a.label_smoothing,
           "feats_mode": a.feats_mode, "lemma_tags_after": a.lemma_tags_after}
    if a.head_dropout is not None:
        cfg["head_dropout"] = a.head_dropout
    p(f"train sents={len(items)} words={n_words} steps={max_steps} eval_every={eval_every} "
      f"upos={len(vocabs.upos)} xpos={len(vocabs.xpos)} deprel={len(vocabs.deprel)} feats={len(vocabs.feats)} "
      f"chars={len(vocabs.chars)} lexicon={len(lexicon)} device={dev}")

    model = UDModel(cfg, vocabs).to(dev)
    enc_params = [q for n, q in model.named_parameters() if q.requires_grad and n.startswith("encoder.")]
    head_params = [q for n, q in model.named_parameters() if q.requires_grad and not n.startswith("encoder.")]
    p(f"trainable encoder params={sum(q.numel() for q in enc_params):,} heads={sum(q.numel() for q in head_params):,}")
    opt = torch.optim.AdamW([{"params": enc_params, "lr": lr_enc}, {"params": head_params, "lr": a.lr_heads}],
                            weight_decay=0.01)
    warm = max(1, int(0.05 * max_steps))
    def lr_lambda(s):
        return (s + 1) / warm if s < warm else max(0.0, (max_steps - s) / max(1, max_steps - warm))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    ema = {n: q.detach().float().clone() for n, q in model.named_parameters() if q.requires_grad} if a.ema else None
    ema_params = [(n, q) for n, q in model.named_parameters() if q.requires_grad]

    def swap_ema():  # exchange live and EMA weights in place (call twice to restore)
        with torch.no_grad():
            for n, q in ema_params:
                tmp = q.detach().float().clone()
                q.copy_(ema[n])
                ema[n] = tmp

    best, best_step, best_kind, step, epoch, bad_steps = -1.0, 0, "", 0, 0, 0
    best_by = {"live": -1.0, "ema": -1.0}
    t0 = time.time()
    run, gmax = {}, 0.0
    while step < max_steps:
        for idx in batches(items, a.batch_size, shuffle=True, seed=a.seed + epoch):
            if step >= max_steps:
                break
            model.train()
            lex = random.sample(lexicon, min(a.lexicon_batch, len(lexicon))) if lexicon else ()
            rng = {"py": random.getstate(), "torch": torch.get_rng_state(),
                   "cuda": torch.cuda.get_rng_state() if dev.type == "cuda" else None}
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                losses = model.loss([items[i] for i in idx], aligner, lex)
            loss = sum(losses.values())
            diag = None
            if a.grad_diag_every and step % a.grad_diag_every == 0 and torch.isfinite(loss) and model.mix_groups == ("all",):
                diag = grad_diag(losses, model.last_tv)
            if not torch.isfinite(loss):
                bad_steps += 1
                p(f"step {step}: non-finite loss, skipping ({bad_steps})")
                opt.zero_grad(set_to_none=True)
                if bad_steps > 50:
                    sys.exit("too many non-finite losses, aborting")
                continue
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(gn):
                # finite loss but inf/nan grads: clipping would scale every grad by nan and poison all weights
                bad_steps += 1
                badp = [n for n, q in model.named_parameters() if q.grad is not None and not torch.isfinite(q.grad).all()]
                badp.sort(key=lambda n: n.startswith("encoder."))  # heads first: nan flows backward from there
                p(f"step {step}: non-finite grad norm, skipping ({bad_steps}) "
                  + " ".join(f"{k}={v.item():.3f}" for k, v in losses.items())
                  + f" n_bad_params={len(badp)} first={badp[:8]}")
                if bad_steps == 1:
                    trainable = {n for n, q in model.named_parameters() if q.requires_grad}
                    torch.save({"step": step, "idx": idx, "lex": lex, "rng": rng,
                                "params": {k: v.detach().cpu() for k, v in model.state_dict().items()
                                           if k in trainable or not k.startswith("encoder.")}},
                               os.path.join(a.out, "nan_dump.pt"))
                opt.zero_grad(set_to_none=True)
                if bad_steps > 50:
                    sys.exit("too many non-finite steps, aborting")
                continue
            gmax = max(gmax, gn.item())
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            step += 1
            if ema is not None:
                d = min(a.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for n, q in ema_params:
                        ema[n].mul_(d).add_(q.detach().float(), alpha=1 - d)
            if diag:
                p(f"GRAD step {step} " + " ".join(f"{k}={v:.3f}" for k, v in diag.items()))
            for k, v in losses.items():
                run[k] = 0.98 * run.get(k, v.item()) + 0.02 * v.item()
            if step % 50 == 0:
                p(f"step {step} " + " ".join(f"{k}={v:.3f}" for k, v in run.items())
                  + f" gmax={gmax:.1f} {time.time() - t0:.0f}s")
                gmax = 0.0
            if step % eval_every == 0 or step == max_steps:
                kinds = ("live",) if ema is None else ("live", "ema") if a.eval_live else ("ema",)
                for kind in kinds:
                    if kind == "ema":
                        swap_ema()
                    pred = os.path.join(a.out, "dev.pred.conllu")
                    predict_file(model, aligner, dev_path, pred)
                    m = evaluate_files(dev_path, pred)
                    score = (m["LAS"] + m["MLAS"] + m["BLEX"]) / 3
                    tag = "EVAL" if kind == "live" else "EVAL-EMA"
                    p(f"{tag} step {step} " + " ".join(f"{k}={m[k]:.2f}" for k in METRICS) + f" sel={score:.2f}")
                    if kind == kinds[-1] and train_eval_path:
                        tp = os.path.join(a.out, "train_sub.pred.conllu")
                        predict_file(model, aligner, train_eval_path, tp)
                        mt = evaluate_files(train_eval_path, tp)
                        p(f"EVAL-TRAIN step {step} " + " ".join(f"{k}={mt[k]:.2f}" for k in METRICS)
                          + f" sel={(mt['LAS'] + mt['MLAS'] + mt['BLEX']) / 3:.2f}")
                    if kind == kinds[0]:
                        for g, mix in model.mix.items():
                            p(f"  mix {g}: gamma={mix.gamma.item():.2f} w=" + " ".join(f"{x:.2f}" for x in mix.w.softmax(0).tolist()))
                    best_by[kind] = max(best_by[kind], score)
                    if score > best:
                        best, best_step, best_kind = score, step, kind
                        save_model(model, a.out)
                        p(f"  saved best (sel={best:.2f}, {kind})")
                    if kind == "ema":
                        swap_ema()
        epoch += 1

    p(f"done. best sel={best:.2f} at step {best_step} ({best_kind}); best live={best_by['live']:.2f} ema={best_by['ema']:.2f}")
    model, aligner = load_model(a.out, dev)
    final = {}
    for split, path in [("dev", dev_path), ("test", a.test)]:
        if not path:
            continue
        pred = os.path.join(a.out, f"{split}.pred.conllu")
        predict_file(model, aligner, path, pred)
        final[split] = evaluate_files(path, pred)
        p(f"FINAL {split} " + " ".join(f"{k}={final[split][k]:.2f}" for k in METRICS))
    save_json(final, os.path.join(a.out, "scores.json"))


if __name__ == "__main__":
    main()
