"""Model packs: one directory per treebank, all sharing one base encoder.

A pack (<root>/<code>/) holds only what is specific to the treebank:
  meta.json                       code, language, treebank, UD version, license, train size, dev scores
  parser.safetensors              parser LoRA weights + heads   (keys as in a training run's model.pt)
  parser_config.json, vocabs.json
  seg.safetensors, seg_config.json  segmenter LoRA weights + head
<root>/catalog.json lists the treebanks (by UD treebank code, e.g. fi_tdt). A root is a local directory or a
Hugging Face Hub model repo; from the Hub, catalog.json and each requested pack are downloaded on first use.

Store loads the base encoder once and adds each (treebank, stage) as a named peft adapter; switching treebanks or
stages is peft's set_adapter (no weights are copied, the base is never reloaded).
Export: python -m udmono.packs export --parser RUN --seg RUN --ud-dir UD_X-Y --ud-version 2.18 --out ROOT
        python -m udmono.packs catalog ROOT
"""
import argparse
import glob
import json
import os
import re

PACK_FORMAT = 1
DEFAULT_MODELS = os.environ.get("UDMONO_MODELS", "TurkuNLP/udmono-models")  # placeholder until the name is decided
STAGES = ("parse", "seg")
FILES = {"parse": ("parser.safetensors", "parser_config.json"), "seg": ("seg.safetensors", "seg_config.json")}


def _load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


# ---- sources: local directory or Hub repo ------------------------------------------------------------------------
def fetch(source, pattern):
    """Local path of `pattern` (a file or a pack directory) under source, downloading it from the Hub if needed."""
    if os.path.isdir(source):
        return os.path.join(source, pattern)
    from huggingface_hub import snapshot_download
    root = snapshot_download(source, allow_patterns=[pattern, pattern + "/*"])
    return os.path.join(root, pattern)


def read_catalog(source):
    """Hub repo: its catalog.json. Local root: built from the packs present (a partial copy of a root just works)."""
    if os.path.isdir(source):
        cat = build_catalog(source)
        if not cat["treebanks"]:
            raise FileNotFoundError(f"{source}: no packs (<code>/meta.json)")
        return cat
    if os.sep in source.strip("/").replace("/", "", 1) or source.startswith((".", "/", "~")):
        raise FileNotFoundError(f"{source}: no such directory")  # a path, not a Hub repo id
    return _load_json(fetch(source, "catalog.json"))


def build_catalog(root):
    """Catalog from the packs' meta.json."""
    tbs = {}
    for m in sorted(glob.glob(os.path.join(root, "*", "meta.json"))):
        meta = _load_json(m)
        tbs[meta["code"]] = {k: meta[k] for k in ("language", "language_name", "treebank", "ud_version", "license",
                                                    "train_sentences")}
    return {"format": PACK_FORMAT, "treebanks": tbs}


def resolve(catalog, name):
    if name in catalog["treebanks"]:
        return name
    lang = name.split("_")[0]
    near = sorted(c for c in catalog["treebanks"] if c.split("_")[0] == lang)
    raise KeyError(f"unknown treebank {name!r}; " + (f"did you mean {', '.join(near)}?" if near else
                   "see the list of available treebanks (udmono list)"))


# ---- shared encoder + adapters ---------------------------------------------------------------------------------
class Store:
    """Loaded treebanks over one shared encoder. get(code) -> Treebank (loaded on first use)."""

    def __init__(self, source=None, device="cpu"):
        self.source = source or DEFAULT_MODELS
        self.device = device
        self.catalog = read_catalog(self.source)
        self.encoder = self.tokenizer = self.enc_cfg = None
        self.active = None
        self.loaded = {}

    def resolve(self, name):
        """UD treebank code ('fi_tdt'); anything else is a KeyError naming the candidates."""
        return resolve(self.catalog, name)

    def get(self, name):
        code = self.resolve(name)
        if code not in self.loaded:
            self.loaded[code] = Treebank(self, code, fetch(self.source, code))
        return self.loaded[code]

    def _base(self, cfg):
        """The shared encoder; every pack must use the same base model and LoRA rank (the frozen recipe)."""
        key = (cfg["encoder"], cfg["lora_r"])
        if self.enc_cfg is None:
            from transformers import AutoModel, AutoTokenizer
            self.enc_cfg = key
            self.base = AutoModel.from_pretrained(cfg["encoder"]).to(self.device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(cfg["encoder"])
        elif key != self.enc_cfg:
            raise ValueError(f"pack needs encoder {key}, but {self.enc_cfg} is loaded; packs with different base "
                             "models need separate Pipelines")

    def add_adapter(self, name, cfg, state):
        """Add the LoRA weights in `state` (keys as saved by training, 'encoder.' prefix and adapter 'default')
        as adapter `name`."""
        from peft import LoraConfig, get_peft_model
        self._base(cfg)
        def lora(targets):
            return LoraConfig(r=cfg["lora_r"], lora_alpha=2 * cfg["lora_r"], lora_dropout=0.05,
                              target_modules=targets)
        if self.encoder is None:  # as in training
            self.encoder = get_peft_model(self.base, lora("all-linear"), adapter_name=name)
            self.targets = self.encoder.peft_config[name].target_modules  # 'all-linear' resolved to module names
            assert not isinstance(self.targets, str), f"peft did not resolve target_modules: {self.targets!r}"
            self.targets = set(self.targets)
        else:  # explicit names: 'all-linear' would be re-resolved on a model that already has LoRA wrappers
            self.encoder.add_adapter(name, lora(self.targets))
        sd = {k[len("encoder."):].replace(".default.", f".{name}."): v for k, v in state.items()
              if k.startswith("encoder.")}
        missing, unexpected = self.encoder.load_state_dict(sd, strict=False)
        missing = [k for k in missing if f".{name}." in k]
        assert not missing and not unexpected, (name, missing[:3], unexpected[:3])
        self.encoder.to(self.device).eval()
        self.active = None

    def activate(self, name):
        if self.active != name:
            self.encoder.set_adapter(name)
            self.active = name


class Treebank:
    """One treebank's parser and segmenter heads; their LoRA weights are adapters '<code>__parse'/'<code>__seg'."""

    def __init__(self, store, code, path):
        from safetensors.torch import load_file
        from .data import Aligner, Vocabs
        from .model import UDModel
        from .segment import build_model
        self.store, self.code, self.path = store, code, path
        self.meta = _load_json(os.path.join(path, "meta.json"))
        self.models = {}
        for stage in STAGES:
            wfile, cfile = FILES[stage]
            if not os.path.exists(os.path.join(path, wfile)):
                continue
            cfg = _load_json(os.path.join(path, cfile))
            state = load_file(os.path.join(path, wfile))
            name = f"{code}__{stage}"
            store.add_adapter(name, cfg, state)
            if stage == "parse":
                vocabs = Vocabs.from_json(_load_json(os.path.join(path, "vocabs.json")))
                model = UDModel(cfg, vocabs, encoder=store.encoder)
                aligner = Aligner(store.tokenizer, cfg.get("max_sub_per_token", 16))
            else:
                model = build_model(cfg, encoder=store.encoder)
                model.cfg = cfg
                aligner = Aligner(store.tokenizer)
            heads = {k: v for k, v in state.items() if not k.startswith("encoder.")}
            missing, unexpected = model.load_state_dict(heads, strict=False)
            bad = [k for k in missing if not k.startswith("encoder.")]
            assert not bad and not unexpected, (code, stage, bad[:3], unexpected[:3])
            self.models[stage] = (model.to(store.device).eval(), aligner, name)

    def has(self, stage):
        return stage in self.models

    def stage(self, stage):
        """(model, aligner) with this treebank's adapter for `stage` active on the shared encoder."""
        if stage not in self.models:
            raise ValueError(f"{self.code}: pack has no {'segmenter' if stage == 'seg' else 'parser'}")
        model, aligner, name = self.models[stage]
        self.store.activate(name)
        return model, aligner


# ---- export ------------------------------------------------------------------------------------------------------
def _readme_field(ud_dir, field):
    for f in ("README.md", "README.txt", "README"):
        p = os.path.join(ud_dir, f)
        if os.path.exists(p):
            for line in open(p, encoding="utf-8", errors="replace"):
                m = re.match(rf"^{field}:\s*(.+?)\s*$", line)
                if m:
                    return m.group(1)
    return None


def export(parser_dir, seg_dir, ud_dir, ud_version, out_root):
    """Training run dirs -> pack <out_root>/<code>/. Weights are written as saved (fp32), so outputs are identical to
    the run dirs'."""
    import torch
    from safetensors.torch import save_file
    train = glob.glob(os.path.join(ud_dir, "*-ud-train.conllu"))
    assert len(train) == 1, f"{ud_dir}: need exactly one *-ud-train.conllu"
    code = os.path.basename(train[0])[:-len("-ud-train.conllu")]
    name = os.path.basename(os.path.normpath(ud_dir))
    lang_name, tb = name[len("UD_"):].rsplit("-", 1)
    n_train = sum(1 for line in open(train[0], encoding="utf-8") if line.startswith("1\t"))
    out = os.path.join(out_root, code)
    os.makedirs(out, exist_ok=True)
    meta = {"format": PACK_FORMAT, "code": code, "language": code.split("_")[0],
            "language_name": lang_name.replace("_", " "), "treebank": name, "ud_version": ud_version,
            "license": _readme_field(ud_dir, "License") or "unknown", "train_sentences": n_train, "dev_scores": {}}
    for stage, src, wname in (("parse", parser_dir, "model.pt"), ("seg", seg_dir, "seg.pt")):
        if not src:
            continue
        wfile, cfile = FILES[stage]
        sd = torch.load(os.path.join(src, wname), map_location="cpu")
        if stage == "parse":  # same key migration as train.load_model (pre-ModuleDict layer mix)
            sd = {("mix.all." + k[4:] if k in ("mix.w", "mix.gamma") else k): v for k, v in sd.items()}
        save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, wfile), metadata={"format": "pt"})
        _save_json(_load_json(os.path.join(src, "config.json" if stage == "parse" else "seg_config.json")),
                   os.path.join(out, cfile))
        if stage == "parse":
            _save_json(_load_json(os.path.join(src, "vocabs.json")), os.path.join(out, "vocabs.json"))
        sc = os.path.join(src, "scores.json" if stage == "parse" else "seg_scores.json")
        if os.path.exists(sc):  # {"dev": {metric: F1}}; parser scores are on gold tokens, segmenter on raw dev text
            meta["dev_scores"]["parser" if stage == "parse" else "segmenter"] = _load_json(sc).get("dev", {})
    _save_json(meta, os.path.join(out, "meta.json"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m udmono.packs")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="training run dirs -> pack")
    e.add_argument("--parser", required=True)
    e.add_argument("--seg")
    e.add_argument("--ud-dir", required=True, help="the treebank's UD directory (code, language, license, train size)")
    e.add_argument("--ud-version", required=True)
    e.add_argument("--out", required=True, help="pack root; the pack goes to OUT/<code>")
    c = sub.add_parser("catalog", help="(re)write ROOT/catalog.json from the packs in ROOT")
    c.add_argument("root")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        print(export(a.parser, a.seg, a.ud_dir, a.ud_version, a.out))
    else:
        cat = build_catalog(a.root)
        _save_json(cat, os.path.join(a.root, "catalog.json"))
        print(f"{len(cat['treebanks'])} treebanks")


if __name__ == "__main__":
    main()
