"""Model packs: one directory per treebank, all sharing one base encoder.

A pack (<root>/<code>/) holds only what is specific to the treebank:
  meta.json                       code, language, treebank, UD version, license, train size, dev scores
  parser.safetensors              parser LoRA weights + heads   (keys as in a training run's model.pt)
  parser_config.json, vocabs.json
  lemma_lexicon.json              optional: training lemmas for the lemma lexicon veto (udmono/lexicon.py)
  seg.safetensors, seg_config.json  segmenter LoRA weights + head
<root>/catalog.json lists the treebanks (by UD treebank code, e.g. fi_tdt). A root is a local directory, a Hugging
Face Hub model repo or a URL (see "sources" below); remote packs are downloaded on first use and cached.

Store loads the base encoder once and adds each (treebank, stage) as a named peft adapter; switching treebanks or
stages is peft's set_adapter (no weights are copied, the base is never reloaded).
Export: python -m udmono.packs export --parser RUN --seg RUN --ud-dir UD_X-Y --ud-version 2.18 --out ROOT
        python -m udmono.packs catalog ROOT [--checksums]      (--checksums: for serving ROOT by URL)
        python -m udmono.packs add-encoder ROOT               (copy of the base encoder: ROOT works without the Hub)
"""
import argparse
import glob
import hashlib
import json
import logging
import os
import re
import sys

from . import lexicon
from .lexicon import FILE as LEX_FILE

PACK_FORMAT = 1
# Each package release pins one release tag (docs/PACKS.md, "Hub repository")
DEFAULT_MODELS = os.environ.get("UDMONO_MODELS", "TurkuNLP/udmono-models@ud2.18-v2")
STAGES = ("parse", "seg")
log = logging.getLogger("udmono")
FILES = {"parse": ("parser.safetensors", "parser_config.json"), "seg": ("seg.safetensors", "seg_config.json")}


def _load_json(path):
    """Read a UTF-8 JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_json(obj, path):
    """UTF-8 JSON, non-ASCII kept, trailing newline."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
        f.write("\n")


# ---- sources: local directory, Hub repo or URL --------------------------------------------------------------------
# Three kinds of model root, so that the models stay reachable if one channel goes away:
#   local directory   /path/to/packs           read in place; catalog.json optional (built from the packs present)
#   Hub model repo    org/name[@revision]       huggingface_hub download (the default channel); revision = a tag
#                                               (one per release, e.g. ud2.18-v1), branch or commit; default main
#   plain URL         https://host/path/ud218   a static copy of a root (Allas bucket, Rahti, any web server);
#                                               needs catalog.json
# Downloaded packs from either kind are cached under $UDMONO_CACHE (default ~/.cache/udmono): Hub repos in hub/,
# URL roots in url/. The base encoder from the Hub stays in the Hugging Face cache, shared with other transformers
# use. Every download is announced on stderr with its destination.
# A source spec may list several roots separated by commas: the first one whose catalog can be read is used, so
# "org/name,https://mirror/..." falls back to the mirror when the Hub is unreachable.
CACHE = os.environ.get("UDMONO_CACHE") or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "udmono")
PACK_FILES = ("meta.json", "parser.safetensors", "parser_config.json", "vocabs.json", "seg.safetensors",
              "seg_config.json", "lemma_lexicon.json")
ENCODER_DIR = "encoder"  # optional copy of the base encoder inside a root (python -m udmono.packs add-encoder)


def is_url(source):
    """True for an http(s):// source (a static copy of a root)."""
    return source.startswith(("http://", "https://"))


def hub_ref(source):
    """'org/name@rev' -> ('org/name', 'rev'); no '@' -> revision None (the repo's main branch)."""
    repo, _, rev = source.partition("@")
    return repo, rev or None


def _announce(what, source, dest, nbytes=None):
    """One stderr line per download: what, from where, to where (and its size when known)."""
    size = f" ({nbytes / 1e6:.0f} MB)" if nbytes else ""
    print(f"udmono: downloading {what}{size} from {source} to {dest} (set UDMONO_CACHE to change)", file=sys.stderr,
          flush=True)


def _url_cache(url):
    """Cache directory of a URL root: readable name + hash (two roots never share files)."""
    tail = re.sub(r"[^A-Za-z0-9._-]+", "_", url.split("://", 1)[1])[-60:]
    return os.path.join(CACHE, "url", f"{tail}-{hashlib.sha256(url.encode()).hexdigest()[:12]}")


def _download(url, dest, sha256=None):
    """url -> dest (kept if present). Written to a temporary name and renamed, so an interrupted download never
    leaves a truncated file that later looks complete."""
    if os.path.exists(dest):
        return dest
    import shutil
    import urllib.request
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    tmp = f"{dest}.part{os.getpid()}"
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:  # 1 MB blocks, hashed on the way
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                h.update(b)
                f.write(b)
        if sha256 and h.hexdigest() != sha256:
            raise OSError(f"{url}: checksum mismatch (got {h.hexdigest()}, catalog says {sha256})")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return dest


def _fetch_url(root, rel, catalog=None):
    """A file (catalog.json) or a directory (pack <code>, encoder) of URL root `root`, mirrored into the cache. The
    file list (and checksums) of a directory comes from the catalog when it has one ('files'), else PACK_FILES
    (missing optional files, e.g. a pack without a segmenter, are skipped)."""
    import urllib.error
    base, cache = root.rstrip("/"), _url_cache(root)
    if rel == "catalog.json":  # small and may change between revisions of a root: refreshed, cached copy as fallback
        dest = os.path.join(cache, rel)
        try:
            os.replace(_download(f"{base}/{rel}", f"{dest}.new{os.getpid()}"), dest)
        except OSError as e:
            if not os.path.exists(dest):
                raise
            log.warning("%s/%s not reachable (%s); using the cached copy", base, rel, e)
        return dest
    files = ((catalog or {}).get("files") or {}).get(rel)
    if files is None:
        files = {f: None for f in PACK_FILES}
    missing = [n for n in files if not os.path.exists(os.path.join(cache, rel, n))]
    if missing:
        _announce(rel, base, os.path.join(cache, rel), sum((files[n] or {}).get("bytes", 0) for n in missing))
    for name, info in files.items():
        try:
            _download(f"{base}/{rel}/{name}", os.path.join(cache, rel, name), (info or {}).get("sha256"))
        except urllib.error.HTTPError as e:  # 404 is fine only for an optional file not listed in the catalog
            if e.code != 404 or name == "meta.json" or info is not None:
                raise
    return os.path.join(cache, rel)


def fetch(source, pattern, catalog=None):
    """Local path of `pattern` (a file or a pack directory) under source, downloading it if needed. Local roots are
    read in place; URL roots are mirrored file by file (_fetch_url); Hub roots via snapshot_download into
    $UDMONO_CACHE/hub, restricted to the pattern (a first call with local_files_only only checks whether the pack is
    already cached, to announce a real download)."""
    if os.path.isdir(source):
        return os.path.join(source, pattern)
    if is_url(source):
        return _fetch_url(source, pattern, catalog)
    from huggingface_hub import snapshot_download
    (repo, rev), cache, patterns = hub_ref(source), os.path.join(CACHE, "hub"), [pattern, pattern + "/*"]
    if pattern != "catalog.json":
        try:
            snapshot_download(repo, revision=rev, allow_patterns=patterns, cache_dir=cache, local_files_only=True)
        except Exception:  # not cached yet
            _announce(pattern, source, cache)
    root = snapshot_download(repo, revision=rev, allow_patterns=patterns, cache_dir=cache)
    return os.path.join(root, pattern)


def _read_one(source):
    """Catalog of one root; raises if it is not usable (open_source then tries the next root)."""
    if os.path.isdir(source):
        cat = build_catalog(source)
        if not cat["treebanks"]:
            raise FileNotFoundError(f"{source}: no packs (<code>/meta.json)")
        return cat
    if not is_url(source) and (os.sep in source.strip("/").replace("/", "", 1) or source.startswith((".", "/", "~"))):
        raise FileNotFoundError(f"{source}: no such directory")  # a path, not a Hub repo id
    return _load_json(fetch(source, "catalog.json"))


def open_source(spec):
    """(source, catalog) for the first readable root in spec (comma-separated roots or a list; see above)."""
    roots = [r.strip() for r in (spec.split(",") if isinstance(spec, str) else spec) if r.strip()]
    errors = []
    for r in roots:
        try:
            return r, _read_one(r)
        except Exception as e:  # unreachable Hub, network error, bad path: try the next root
            errors.append(f"{r}: {e}")
            if len(roots) > 1:
                log.warning("model source %s not usable (%s); trying the next one", r, e)
    raise FileNotFoundError(("no usable model source: " + "; ".join(errors) if errors else "no model source given")
                            + ". Set --models (models= in Python, or $UDMONO_MODELS) to a local pack directory, a "
                            "Hugging Face Hub repo or a URL; see docs/QUICKSTART.md, 'Models'.")


def read_catalog(source):
    """Hub repo or URL: its catalog.json. Local root: built from the packs present (a partial copy just works)."""
    return open_source(source)[1]


def build_catalog(root, checksums=False):
    """Catalog from the packs' meta.json. checksums: also list every file with size and sha256 (used by URL roots
    to verify downloads; slow, it reads every pack), including a base-encoder copy in ROOT/encoder."""
    tbs, files = {}, {}
    for m in sorted(glob.glob(os.path.join(root, "*", "meta.json"))):
        meta = _load_json(m)
        tbs[meta["code"]] = {k: meta[k] for k in ("language", "language_name", "treebank", "ud_version", "license",
                                                    "train_sentences")}
        if checksums:
            files[meta["code"]] = _file_list(os.path.dirname(m))
    cat = {"format": PACK_FORMAT, "treebanks": tbs}
    if checksums:
        if os.path.isdir(os.path.join(root, ENCODER_DIR)):
            files[ENCODER_DIR] = _file_list(os.path.join(root, ENCODER_DIR))
            cat["encoder"] = _load_json(os.path.join(root, ENCODER_DIR, "udmono_encoder.json"))["name"]
        cat["files"] = files
    return cat


def _file_list(d):
    """{file name: {"bytes", "sha256"}} for the files directly in d (for catalog.json "files")."""
    out = {}
    for name in sorted(os.listdir(d)):
        p = os.path.join(d, name)
        if os.path.isfile(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            out[name] = {"bytes": os.path.getsize(p), "sha256": h.hexdigest()}
    return out


def resolve(catalog, name):
    """The treebank code if the catalog has it; else KeyError suggesting the same language's treebanks."""
    if name in catalog["treebanks"]:
        return name
    lang = name.split("_")[0]
    near = sorted(c for c in catalog["treebanks"] if c.split("_")[0] == lang)
    raise KeyError(f"unknown treebank {name!r}; " + (f"did you mean {', '.join(near)}?" if near else
                   "see the list of available treebanks (udmono list)"))


def _load_encoder(path):
    """AutoModel.from_pretrained without transformers' progress bar and load report. The report always lists the
    checkpoint's pre-training head (lm_head.*, unused by an encoder-only model); anything else it would show is
    logged here. Size mismatches and load errors still raise inside transformers."""
    from transformers import AutoModel
    from huggingface_hub import try_to_load_from_cache
    from transformers.utils import logging as tlog
    if not os.path.isdir(path) and not isinstance(try_to_load_from_cache(path, "config.json"), str):
        print(f"udmono: downloading the base encoder {path} into the Hugging Face cache (once; HF_HOME to change)",
              file=sys.stderr, flush=True)
    # silence transformers for this one call, and restore its settings afterwards (they are global)
    verbosity, bar = tlog.get_verbosity(), tlog.is_progress_bar_enabled()
    tlog.set_verbosity_error()
    tlog.disable_progress_bar()
    try:
        model, info = AutoModel.from_pretrained(path, output_loading_info=True)
    finally:
        tlog.set_verbosity(verbosity)
        if bar:
            tlog.enable_progress_bar()
    odd = {"missing": sorted(info.get("missing_keys") or ()),
           "unexpected": sorted(k for k in info.get("unexpected_keys") or () if not k.startswith("lm_head."))}
    if any(odd.values()):
        log.warning("base encoder %s: %s", path, "; ".join(f"{k} weights {v}" for k, v in odd.items() if v))
    return model


# ---- shared encoder + adapters ---------------------------------------------------------------------------------
class Store:
    """Loaded treebanks over one shared encoder. get(code) -> Treebank (loaded on first use).

    self.base is the plain encoder; self.encoder the same model wrapped by peft once the first adapter is added (one
    adapter per treebank and stage, named '<code>__parse' / '<code>__seg'); only one adapter is active at a time
    (activate). All packs must share the base model and LoRA rank."""

    def __init__(self, source=None, device="cpu"):
        """source: model source spec (see "sources" above; default DEFAULT_MODELS); the catalog is read here."""
        self.source, self.catalog = open_source(source or DEFAULT_MODELS)
        self.device = device
        self.encoder = self.tokenizer = self.enc_cfg = None
        self.active = None
        self.loaded = {}

    def resolve(self, name):
        """UD treebank code ('fi_tdt'); anything else is a KeyError naming the candidates."""
        return resolve(self.catalog, name)

    def get(self, name):
        """The loaded Treebank for a code, fetching and loading the pack on first use."""
        code = self.resolve(name)
        if code not in self.loaded:
            self.loaded[code] = Treebank(self, code, fetch(self.source, code, self.catalog))
        return self.loaded[code]

    def unload(self, name):
        """Drop a treebank: its adapters leave the shared encoder and its heads are freed (the encoder stays). Used by
        long-running services to bound memory; the treebank can be loaded again later."""
        code = self.resolve(name)
        if code not in self.loaded:
            return
        if len(self.loaded) == 1:  # peft injects LoRA layers into the base in place and cannot drop its last adapter
            raise ValueError(f"{code} is the only loaded treebank; load another one first or make a new Pipeline")
        tb = self.loaded.pop(code)
        names = [n for _, _, n in tb.models.values()]
        for n in names:
            self.encoder.delete_adapter(n)
        if self.active in names:
            self.active = None
        tb.models.clear()

    def _base(self, cfg):
        """The shared encoder; every pack must use the same base model and LoRA rank (the frozen recipe)."""
        key = (cfg["encoder"], cfg["lora_r"])
        if self.enc_cfg is None:
            from transformers import AutoModel, AutoTokenizer
            self.enc_cfg = key
            path = self._encoder_path(cfg["encoder"])
            self.base = _load_encoder(path).to(self.device).eval()
            self.tokenizer = AutoTokenizer.from_pretrained(path)
        elif key != self.enc_cfg:
            raise ValueError(f"pack needs encoder {key}, but {self.enc_cfg} is loaded; packs with different base "
                             "models need separate Pipelines")

    def _encoder_path(self, name):
        """The base encoder: the root's own copy (ENCODER_DIR) if it has one for this model, else the HF Hub id. A
        root with its own copy works without the Hub (offline mirrors, URL roots)."""
        has_copy = (os.path.isdir(os.path.join(self.source, ENCODER_DIR)) if os.path.isdir(self.source)
                    else ENCODER_DIR in self.catalog.get("files", {}))
        if not has_copy:
            return name
        path = fetch(self.source, ENCODER_DIR, self.catalog)
        info = _load_json(os.path.join(path, "udmono_encoder.json"))
        if info["name"] != name:
            raise ValueError(f"{self.source}: {ENCODER_DIR}/ holds {info['name']}, packs need {name}")
        return path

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
        # training saved the LoRA weights of a peft model with one adapter named 'default', under 'encoder.':
        # strip the prefix and rename the adapter, then load into the shared model (strict=False: the base weights
        # and the other adapters are not in sd; only this adapter's keys must all be present)
        sd = {k[len("encoder."):].replace(".default.", f".{name}."): v for k, v in state.items()
              if k.startswith("encoder.")}
        missing, unexpected = self.encoder.load_state_dict(sd, strict=False)
        missing = [k for k in missing if f".{name}." in k]
        assert not missing and not unexpected, (name, missing[:3], unexpected[:3])
        self.encoder.to(self.device).eval()
        self.active = None

    def activate(self, name):
        """Make adapter `name` the active one (peft set_adapter; a no-op if it already is)."""
        if self.active != name:
            self.encoder.set_adapter(name)
            self.active = name


class Treebank:
    """One treebank's parser and segmenter heads; their LoRA weights are adapters '<code>__parse'/'<code>__seg'."""

    def __init__(self, store, code, path):
        """Load the pack at path (a local directory): for each stage present, its LoRA weights become an adapter on
        the store's encoder and its heads a model (UDModel / SegModel) sharing that encoder. self.models[stage] =
        (model, aligner, adapter name)."""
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
            # the rest of the state is the heads (everything not under encoder.)
            heads = {k: v for k, v in state.items() if not k.startswith("encoder.")}
            missing, unexpected = model.load_state_dict(heads, strict=False)
            bad = [k for k in missing if not k.startswith("encoder.")]
            assert not bad and not unexpected, (code, stage, bad[:3], unexpected[:3])
            if stage == "parse":
                model.lexicon = lexicon.load(path)
            self.models[stage] = (model.to(store.device).eval(), aligner, name)

    def stage(self, stage):
        """(model, aligner) with this treebank's adapter for `stage` active on the shared encoder."""
        if stage not in self.models:
            raise ValueError(f"{self.code}: pack has no {'segmenter' if stage == 'seg' else 'parser'}")
        model, aligner, name = self.models[stage]
        self.store.activate(name)
        return model, aligner


# ---- export ------------------------------------------------------------------------------------------------------
def _readme_field(ud_dir, field):
    """Value of a "Field: value" line in a UD treebank's README (e.g. License), or None."""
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
    lang_name, tb = name[len("UD_"):].rsplit("-", 1)  # UD_Finnish-TDT -> Finnish, TDT
    n_train = sum(1 for line in open(train[0], encoding="utf-8") if line.startswith("1\t"))  # sentences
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
        save_file({k: v.contiguous() for k, v in sd.items()}, os.path.join(out, wfile), metadata={"format": "pt"})
        _save_json(_load_json(os.path.join(src, "config.json" if stage == "parse" else "seg_config.json")),
                   os.path.join(out, cfile))
        if stage == "parse":
            _save_json(_load_json(os.path.join(src, "vocabs.json")), os.path.join(out, "vocabs.json"))
            if os.path.exists(os.path.join(src, LEX_FILE)):  # optional: the lemma lexicon veto is on
                _save_json(_load_json(os.path.join(src, LEX_FILE)), os.path.join(out, LEX_FILE))
        sc = os.path.join(src, "scores.json" if stage == "parse" else "seg_scores.json")
        if os.path.exists(sc):  # {"dev": {metric: F1}}; parser scores are on gold tokens, segmenter on raw dev text
            meta["dev_scores"]["parser" if stage == "parse" else "segmenter"] = _load_json(sc).get("dev", {})
    _save_json(meta, os.path.join(out, "meta.json"))
    return out


def main(argv=None):
    """python -m udmono.packs {export, catalog, add-encoder}: see the module docstring."""
    from .cli import NO_COLOR
    ap = argparse.ArgumentParser(prog="python -m udmono.packs", **NO_COLOR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="training run dirs -> pack", **NO_COLOR)
    e.add_argument("--parser", required=True)
    e.add_argument("--seg")
    e.add_argument("--ud-dir", required=True, help="the treebank's UD directory (code, language, license, train size)")
    e.add_argument("--ud-version", required=True)
    e.add_argument("--out", required=True, help="pack root; the pack goes to OUT/<code>")
    c = sub.add_parser("catalog", help="(re)write ROOT/catalog.json from the packs in ROOT", **NO_COLOR)
    c.add_argument("root")
    c.add_argument("--checksums", action="store_true", help="list files with sha256 (needed to serve ROOT by URL)")
    en = sub.add_parser("add-encoder", help="save a copy of the base encoder in ROOT/encoder (Hub-free roots)",
                        **NO_COLOR)
    en.add_argument("root")
    en.add_argument("--encoder", default="FacebookAI/xlm-roberta-large")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        print(export(a.parser, a.seg, a.ud_dir, a.ud_version, a.out))
    elif a.cmd == "add-encoder":
        print(add_encoder(a.root, a.encoder))
    else:
        cat = build_catalog(a.root, a.checksums)
        _save_json(cat, os.path.join(a.root, "catalog.json"))
        print(f"{len(cat['treebanks'])} treebanks" + (f", {sum(len(v) for v in cat['files'].values())} files"
                                                      if a.checksums else ""))


def add_encoder(root, name):
    """Save the base encoder (weights + tokenizer, as loaded by AutoModel/AutoTokenizer) to ROOT/encoder."""
    from transformers import AutoModel, AutoTokenizer
    out = os.path.join(root, ENCODER_DIR)
    AutoModel.from_pretrained(name).save_pretrained(out)
    AutoTokenizer.from_pretrained(name).save_pretrained(out)
    _save_json({"name": name}, os.path.join(out, "udmono_encoder.json"))
    return out


if __name__ == "__main__":
    main()
