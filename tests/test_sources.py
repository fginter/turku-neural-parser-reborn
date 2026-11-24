"""Model sources without torch or real models: a local root served over HTTP (URL root), fallback between roots,
checksum verification, the download cache. python tests/test_sources.py"""
import functools
import http.server
import json
import os
import shutil
import sys
import tempfile
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
tmp = tempfile.mkdtemp()
os.environ["UDMONO_CACHE"] = os.path.join(tmp, "cache")
from udmono import packs  # noqa: E402  (after UDMONO_CACHE is set)

fails = 0


def check(cond, msg):
    global fails
    print(("PASS  " if cond else "FAIL  ") + msg)
    fails += not cond


check(packs.hub_ref("TurkuNLP/udmono-models") == ("TurkuNLP/udmono-models", None)
      and packs.hub_ref("TurkuNLP/udmono-models@ud2.18-v1") == ("TurkuNLP/udmono-models", "ud2.18-v1"),
      "Hub source: optional @revision")

# a fake root: two packs (xx_one has no segmenter), dummy weights
root = os.path.join(tmp, "www", "ud218")
for code, files in (("xx_one", ("parser.safetensors", "parser_config.json", "vocabs.json")),
                    ("yy_two", ("parser.safetensors", "parser_config.json", "vocabs.json", "seg.safetensors",
                                "seg_config.json"))):
    os.makedirs(os.path.join(root, code))
    meta = {"format": 1, "code": code, "language": code[:2], "language_name": "X", "treebank": "UD_X-" + code,
            "ud_version": "2.18", "license": "CC BY-SA 4.0", "train_sentences": 10, "dev_scores": {}}
    json.dump(meta, open(os.path.join(root, code, "meta.json"), "w"))
    for f in files:
        open(os.path.join(root, code, f), "wb").write(os.urandom(1000) if f.endswith(".safetensors") else b"{}")
cat = packs.build_catalog(root, checksums=True)
json.dump(cat, open(os.path.join(root, "catalog.json"), "w"))
check(set(cat["files"]) == {"xx_one", "yy_two"} and "sha256" in cat["files"]["yy_two"]["seg.safetensors"],
      "catalog --checksums lists every pack file")

handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=os.path.join(tmp, "www"))
handler.log_message = lambda *a: None
http.server.SimpleHTTPRequestHandler.log_message = lambda *a: None
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = f"http://127.0.0.1:{srv.server_port}/ud218"

src, c = packs.open_source(f"{tmp}/no-such-root,{url}")
check(src == url and set(c["treebanks"]) == {"xx_one", "yy_two"}, "a missing first root falls back to the URL root")
p = packs.fetch(src, "yy_two", c)
same = all(open(os.path.join(p, f), "rb").read() == open(os.path.join(root, "yy_two", f), "rb").read()
           for f in os.listdir(os.path.join(root, "yy_two")))
check(same and p.startswith(os.environ["UDMONO_CACHE"]), "URL pack is mirrored byte for byte into the cache")
p1 = packs.fetch(src, "xx_one", c)
check(not os.path.exists(os.path.join(p1, "seg.safetensors")), "a pack without a segmenter downloads")

# without checksums in the catalog: the fixed file list, 404 on optional files is fine
c_nofiles = {k: v for k, v in c.items() if k != "files"}
shutil.rmtree(p1)
p1 = packs.fetch(src, "xx_one", c_nofiles)
check(os.path.exists(os.path.join(p1, "parser.safetensors")), "catalog without file list: fixed file names")

# corrupted file on the server -> checksum error, nothing left in the cache
open(os.path.join(root, "xx_one", "vocabs.json"), "wb").write(b"{corrupt}")
shutil.rmtree(p1)
try:
    packs.fetch(src, "xx_one", c)
    check(False, "checksum mismatch is detected")
except OSError as e:
    check("checksum mismatch" in str(e) and not os.path.exists(os.path.join(p1, "vocabs.json")),
          "checksum mismatch is detected, no partial file kept")

# server down: the cached catalog is used
srv.shutdown()
srv.server_close()
try:
    c2 = packs.read_catalog(url)
    check(set(c2["treebanks"]) == {"xx_one", "yy_two"}, "server down: cached catalog.json is used")
except Exception as e:
    check(False, f"server down: cached catalog.json is used ({e})")
try:
    packs.open_source(f"{tmp}/nope")
    check(False, "no usable source is an error")
except FileNotFoundError as e:
    check("no usable model source" in str(e), "no usable source is an error naming the roots")

shutil.rmtree(tmp)
print("SOURCES " + ("PASS" if not fails else f"FAIL ({fails})"))
sys.exit(1 if fails else 0)
