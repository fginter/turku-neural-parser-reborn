#!/bin/bash
#SBATCH --job-name=udmono_install
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# What a new user does, from a built wheel, in a clean venv, outside the repository. Prints INSTALL PASS / FAIL.
#  1. build sdist + wheel (python -m build); list the wheel
#  2. clean venv (no system site packages): pip install the wheel with [demo]; torch etc. come from PyPI
#  3. CLI on a local root (fi_tdt, en_ewt): list, parse from stdin, --gold on fi_tdt test text vs the release output
#  4. URL root with its own encoder copy, served over HTTP, Hub disabled: output identical to the local root;
#     a broken first root falls back to the URL
#  5. udmono download into an empty HF cache, then parse with HF_HUB_OFFLINE=1: identical
#  6. Python API: unload/reload gives identical output; unloading the only treebank is a clear error
#  7. web demo: udmono demo starts, gradio_client gets CoNLL-U back
#  8. CPU (fp32) vs GPU (bf16) on fi_tdt test: score difference (what Colab T4 / CPU users get)
# Run from another checkout: sbatch --chdir=<checkout> roihu/test_install.sbatch
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
REPO=$PWD
UD=$BASE/data/ud-2.18/prep
RUNS=$BASE/runs/xlm-roberta-large
T=$BASE/runs/install_test/$SLURM_JOB_ID
mkdir -p $T
module load python-pytorch
export HF_HOME=$BASE/hf_cache TOKENIZERS_PARALLELISM=false GRADIO_ANALYTICS_ENABLED=False
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T') out=$T"
ok=1
fail() { echo "FAIL: $*"; ok=0; }
same() { if cmp -s "$1" "$2"; then echo "PASS  $3"; else fail "$3 ($1 vs $2 differ)"; fi; }

echo "--- 1. build"
python -m venv $T/buildenv && $T/buildenv/bin/pip install -q -U pip build \
  && $T/buildenv/bin/python -m build --outdir $T/dist $REPO > $T/build.log 2>&1 || fail "build (see $T/build.log)"
WHL=$(ls $T/dist/*.whl 2>/dev/null | head -1)
[ -n "$WHL" ] && python -m zipfile -l $WHL

echo "--- 2. clean venv + pip install"
python -m venv $T/venv && $T/venv/bin/pip install -q -U pip && $T/venv/bin/pip install -q "$WHL[demo]" \
  > $T/install.log 2>&1 || fail "pip install (see $T/install.log)"
source $T/venv/bin/activate
cd $T  # imports must come from the installed package, not the checkout
python -c "import udmono, torch, transformers, peft
print('udmono', udmono.__version__, udmono.__file__)
print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'peft', peft.__version__)"
pip list 2>/dev/null | wc -l | sed 's/^/installed packages: /'

echo "--- 3. CLI, local root"
mkdir -p $T/root && ln -sfn $BASE/packs/r218/fi_tdt $BASE/packs/r218/en_ewt $T/root/
udmono list --models $T/root || fail "udmono list"
echo "Tämä on testi. Toinen lause tulee tässä." | udmono parse --models $T/root -t fi_tdt > $T/fi.local.conllu \
  && grep -c "^1	" $T/fi.local.conllu | sed 's/^/stdin sentences: /' || fail "parse stdin"
udmono parse --models $T/root -t fi_tdt $UD/UD_Finnish-TDT/fi_tdt-ud-test.txt -o $T/fi_test.gpu.conllu -v \
  --gold $UD/UD_Finnish-TDT/fi_tdt-ud-test.conllu 2> $T/fi_test.gpu.log || fail "parse fi_tdt test"
cat $T/fi_test.gpu.log | grep -E "^(TIME|RAW)"
same $T/fi_test.gpu.conllu $RUNS/fi_tdt_r218_raw/test.raw.conllu "installed package == release build output (fi_tdt test)"

echo "--- 4. URL root, no Hub"
mkdir -p $T/www/ud218 && ln -sfn $BASE/packs/r218/fi_tdt $BASE/packs/r218/en_ewt $T/www/ud218/
python -m udmono.packs add-encoder $T/www/ud218 > /dev/null 2>&1 || fail add-encoder
python -m udmono.packs catalog $T/www/ud218 --checksums || fail "catalog --checksums"
python -m http.server --directory $T/www --bind 127.0.0.1 8765 > $T/http.log 2>&1 &
HTTP=$!
sleep 3
URL=http://127.0.0.1:8765/ud218
echo "Tämä on testi. Toinen lause tulee tässä." | HF_HUB_OFFLINE=1 HF_HOME=$T/no_hf UDMONO_CACHE=$T/ucache \
  udmono parse --models "nosuch-org/nosuch-repo,$URL" -t fi_tdt > $T/fi.url.conllu 2> $T/url.log || fail "URL parse"
grep -i "trying the next" $T/url.log | head -2
same $T/fi.url.conllu $T/fi.local.conllu "URL root (encoder copy, Hub offline, fallback from a bad first root) == local root"
du -sh $T/ucache 2>/dev/null | sed 's/^/URL cache: /'
kill $HTTP

echo "--- 5. download, then offline"
HF_HOME=$T/hf2 udmono download --models $T/root fi_tdt || fail "udmono download"
echo "Tämä on testi. Toinen lause tulee tässä." | HF_HOME=$T/hf2 HF_HUB_OFFLINE=1 \
  udmono parse --models $T/root -t fi_tdt > $T/fi.offline.conllu || fail "offline parse"
same $T/fi.offline.conllu $T/fi.local.conllu "offline after udmono download == online"

echo "--- 6. API unload"
python - $T/root <<'EOF' || fail "unload"
import sys
from udmono import Pipeline
nlp = Pipeline(["fi_tdt", "en_ewt"], models=sys.argv[1])
fi, en = "Tämä on testi. Toinen lause.", "This is a test. Another sentence."
a, b = nlp(fi, treebank="fi_tdt").conllu, nlp(en, treebank="en_ewt").conllu
nlp.unload("en_ewt")
assert nlp.treebanks == ["fi_tdt"], nlp.treebanks
assert nlp(fi, treebank="fi_tdt").conllu == a, "fi changed after unloading en"
assert nlp(en, treebank="en_ewt").conllu == b, "en changed after reload"
nlp.unload("en_ewt")
try:
    nlp.unload("fi_tdt")
    raise SystemExit("unloading the only treebank did not raise")
except ValueError as e:
    print("only-treebank error:", e)
print("PASS  unload/reload identical")
EOF

echo "--- 7. demo"
udmono demo --models $T/root --preload fi_tdt --port 7861 > $T/demo.log 2>&1 &
DEMO=$!
for i in $(seq 120); do curl -sf http://127.0.0.1:7861/ > /dev/null && break; sleep 5; done
python - <<'EOF' || fail "demo"
from gradio_client import Client
c = Client("http://127.0.0.1:7861/", verbose=False)
out = c.predict("Tämä on testi. Toinen lause.", "fi_tdt", "Raw text", api_name="/parse")
conllu = out[1]
assert "# text = Tämä on testi." in conllu, conllu[:300]
print("demo stats:", out[2])
print("PASS  demo returns CoNLL-U")
EOF
kill $DEMO

echo "--- 8. CPU fp32 vs GPU bf16 (fi_tdt test)"
OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK udmono parse --models $T/root -t fi_tdt --device cpu -v \
  $UD/UD_Finnish-TDT/fi_tdt-ud-test.txt -o $T/fi_test.cpu.conllu --gold $UD/UD_Finnish-TDT/fi_tdt-ud-test.conllu \
  2> $T/fi_test.cpu.log || fail "cpu parse"
grep -E "^(TIME|RAW)" $T/fi_test.cpu.log
python - $T/fi_test.gpu.conllu $T/fi_test.cpu.conllu <<'EOF'
import sys
a, b = (open(p, encoding="utf-8").read().splitlines() for p in sys.argv[1:])
w = [(x, y) for x, y in zip(a, b) if x[:1].isdigit() and y[:1].isdigit()]
diff = sum(x != y for x, y in w)
print(f"word lines differing GPU bf16 vs CPU fp32: {diff}/{len(w)} (same line count: {len(a) == len(b)})")
EOF

echo "=== done $(date '+%F %T')"
[ $ok = 1 ] && echo "INSTALL PASS" || { echo "INSTALL FAIL"; exit 1; }
