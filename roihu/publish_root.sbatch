#!/bin/bash
#SBATCH --job-name=udmono_publish
#SBATCH --account=project_2002820
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --chdir=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn
#SBATCH --output=/scratch/project_2000539/filip/tnpp-reborn/turku-neural-parser-reborn/logs/%x_%j.out
# Publishable copy of the release packs: $BASE/publish/<release>/ = packs + catalog.json with checksums + model card
# (README.md) + a copy of the base encoder (encoder/), all world-readable. Upload it as it is to the Hugging Face Hub
# and/or a public Allas bucket (docs/DEPLOY.md). The release pack root itself is only read. CPU only.
# Settings: RELEASE (directory name and Hub revision tag), NAME (display name), REPO (Hub repo id).
set -uo pipefail
BASE=${BASE:-/scratch/project_2000539/filip/tnpp-reborn}
SRC=${SRC:-$BASE/packs/r218}
RELEASE=${RELEASE:-ud2.18-v1}
NAME=${NAME:-udmono}                     # placeholder until the public name is decided
REPO=${REPO:-TurkuNLP/udmono-models}     # placeholder
OUT=$BASE/publish/$RELEASE
module load python-pytorch
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache
echo "=== $(git rev-parse --abbrev-ref HEAD) $(git rev-parse --short HEAD) node=$(hostname) start=$(date '+%F %T') $SRC -> $OUT"
[ -e $OUT ] && { echo "$OUT exists; remove it or choose another RELEASE"; exit 1; }
mkdir -p $OUT
cp -r $SRC/*/ $OUT/ || exit 1
python -m udmono.packs add-encoder $OUT || exit 1
python3 tools/model_card.py $OUT --name $NAME --repo $REPO --runs $BASE/runs/xlm-roberta-large --suffix r218 \
  --ud $BASE/data/ud-2.18/prep > $OUT/README.md || exit 1
python -m udmono.packs catalog $OUT --checksums || exit 1
chmod -R a+rX $OUT
echo "packs: $(ls -d $OUT/*/meta.json | wc -l)  size: $(du -sh $OUT | cut -f1)"
python - $OUT <<'EOF'
import sys
from udmono import Pipeline
nlp = Pipeline(["fi_tdt", "en_ewt"], models=sys.argv[1], device="cpu")
print(nlp("Tämä on testi.", treebank="fi_tdt").conllu)
EOF
echo "=== done $(date '+%F %T')"
