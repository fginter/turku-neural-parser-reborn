# Web demo image (CPU). Used on Rahti (CSC's OpenShift); runs anywhere Docker/Podman runs.
# Build from the repository root:  docker build -f deploy/rahti/Dockerfile -t udmono-demo .
# Models are not in the image (they are ~2.4 GB for the encoder + ~0.18 GB per treebank, and the registry limit is
# 5 GB): they are downloaded on first start into /cache, which should be a persistent volume.
FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 \
    HOME=/cache HF_HOME=/cache/hf UDMONO_CACHE=/cache/udmono \
    UDMONO_HOST=0.0.0.0 PORT=7860 GRADIO_ANALYTICS_ENABLED=False

# CPU-only torch first: the default PyPI wheel pulls in ~3 GB of CUDA libraries that a CPU node never uses
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu

COPY pyproject.toml README.md LICENSE /src/
COPY udmono /src/udmono
RUN pip install "/src[demo]" && rm -rf /src

# OpenShift runs the container as a random UID in group 0: the cache must be group-writable
RUN mkdir -p /cache && chgrp -R 0 /cache && chmod -R g=u /cache
USER 1001
EXPOSE 7860
CMD ["udmono", "demo"]
