# Web demo on Rahti (CSC)

Rahti is CSC's OpenShift (Kubernetes) service. It has no GPUs: the demo runs on CPU, about 1–3 s for a paragraph.
You need a CSC project with Rahti access, the `oc` client and Docker or Podman on your own machine.

```bash
# 1. image (from the repository root)
docker build -f deploy/rahti/Dockerfile -t udmono-demo .
docker run --rm -p 7860:7860 -e UDMONO_MODELS=TurkuNLP/udmono-models udmono-demo   # optional local test

# 2. push to the project's registry (log in: Rahti web console -> your name -> Copy login command)
oc project <rahti-project>
oc create imagestream udmono-demo
docker login -u unused -p $(oc whoami -t) image-registry.apps.2.rahti.csc.fi
docker tag udmono-demo image-registry.apps.2.rahti.csc.fi/<rahti-project>/udmono-demo:latest
docker push image-registry.apps.2.rahti.csc.fi/<rahti-project>/udmono-demo:latest

# 3. deploy: edit the EDIT lines in demo.yaml (image, UDMONO_MODELS, route host), then
oc apply -f deploy/rahti/demo.yaml
oc logs -f deployment/udmono-demo       # first start downloads the encoder into the cache volume
```

The demo is then at `https://<host>` (the Route's `host`).

- **Update:** rebuild, push, then `oc rollout restart deployment/udmono-demo`. The cache volume keeps the models.
- **Models from Allas instead of the Hub:** set `UDMONO_MODELS` to a URL root (`docs/PACKS.md`, "Sources"). With an
  encoder copy in the root the pod needs no Hugging Face access.
- **Load:** requests are served one at a time (one model, adapters switched per request). For a public demo, rate
  limiting on the Route is advisable: `oc annotate route udmono-demo haproxy.router.openshift.io/rate-limit-connections=true haproxy.router.openshift.io/rate-limit-connections.rate-http=30`.
- **Memory:** ~3 GB with one treebank, +0.3 GB per additional loaded treebank. Raise `limits.memory` (and
  `requests.memory` to at least a fifth of it) if the pod is OOM-killed (exit code 137).
